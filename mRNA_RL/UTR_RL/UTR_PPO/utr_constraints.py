"""Task-aware grammar shared by UTR rollout, reference, and PPO logits."""
from __future__ import annotations

import torch
from torch.utils.data import BatchSampler
from transformers import LogitsProcessor, LogitsProcessorList

TASK_5PRIME = 0
TASK_3PRIME = 1
TASK_TO_ID = {"extend_5prime": TASK_5PRIME, "extend_3prime": TASK_3PRIME}


def utr_token_ids(tokenizer) -> dict[str, object]:
    ids = {
        "bases": tokenizer.convert_tokens_to_ids(["U_A", "U_C", "U_T", "U_G"]),
        "close5": tokenizer.convert_tokens_to_ids("</extend_5prime>"),
        "close3": tokenizer.convert_tokens_to_ids("</extend_3prime>"),
        "eos": tokenizer.eos_token_id,
    }
    if any(value is None or value < 0 for value in [*ids["bases"], ids["close5"], ids["close3"], ids["eos"]]):
        raise ValueError("Tokenizer is missing one or more UTR generation tokens")
    return ids


def apply_utr_action_mask(logits, response_tokens, task_ids, prefix_lens, token_ids, length_bounds):
    """Mask [B,T,V] logits according to grammar state before each action."""
    squeeze = logits.ndim == 2
    if squeeze:
        logits = logits.unsqueeze(1)
    if response_tokens.ndim == 1:
        response_tokens = response_tokens.unsqueeze(1)
    if response_tokens.shape != logits.shape[:2]:
        raise ValueError("response_tokens must match the batch/time dimensions of logits")

    device = logits.device
    responses = response_tokens.to(device)
    task_ids = task_ids.to(device=device, dtype=torch.long)
    prefix_lens = prefix_lens.to(device=device, dtype=torch.long)
    bases = torch.as_tensor(token_ids["bases"], device=device)
    close5, close3, eos = int(token_ids["close5"]), int(token_ids["close3"]), int(token_ids["eos"])
    row_close = torch.where(task_ids == TASK_5PRIME, close5, close3)

    is_base = (responses.unsqueeze(-1) == bases).any(-1)
    bases_before = torch.nn.functional.pad(is_base.long().cumsum(1)[:, :-1], (1, 0))
    is_close = responses == row_close.unsqueeze(1)
    closed_before = torch.nn.functional.pad(is_close.long().cumsum(1)[:, :-1], (1, 0)).bool()
    total_before = bases_before + prefix_lens.unsqueeze(1)
    min_len = torch.where(task_ids == TASK_5PRIME, length_bounds[TASK_5PRIME][0], length_bounds[TASK_3PRIME][0]).unsqueeze(1)
    max_len = torch.where(task_ids == TASK_5PRIME, length_bounds[TASK_5PRIME][1], length_bounds[TASK_3PRIME][1]).unsqueeze(1)

    allowed = torch.zeros_like(logits, dtype=torch.bool)
    open_rows = ~closed_before
    allowed[:, :, bases] = (open_rows & (total_before < max_len)).unsqueeze(-1)
    can_close = open_rows & (total_before >= min_len)
    rows, times = can_close.nonzero(as_tuple=True)
    allowed[rows, times, row_close[rows]] = True
    allowed[:, :, eos] = closed_before
    result = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
    return result.squeeze(1) if squeeze else result


class TaskAwareUTRLogitsProcessor(LogitsProcessor):
    def __init__(self, context_length, task_ids, prefix_lens, token_ids, length_bounds):
        self.context_length = context_length
        self.task_ids = task_ids
        self.prefix_lens = prefix_lens
        self.token_ids = token_ids
        self.length_bounds = length_bounds

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.context_length:]
        bases = torch.as_tensor(self.token_ids["bases"], device=input_ids.device)
        generated_bases = (generated.unsqueeze(-1) == bases).any(-1).sum(1)
        generated_close = torch.where(
            self.task_ids.to(input_ids.device) == TASK_5PRIME,
            int(self.token_ids["close5"]), int(self.token_ids["close3"]),
        )
        already_closed = (generated == generated_close.unsqueeze(1)).any(1)
        total_len = self.prefix_lens.to(input_ids.device) + generated_bases
        dummy_response = torch.zeros((scores.shape[0], 1), dtype=input_ids.dtype, device=input_ids.device)
        # Encode the current state as a one-step response with adjusted prefix.
        adjusted_prefix = total_len
        masked = apply_utr_action_mask(scores, dummy_response, self.task_ids, adjusted_prefix, self.token_ids, self.length_bounds)
        if already_closed.any():
            masked[already_closed] = torch.finfo(scores.dtype).min
            masked[already_closed, int(self.token_ids["eos"])] = scores[already_closed, int(self.token_ids["eos"])]
        return masked


def task_aware_batch_generation(model, queries, task_ids, prefix_lens, batch_size, pad_id, config, token_ids, bounds):
    sequences, logits = [], []
    for start in range(0, len(queries), batch_size):
        query = queries[start:start + batch_size]
        processor = TaskAwareUTRLogitsProcessor(
            query.shape[1], task_ids[start:start + batch_size], prefix_lens[start:start + batch_size], token_ids, bounds
        )
        attention_mask = query.ne(pad_id)
        model_input = torch.masked_fill(query, ~attention_mask, 0)
        output = model.generate(
            input_ids=model_input, attention_mask=attention_mask, generation_config=config,
            logits_processor=LogitsProcessorList([processor]),
            return_dict_in_generate=True, output_scores=True,
        )
        # Preserve the original left-padded prompt verbatim for reward/value
        # forward passes; only take newly generated tokens from model output.
        sequences.append(torch.cat((query, output.sequences[:, query.shape[1]:]), dim=1))
        logits.append(torch.stack(output.scores, 1))
    max_seq, max_steps = max(x.shape[1] for x in sequences), max(x.shape[1] for x in logits)
    sequences = [torch.nn.functional.pad(x, (0, max_seq - x.shape[1]), value=pad_id) for x in sequences]
    logits = [torch.nn.functional.pad(x, (0, 0, 0, max_steps - x.shape[1])) for x in logits]
    return torch.cat(sequences), torch.cat(logits)


class BalancedTaskBatchSampler(BatchSampler):
    def __init__(self, task_ids, batch_size, seed=0):
        if batch_size % 2:
            raise ValueError("Balanced UTR batches require an even batch size")
        self.groups = {task: [i for i, value in enumerate(task_ids) if value == task] for task in (TASK_5PRIME, TASK_3PRIME)}
        if not all(self.groups.values()):
            raise ValueError("Both UTR tasks are required")
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0
        if min(map(len, self.groups.values())) < batch_size // 2:
            raise ValueError("Dataset is too small to form one balanced UTR batch")

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        half = self.batch_size // 2
        groups = {task: [values[i] for i in torch.randperm(len(values), generator=generator)] for task, values in self.groups.items()}
        for batch_idx in range(len(self)):
            batch = groups[TASK_5PRIME][batch_idx * half:(batch_idx + 1) * half]
            batch += groups[TASK_3PRIME][batch_idx * half:(batch_idx + 1) * half]
            yield [batch[i] for i in torch.randperm(len(batch), generator=generator)]

    def __len__(self):
        return min(len(values) // (self.batch_size // 2) for values in self.groups.values())
