
import os
import shutil

import torch
from accelerate import PartialState
from datasets import load_dataset
from transformers import (
    PreTrainedTokenizerFast,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    HfArgumentParser,
    PreTrainedTokenizerFast,
)
import gc
import math
import os
import textwrap
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from accelerate import Accelerator, logging
from accelerate.utils import broadcast, gather_object
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import (
    BaseImageProcessor,
    DataCollatorWithPadding,
    FeatureExtractionMixin,
    GenerationConfig,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TrainerCallback,
    TrainerControl,
)
from transformers.integrations import get_reporting_integration_callbacks
from transformers.trainer import DEFAULT_CALLBACKS, DEFAULT_PROGRESS_CALLBACK
from transformers.trainer_callback import CallbackHandler, ExportableState, PrinterCallback
from transformers.utils import is_peft_available, is_rich_available

from utils import remove_prefix_utr,remove_prefix_cds
from trl.models.utils import create_reference_model, unwrap_model_for_generation
from trl.trainer.utils import (
    OnlineTrainerState,
    batch_generation,
    disable_dropout_in_model,
    empty_cache,
    exact_div,
    first_true_indices,
    forward,
    get_reward,
    log_table_to_comet_experiment,
    peft_module_casting_to_bf16,
    prepare_deepspeed,
    print_rich_table,
    selective_log_softmax,
    truncate_response,
)

from trl.trl import ModelConfig, ScriptArguments, get_kbit_device_map, get_peft_config, get_quantization_config
from trl.trl.experimental.ppo.ppo_trainer import *
import RNA
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")

def compute_mfe(sequence: str) -> tuple[str, float]:
    sequence = sequence.upper().replace("T", "U")
    ss, mfe = RNA.fold(sequence)
    return ss, round(mfe, 4)

def check_extend_pair_valid(seqs):
    valids = []

    for seq in seqs:
        c5o = seq.count("<extend_5prime>")
        c5c = seq.count("</extend_5prime>")
        c3o = seq.count("<extend_3prime>")
        c3c = seq.count("</extend_3prime>")

        valid_5 = (
            c5o == 1 and c5c == 1 and
            c3o == 0 and c3c == 0 and
            seq.find("<extend_5prime>") < seq.find("</extend_5prime>")
        )

        valid_3 = (
            c3o == 1 and c3c == 1 and
            c5o == 0 and c5c == 0 and
            seq.find("<extend_3prime>") < seq.find("</extend_3prime>")
        )

        valids.append(valid_5 or valid_3)

    return torch.tensor(valids, dtype=torch.float32)

# def extend_pair_penalty(seqs: list[str], device=None) -> torch.Tensor:
#     def ordered(seq, open_tag, close_tag):
#         return seq.find(open_tag) < seq.find(close_tag)

#     penalties = []

#     for seq in seqs:
#         c5o = seq.count("<extend_5prime>")
#         c5c = seq.count("</extend_5prime>")
#         c3o = seq.count("<extend_3prime>")
#         c3c = seq.count("</extend_3prime>")

#         valid_5 = (
#             c5o == 1 and c5c == 1 and
#             c3o == 0 and c3c == 0 and
#             ordered(seq, "<extend_5prime>", "</extend_5prime>")
#         )

#         valid_3 = (
#             c3o == 1 and c3c == 1 and
#             c5o == 0 and c5c == 0 and
#             ordered(seq, "<extend_3prime>", "</extend_3prime>")
#         )

        
#         extra_penality = 0.0
#         if valid_5:
#             start_idx = seq.split().index("<extend_5prime>")
#             for i, token in enumerate(seq.split()[start_idx+1:]):
#                 if token.startswith("U_"):
#                     C2U_idx =i+start_idx
#                     break
#             end_idx = seq.split().index("</extend_5prime>")
            
#             utr5=seq.split()[C2U_idx+1:end_idx]
#             utr5=remove_prefix_utr(utr5)[::-1]
#             cds=remove_prefix_cds(seq.split()[start_idx+1:C2U_idx+1])[::-1]
#             if "ATG" in utr5.upper():
#                 extra_penality -= 1.0
#             if len(utr5) > 100 or len(utr5) < 40:
#                 extra_penality -= 1.0
#             gc_content = (utr5.upper().count("G") + utr5.upper().count("C")) / len(utr5)
#             if gc_content < 0.35 or gc_content > 0.6:
#                 extra_penality -= 1.0
            
            
#             fold_seq = utr5 + cds[:20]
#             sequence = fold_seq.upper().replace("T", "U")
#             ss, mfe = RNA.fold(sequence)
#             if  mfe < -50.0 or mfe > -5.0:
#                 extra_penality -= 1.0
#             if "(" in ss[:10] or ")" in ss[:10]:
#                 extra_penality -= 1.0
            
#             ss_AUG= ss[len(utr5)-10:len(utr5)+10]
#             if "(" in ss_AUG or ")" in ss_AUG:
#                 extra_penality -= 1.0
            
#             have_repeat = bool(re.search(r'(A{8,}|T{8,}|C{8,}|G{8,})', utr5))
#             if have_repeat:
#                 extra_penality -= 1.0
            
#         if valid_3:
#             start_idx = seq.split().index("<extend_3prime>")
#             for i, token in enumerate(seq.split()[start_idx+1:]):
#                 if token.startswith("U_"):
#                     C2U_idx =i+start_idx
#                     break
#             end_idx = seq.split().index("</extend_3prime>")
            
#             utr3=seq.split()[C2U_idx+1:end_idx]
#             utr3=remove_prefix_utr(utr3)
#             have_repeat = bool(re.search(r'(A{8,}|T{8,}|C{8,}|G{8,})', utr3))
#             if have_repeat:
#                 extra_penality -= 1.0
#             if len(utr3) > 150 or len(utr3) <80:
#                 extra_penality -= 1.0
                
#             gc_content = (utr3.upper().count("G") + utr3.upper().count("C")) / len(utr3)
#             if gc_content < 0.35 or gc_content > 0.6:
#                 extra_penality -= 1.0
 
#         penalties.append(extra_penality if (valid_5 or valid_3) else -10)

#     return torch.tensor(penalties, dtype=torch.float32, device=device)


def extend_pair_penalty(seqs: list[str],utr5_target_len=40, utr3_target_len=80,device=None) -> torch.Tensor:
    
    def ordered(seq, open_tag, close_tag):
        return seq.find(open_tag) < seq.find(close_tag)

    penalties = []

    for seq in seqs:

        tokens = seq.split()

        c5o = seq.count("<extend_5prime>")
        c5c = seq.count("</extend_5prime>")
        c3o = seq.count("<extend_3prime>")
        c3c = seq.count("</extend_3prime>")

        valid_5 = (
            c5o == 1 and c5c == 1 and
            c3o == 0 and c3c == 0 and
            ordered(seq, "<extend_5prime>", "</extend_5prime>")
        )

        valid_3 = (
            c3o == 1 and c3c == 1 and
            c5o == 0 and c5c == 0 and
            ordered(seq, "<extend_3prime>", "</extend_3prime>")
        )

        extra_penality = 0.0

        if valid_5:

            start_idx = tokens.index("<extend_5prime>")

            for i, token in enumerate(tokens[start_idx+1:]):
                if token.startswith("U_"):
                    C2U_idx = i + start_idx
                    break

            end_idx = tokens.index("</extend_5prime>")

            utr5 = tokens[C2U_idx+1:end_idx]
            utr5 = remove_prefix_utr(utr5)[::-1]
            cds = remove_prefix_cds(tokens[start_idx+1:C2U_idx+1])[::-1]

            L = len(utr5)

            # length reward (target 50)
            extra_penality -= 0.05 *abs(L - utr5_target_len)
            
            if abs(L - utr5_target_len) > 10:
                    extra_penality -= 3.0

            if "ATG" in utr5.upper():
                extra_penality -= 1.0

            gc_content = (utr5.upper().count("G") + utr5.upper().count("C")) / len(utr5)
            if gc_content < 0.35 or gc_content > 0.6:
                extra_penality -= 1.0

            fold_seq = utr5 + cds[:20]
            sequence = fold_seq.upper().replace("T", "U")

            ss, mfe = RNA.fold(sequence)

            if mfe < -50.0 or mfe > -5.0:
                extra_penality -= 1.0

            if "(" in ss[:10] or ")" in ss[:10]:
                extra_penality -= 1.0

            ss_AUG = ss[len(utr5)-10:len(utr5)+10]
            if "(" in ss_AUG or ")" in ss_AUG:
                extra_penality -= 1.0

            have_repeat = bool(re.search(r'(A{8,}|T{8,}|C{8,}|G{8,})', utr5))
            if have_repeat:
                extra_penality -= 1.0


        if valid_3:

            start_idx = tokens.index("<extend_3prime>")

            for i, token in enumerate(tokens[start_idx+1:]):
                if token.startswith("U_"):
                    C2U_idx = i + start_idx
                    break

            end_idx = tokens.index("</extend_3prime>")

            utr3 = tokens[C2U_idx+1:end_idx]
            utr3 = remove_prefix_utr(utr3)

            L = len(utr3)

            # length reward (target 100)
            extra_penality -= 0.05 *abs(L - utr3_target_len)
            if abs(L - utr3_target_len) > 20:
                    extra_penality -= 3.0
            have_repeat = bool(re.search(r'(A{8,}|T{8,}|C{8,}|G{8,})', utr3))
            if have_repeat:
                extra_penality -= 1.0

            gc_content = (utr3.upper().count("G") + utr3.upper().count("C")) / len(utr3)
            if gc_content < 0.35 or gc_content > 0.6:
                extra_penality -= 1.0

        penalties.append(extra_penality if (valid_5 or valid_3) else -8)

    return torch.tensor(penalties, dtype=torch.float32, device=device)

class Custom_PPO_Trainer(PPOTrainer):

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        
    def train(self):
        args = self.args
        accelerator = self.accelerator
        optimizer = self.optimizer
        model = self.model
        ref_policy = self.ref_model
        reward_model = self.reward_model
        processing_class = self.processing_class
        dataloader = self.dataloader
        device = accelerator.device

        def repeat_generator():
            while True:
                yield from dataloader

        iter_dataloader = iter(repeat_generator())
        bad_words_ids = [
            [processing_class.convert_tokens_to_ids(t)]
            for t in processing_class.get_vocab()
            if t not in ["U_A", "U_C", "U_T", "U_G","<|eos|>","</extend_5prime>","</extend_3prime>"]
        ]
        generation_config = GenerationConfig(
            max_new_tokens=args.response_length,
            temperature=(args.temperature + 1e-7),
            min_new_tokens=25,
            top_k=0.0,
            top_p=1.0,
            do_sample=True,
            bad_words_ids=bad_words_ids,
        )

        accelerator.print("===training policy===")
        start_time = time.time()
        stats_shape = (args.num_ppo_epochs, args.num_mini_batches, args.gradient_accumulation_steps)
        approxkl_stats = torch.zeros(stats_shape, device=device)
        pg_clipfrac_stats = torch.zeros(stats_shape, device=device)
        pg_loss_stats = torch.zeros(stats_shape, device=device)
        vf_loss_stats = torch.zeros(stats_shape, device=device)
        vf_clipfrac_stats = torch.zeros(stats_shape, device=device)
        entropy_stats = torch.zeros(stats_shape, device=device)
        ratio_stats = torch.zeros(stats_shape, device=device)
        model.train()

        # trainer state initialization
        self.state.global_step = 0
        self.state.episode = 0
        self.state.max_steps = args.num_total_batches
        self.state.num_train_epochs = args.total_episodes / self.train_dataset_len
        # Compute absolute values for logging, eval, and save if given as ratio
        if args.logging_steps is not None:
            if args.logging_steps < 1:
                self.state.logging_steps = math.ceil(self.state.max_steps * args.logging_steps)
            else:
                self.state.logging_steps = args.logging_steps
        if args.eval_steps is not None:
            if args.eval_steps < 1:
                self.state.eval_steps = math.ceil(self.state.max_steps * args.eval_steps)
            else:
                self.state.eval_steps = args.eval_steps
        if args.save_steps is not None:
            if args.save_steps < 1:
                self.state.save_steps = math.ceil(self.state.max_steps * args.save_steps)
            else:
                self.state.save_steps = args.save_steps
        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

        # backward compatibility
        if self.is_deepspeed_enabled:
            self.deepspeed = self.model
            self.model_wrapped = self.model

        for update in range(1, args.num_total_batches + 1):
            self.state.episode += 1 * args.batch_size
            data = next(iter_dataloader)
            with torch.no_grad():
                queries = data["input_ids"].to(device)
                context_length = queries.shape[1]
                responses = []
                postprocessed_responses = []
                logprobs = []
                ref_logprobs = []
                scores = []
                sequence_lengths = []
                values = []
                with unwrap_model_for_generation(
                    self.model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_model:
                    query_responses, logitss = batch_generation(
                        unwrapped_model.policy,
                        queries,
                        args.local_rollout_forward_batch_size,
                        processing_class.pad_token_id,
                        generation_config,
                    )

                for i in range(0, queries.shape[0], args.local_rollout_forward_batch_size):
                    query = queries[i : i + args.local_rollout_forward_batch_size]
                    query_response = query_responses[i : i + args.local_rollout_forward_batch_size]
                    response = query_response[:, context_length:]
                    logits = logitss[i : i + args.local_rollout_forward_batch_size]
                    logprob = selective_log_softmax(logits, response)
                    del logits
                    empty_cache()

                    if ref_policy is None:
                        with self.null_ref_context():
                            ref_output = forward(model.policy, query_response, processing_class.pad_token_id)
                    else:
                        ref_output = forward(ref_policy, query_response, processing_class.pad_token_id)
                    ref_logits = ref_output.logits[:, context_length - 1 : -1]
                    ref_logits /= args.temperature + 1e-7
                    ref_logprob = selective_log_softmax(ref_logits, response)
                    del ref_output, ref_logits
                    empty_cache()

                    # Response Processing 1. truncate response after the first occurrence of `stop_token_id`
                    postprocessed_response = response
                    if self.stop_token_id is not None:  # handle the edge case when stop_token_id exists but is 0
                        postprocessed_response = truncate_response(
                            self.stop_token_id, processing_class.pad_token_id, response
                        )

                    # Response Processing 2. run reward model on the truncated responses
                    postprocessed_query_response = torch.cat((query, postprocessed_response), 1)
                    sequence_length = first_true_indices(postprocessed_response == processing_class.pad_token_id) - 1
                    unwrapped_value_model = accelerator.unwrap_model(model).value_model
                    full_value, _, _ = get_reward(
                        unwrapped_value_model, query_response, processing_class.pad_token_id, context_length
                    )
                    value = full_value[:, context_length - 1 : -1].squeeze(-1)
                    _, score, _ = get_reward(
                        reward_model, postprocessed_query_response, processing_class.pad_token_id, context_length
                    )

                    full_seq=[" ".join(processing_class.convert_ids_to_tokens(seq)) for seq in postprocessed_query_response]
                    extend_valid = check_extend_pair_valid(full_seq).to(score.device)
                    
                    extend_token_penalty = extend_pair_penalty(full_seq, device=score.device)
                    score += extend_token_penalty

                    responses.append(response)
                    postprocessed_responses.append(postprocessed_response)
                    logprobs.append(logprob)
                    ref_logprobs.append(ref_logprob)
                    sequence_lengths.append(sequence_length)
                    scores.append(score)
                    values.append(value)
                responses = torch.cat(responses, 0)
                postprocessed_responses = torch.cat(postprocessed_responses, 0)
                logprobs = torch.cat(logprobs, 0)
                ref_logprobs = torch.cat(ref_logprobs, 0)
                sequence_lengths = torch.cat(sequence_lengths, 0)
                scores = torch.cat(scores, 0)
                values = torch.cat(values, 0)
                del (logprob, ref_logprob, full_value, value, score, unwrapped_model)
                empty_cache()
                gc.collect()

                # Response Processing 3. Filter completion. Ensure that the sample contains stop_token_id
                # Completions not passing that filter will receive a lower score.
                contain_eos_token = torch.any(postprocessed_responses == self.processing_class.eos_token_id, dim=-1)
                if self.args.missing_eos_penalty is not None:
                    scores[~contain_eos_token] -= self.args.missing_eos_penalty
                # accelerator.print(f"{scores=}, {(contain_eos_token.sum() / len(contain_eos_token))=}")

                # be very careful with `padding_mask_p1`; see https://excalidraw.com/#json=LWnzG4w2k5DjF_EOL_xPt,e2w3a-hFJ_gX5vOfeyXGTw
                response_idxs = torch.arange(responses.shape[1], device=responses.device).repeat(responses.shape[0], 1)
                padding_mask = response_idxs > sequence_lengths.unsqueeze(1)
                logprobs = torch.masked_fill(logprobs, padding_mask, INVALID_LOGPROB)
                ref_logprobs = torch.masked_fill(ref_logprobs, padding_mask, INVALID_LOGPROB)
                sequence_lengths_p1 = sequence_lengths + 1
                padding_mask_p1 = response_idxs > (sequence_lengths_p1.unsqueeze(1))
                values = torch.masked_fill(values, padding_mask_p1, 0)

                # 4. compute rewards
                # Formula used by http://joschu.net/blog/kl-approx.html for the k1 and k3 estimators
                logr = ref_logprobs - logprobs
                kl = -logr if args.kl_estimator == "k1" else (logr.exp() - 1) - logr  # Else statement is k3
                non_score_reward = -args.kl_coef * kl
                rewards = non_score_reward.clone()
                actual_start = torch.arange(rewards.size(0), device=rewards.device)
                actual_end = torch.where(sequence_lengths_p1 < rewards.size(1), sequence_lengths_p1, sequence_lengths)
                rewards[actual_start, actual_end] += scores

                # 5. whiten rewards
                if args.whiten_rewards:
                    rewards = masked_whiten(rewards, mask=~padding_mask_p1, shift_mean=False)
                    rewards = torch.masked_fill(rewards, padding_mask_p1, 0)

                # 6. compute advantages and returns
                lastgaelam = 0
                advantages_reversed = []
                gen_length = responses.shape[1]
                for t in reversed(range(gen_length)):
                    nextvalues = values[:, t + 1] if t < gen_length - 1 else 0.0
                    delta = rewards[:, t] + args.gamma * nextvalues - values[:, t]
                    lastgaelam = delta + args.gamma * args.lam * lastgaelam
                    advantages_reversed.append(lastgaelam)
                advantages = torch.stack(advantages_reversed[::-1], axis=1)
                returns = advantages + values
                advantages = masked_whiten(advantages, ~padding_mask)
                advantages = torch.masked_fill(advantages, padding_mask, 0)
                empty_cache()

            # Do multiple epochs of PPO training, with a fresh random shuffle in each epoch
            for ppo_epoch_idx in range(args.num_ppo_epochs):
                b_inds = np.random.permutation(args.local_batch_size)
                minibatch_idx = 0
                for mini_batch_start in range(0, args.local_batch_size, args.local_mini_batch_size):
                    mini_batch_end = mini_batch_start + args.local_mini_batch_size
                    mini_batch_inds = b_inds[mini_batch_start:mini_batch_end]
                    gradient_accumulation_idx = 0
                    for micro_batch_start in range(0, args.local_mini_batch_size, args.per_device_train_batch_size):
                        with accelerator.accumulate(model):
                            micro_batch_end = micro_batch_start + args.per_device_train_batch_size
                            micro_batch_inds = mini_batch_inds[micro_batch_start:micro_batch_end]
                            mb_advantage = advantages[micro_batch_inds]
                            mb_responses = responses[micro_batch_inds]
                            mb_query_responses = query_responses[micro_batch_inds]
                            mb_logprobs = logprobs[micro_batch_inds]
                            mb_return = returns[micro_batch_inds]
                            mb_values = values[micro_batch_inds]

                            output, vpred_temp = forward(model, mb_query_responses, processing_class.pad_token_id)
                            logits = output.logits[:, context_length - 1 : -1]
                            logits /= args.temperature + 1e-7
                            new_logprobs = selective_log_softmax(logits, mb_responses)
                            new_logprobs = torch.masked_fill(
                                new_logprobs, padding_mask[micro_batch_inds], INVALID_LOGPROB
                            )
                            vpred = vpred_temp[:, context_length - 1 : -1].squeeze(-1)
                            vpred = torch.masked_fill(vpred, padding_mask_p1[micro_batch_inds], 0)
                            vpredclipped = torch.clamp(
                                vpred,
                                mb_values - args.cliprange_value,
                                mb_values + args.cliprange_value,
                            )
                            vf_losses1 = torch.square(vpred - mb_return)
                            vf_losses2 = torch.square(vpredclipped - mb_return)
                            vf_loss_max = torch.max(vf_losses1, vf_losses2)
                            vf_loss = 0.5 * masked_mean(vf_loss_max, ~padding_mask_p1[micro_batch_inds])
                            vf_clipfrac = masked_mean(
                                (vf_losses2 > vf_losses1).float(), ~padding_mask_p1[micro_batch_inds]
                            )
                            logprobs_diff = new_logprobs - mb_logprobs
                            ratio = torch.exp(logprobs_diff)
                            pg_losses = -mb_advantage * ratio
                            pg_losses2 = -mb_advantage * torch.clamp(ratio, 1.0 - args.cliprange, 1.0 + args.cliprange)
                            pg_loss_max = torch.max(pg_losses, pg_losses2)
                            pg_loss = masked_mean(pg_loss_max, ~padding_mask[micro_batch_inds])
                            loss = pg_loss + args.vf_coef * vf_loss
                            accelerator.backward(loss)
                            optimizer.step()
                            optimizer.zero_grad()
                            with torch.no_grad():
                                pg_clipfrac = masked_mean(
                                    (pg_losses2 > pg_losses).float(), ~padding_mask[micro_batch_inds]
                                )
                                prob_dist = torch.nn.functional.softmax(logits, dim=-1)
                                entropy = torch.logsumexp(logits, dim=-1) - torch.sum(prob_dist * logits, dim=-1)
                                approxkl = 0.5 * (logprobs_diff**2).mean()
                                approxkl_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = approxkl
                                pg_clipfrac_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = (
                                    pg_clipfrac
                                )
                                pg_loss_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = pg_loss
                                vf_loss_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = vf_loss
                                vf_clipfrac_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = (
                                    vf_clipfrac
                                )
                                entropy_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = entropy.mean()
                                ratio_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = ratio.mean()
                        gradient_accumulation_idx += 1
                    minibatch_idx += 1
                    # del everything and empty cache
                    # fmt: off
                    del (
                        output, vpred_temp, logits, new_logprobs, vpred, vpredclipped,
                        vf_losses1, vf_losses2, vf_loss, vf_clipfrac, logprobs_diff, ratio, pg_losses, pg_losses2, pg_loss_max,
                        pg_loss, loss, pg_clipfrac, prob_dist, entropy, approxkl, mb_return,
                        mb_advantage, mb_values, mb_responses, mb_query_responses, mb_logprobs,
                    )
                    # fmt: on
                    empty_cache()
            with torch.no_grad():
                mean_kl = kl.sum(1).mean()
                mean_entropy = (-logprobs).sum(1).mean()
                mean_non_score_reward = non_score_reward.sum(1).mean()
                rlhf_reward = mean_non_score_reward + scores.mean()
                eps = int(self.state.episode / (time.time() - start_time))
                metrics = {}
                metrics["eps"] = eps
                metrics["objective/kl"] = self.accelerator.gather_for_metrics(mean_kl).mean().item()
                metrics["objective/entropy"] = self.accelerator.gather_for_metrics(mean_entropy).mean().item()
                metrics["objective/non_score_reward"] = (
                    self.accelerator.gather_for_metrics(mean_non_score_reward).mean().item()
                )
                metrics["objective/rlhf_reward"] = self.accelerator.gather_for_metrics(rlhf_reward).mean().item()
                metrics["objective/scores"] = self.accelerator.gather_for_metrics(scores.mean()).mean().item()
                metrics["format/extend_valid_rate"] = self.accelerator.gather_for_metrics(extend_valid.mean()).mean().item()
                metrics["policy/approxkl_avg"] = self.accelerator.gather_for_metrics(approxkl_stats).mean().item()
                metrics["policy/clipfrac_avg"] = self.accelerator.gather_for_metrics(pg_clipfrac_stats).mean().item()
                metrics["loss/policy_avg"] = self.accelerator.gather_for_metrics(pg_loss_stats).mean().item()
                metrics["loss/value_avg"] = self.accelerator.gather_for_metrics(vf_loss_stats).mean().item()
                metrics["val/clipfrac_avg"] = self.accelerator.gather_for_metrics(vf_clipfrac_stats).mean().item()
                metrics["policy/entropy_avg"] = self.accelerator.gather_for_metrics(entropy_stats).mean().item()
                metrics["val/ratio"] = self.accelerator.gather_for_metrics(ratio_stats).mean().item()
                metrics["val/ratio_var"] = self.accelerator.gather_for_metrics(ratio_stats).var().item()
                metrics["val/num_eos_tokens"] = (responses == processing_class.eos_token_id).sum().item()
                metrics["lr"] = self.lr_scheduler.get_last_lr()[0]
                metrics["episode"] = self.state.episode
                self.state.epoch = self.state.episode / self.train_dataset_len  # used by self.log
                self.state.global_step += 1
                self.log(metrics)

            self.lr_scheduler.step()
            self.control = self.callback_handler.on_step_end(args, self.state, self.control)
            if self.control.should_save:
                self._save_checkpoint(model, trial=None)
                self.control = self.callback_handler.on_save(self.args, self.state, self.control)
            del kl, mean_kl, mean_entropy, mean_non_score_reward, scores, metrics, non_score_reward
            empty_cache()
            gc.collect()

            if args.num_sample_generations > 0 and (update - 1) % self.sample_generations_freq == 0:
                self.generate_completions(sampling=True)
                empty_cache()
            del (
                query_responses,
                responses,
                postprocessed_responses,
                logprobs,
                ref_logprobs,
                values,
                sequence_lengths,
                contain_eos_token,
                sequence_lengths_p1,
                response_idxs,
                padding_mask,
                padding_mask_p1,
                rewards,
                actual_start,
                actual_end,
                advantages,
                returns,
            )
            empty_cache()

        # HF trainer specifics
        self.control = self.callback_handler.on_train_end(args, self.state, self.control)
        if self.control.should_save:
            self._save_checkpoint(model, trial=None)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)

    
    def generate_completions(self, sampling: bool = False):
        args = self.args
        processing_class = self.processing_class
        generation_config = GenerationConfig(
            max_new_tokens=self.args.response_length,
            temperature=(0.01 + 1e-7),
            top_k=0.0,
            top_p=1.0,
            do_sample=True,
        )

        table = defaultdict(list)
        with unwrap_model_for_generation(
            self.model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
        ) as unwrapped_model:
            for batch in self.eval_dataloader:
                query = batch["input_ids"]
                with torch.no_grad():
                    context_length = query.shape[1]
                    query_response, _ = batch_generation(
                        unwrapped_model.policy,
                        query,
                        query.shape[0],
                        processing_class.pad_token_id,
                        generation_config,
                    )
                    response = query_response[:, context_length:]
                    postprocessed_response = response
                    if self.stop_token_id is not None:  # handle the edge case when stop_token_id exists but is 0
                        postprocessed_response = truncate_response(
                            self.stop_token_id, processing_class.pad_token_id, response
                        )
                    for i in query.tolist():
                        table["query"].append(
                            gather_object(" ".join(processing_class.convert_ids_to_tokens(i)))
                        )
                    for i in postprocessed_response.tolist():
                        tokens=processing_class.convert_ids_to_tokens(i)
                        for idx, token in enumerate(tokens):
                            if token.startswith("U_"):
                                tokens[idx]=token[2:]
                        table["model response"].append(
                            gather_object(" ".join(tokens))
                        )

                    postprocessed_query_response = torch.cat((query, postprocessed_response), 1)
                    _, score, _ = get_reward(
                        self.reward_model, postprocessed_query_response, processing_class.pad_token_id, context_length
                    )
                    table["score"].extend(self.accelerator.gather_for_metrics(score).float().cpu().numpy())

                if sampling:
                    break
        df = pd.DataFrame(table)

        if self.accelerator.is_main_process:
            if is_rich_available():
                print_rich_table(df.iloc[0 : 0 + 5])
            if "wandb" in args.report_to:
                import wandb

                if wandb.run is not None:
                    wandb.log({"completions": wandb.Table(dataframe=df)})

            if "comet_ml" in args.report_to:
                log_table_to_comet_experiment(
                    name="completions.csv",
                    table=df,
                )



if __name__ == "__main__":
    from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMForSequenceClassification, mRNA_LMForCausalLM
    parser = HfArgumentParser((ScriptArguments, PPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_into_dataclasses()
    # remove output_dir if exists

    shutil.rmtree(training_args.output_dir, ignore_errors=True)

    ################
    # Model & Tokenizer
    ################
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    model_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config


    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_args.model_name_or_path)
    # tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    training_args.stop_token_id=tokenizer.eos_token_id
    reward_model = mRNA_LMForSequenceClassification.from_pretrained(
        training_args.reward_model_path,
    )
    value_model = mRNA_LMForSequenceClassification.from_pretrained(
        training_args.reward_model_path,
    )

    policy = mRNA_LMForCausalLM.from_pretrained( model_args.model_name_or_path)

    peft_config = get_peft_config(model_args)
    if peft_config is None:
        ref_policy = ProGenForCausalLM.from_pretrained( model_args.model_name_or_path)
    else:
        ref_policy = None

    ################
    # Dataset
    ################
    dataset = load_dataset(
        "json",data_files=script_args.dataset_name,split="train"
    )
    dataset = dataset.train_test_split(test_size=0.1, seed=42)



    def preprocess_function(examples, tokenizer: PreTrainedTokenizerFast):

        processed_input=[]
        for example in examples["prompt"]:
            ids=tokenizer.convert_tokens_to_ids(example.split())
            processed_input.append(ids)

        return {"input_ids": processed_input}
    

    tokenized = dataset.map(
        lambda batch: preprocess_function(batch, tokenizer,),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )
    
    def left_pad_prompt_collator(batch, tokenizer=tokenizer, max_prompt_length=None):

        prompt_ids = [torch.tensor(x["input_ids"], dtype=torch.long) for x in batch]

        # 计算 batch 最大长度
        max_len = max(len(p) for p in prompt_ids)
        if max_prompt_length is not None:
            max_len = min(max_len, max_prompt_length)

        input_ids = []
        attention_mask = []

        for p in prompt_ids:
            # truncate from left（保留 prompt 末尾）
            if len(p) > max_len:
                p = p[-max_len:]

            pad_len = max_len - len(p)

            input_ids.append(
                torch.cat([
                    torch.full((pad_len,), tokenizer.pad_token_id),
                    p
                ])
            )

            attention_mask.append(
                torch.cat([
                    torch.zeros(pad_len, dtype=torch.long),
                    torch.ones(len(p), dtype=torch.long)
                ])
            )

        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
        }
        
    trainer = Custom_PPO_Trainer(
        args=training_args,
        processing_class=tokenizer,
        data_collator=left_pad_prompt_collator,
        model=policy,
        ref_model=ref_policy,
        reward_model=reward_model,
        value_model=value_model,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        peft_config=peft_config,
    )
    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    # if training_args.push_to_hub:
    #     trainer.push_to_hub(dataset_name=script_args.dataset_name)

    # trainer.generate_completions()
