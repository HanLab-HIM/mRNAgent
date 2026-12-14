import sys
from pathlib import Path

import pytest
import torch
from datasets import Dataset

UTR_PPO_DIR = Path(__file__).resolve().parents[1] / "mRNA_RL" / "UTR_RL" / "UTR_PPO"
sys.path.insert(0, str(UTR_PPO_DIR))

from utr_constraints import (  # noqa: E402
    TASK_3PRIME,
    TASK_5PRIME,
    BalancedTaskBatchSampler,
    TaskAwareUTRLogitsProcessor,
    apply_utr_action_mask,
)


TOKEN_IDS = {"bases": [1, 2, 3, 4], "close5": 5, "close3": 6, "eos": 7}
BOUNDS = {TASK_5PRIME: (30, 50), TASK_3PRIME: (60, 100)}


def _allowed(logits):
    floor = torch.finfo(logits.dtype).min
    return set((logits > floor).nonzero().flatten().tolist())


@pytest.mark.parametrize(
    ("task", "prefix_len", "expected"),
    [
        (TASK_5PRIME, 29, {1, 2, 3, 4}),
        (TASK_5PRIME, 30, {1, 2, 3, 4, 5}),
        (TASK_5PRIME, 50, {5}),
        (TASK_3PRIME, 59, {1, 2, 3, 4}),
        (TASK_3PRIME, 60, {1, 2, 3, 4, 6}),
        (TASK_3PRIME, 100, {6}),
    ],
)
def test_task_specific_min_max_and_close_tag(task, prefix_len, expected):
    masked = apply_utr_action_mask(
        torch.zeros(1, 1, 10), torch.zeros(1, 1, dtype=torch.long),
        torch.tensor([task]), torch.tensor([prefix_len]), TOKEN_IDS, BOUNDS,
    )
    assert _allowed(masked[0, 0]) == expected


def test_only_eos_is_allowed_after_matching_close():
    response = torch.tensor([[1, 2, 5, 7]])
    masked = apply_utr_action_mask(
        torch.zeros(1, 4, 10), response, torch.tensor([TASK_5PRIME]),
        torch.tensor([28]), TOKEN_IDS, BOUNDS,
    )
    assert _allowed(masked[0, 3]) == {TOKEN_IDS["eos"]}


def test_kozak_prefix_counts_toward_generation_limit():
    processor = TaskAwareUTRLogitsProcessor(
        2, torch.tensor([TASK_5PRIME]), torch.tensor([6]), TOKEN_IDS, BOUNDS
    )
    # 44 generated bases + six prompt bases reaches the total maximum of 50.
    input_ids = torch.tensor([[8, 8] + [1] * 44])
    assert _allowed(processor(input_ids, torch.zeros(1, 10))[0]) == {TOKEN_IDS["close5"]}


def test_rollout_and_sequence_masks_have_the_same_next_action_set():
    generated = torch.tensor([[1] * 24])
    processor = TaskAwareUTRLogitsProcessor(
        2, torch.tensor([TASK_5PRIME]), torch.tensor([6]), TOKEN_IDS, BOUNDS
    )
    rollout = processor(torch.cat((torch.tensor([[8, 8]]), generated), 1), torch.zeros(1, 10))
    sequence = apply_utr_action_mask(
        torch.zeros(1, 25, 10), torch.cat((generated, torch.zeros(1, 1, dtype=torch.long)), 1),
        torch.tensor([TASK_5PRIME]), torch.tensor([6]), TOKEN_IDS, BOUNDS,
    )
    assert _allowed(rollout[0]) == _allowed(sequence[0, -1])


def test_balanced_sampler_has_equal_tasks_in_every_batch():
    task_ids = [TASK_5PRIME] * 12 + [TASK_3PRIME] * 12
    sampler = BalancedTaskBatchSampler(task_ids, batch_size=8, seed=3)
    for batch in sampler:
        assert sum(task_ids[index] == TASK_5PRIME for index in batch) == 4
        assert sum(task_ids[index] == TASK_3PRIME for index in batch) == 4


class _FakeTokenizer:
    pad_token_id = 0

    def convert_tokens_to_ids(self, tokens):
        return list(range(10, 10 + len(tokens)))


def test_preprocessing_preserves_full_prompt_and_task_metadata():
    pytest.importorskip("RNA")
    from mRNA_utr_ppo_trl import _make_left_pad_collator, _preprocess_dataset

    cds = ["C_ATG", "C_GCC", "C_TAA"]
    prompt5 = " ".join(["<extend_5prime>", *cds, "U_C", "U_C"])
    prompt3 = " ".join(["<extend_3prime>", *cds])
    raw = Dataset.from_dict({"task": ["extend_5prime", "extend_3prime"], "prompt": [prompt5, prompt3]})
    tokenized = _preprocess_dataset(raw, _FakeTokenizer())
    assert tokenized[0]["task"] == "extend_5prime"
    assert tokenized[0]["prompt_utr_prefix_len"] == 2
    assert len(tokenized[0]["input_ids"]) == len(prompt5.split())
    batch = _make_left_pad_collator(_FakeTokenizer())([tokenized[0], tokenized[1]])
    assert batch["task_id"].tolist() == [TASK_5PRIME, TASK_3PRIME]
    assert batch["attention_mask"][0].sum().item() == len(prompt5.split())


def test_collator_refuses_to_truncate_complete_cds():
    pytest.importorskip("RNA")
    from mRNA_utr_ppo_trl import _make_left_pad_collator

    collator = _make_left_pad_collator(_FakeTokenizer(), max_prompt_length=2)
    with pytest.raises(ValueError, match="refusing to truncate the CDS"):
        collator([{"input_ids": [1, 2, 3], "task_id": 0, "prompt_utr_prefix_len": 0, "task": "extend_5prime"}])
