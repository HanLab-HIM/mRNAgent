from types import SimpleNamespace

import numpy as np
import torch

from mRNA_RL.CDS_RL.core.cds_utils import CODONS
from mRNA_RL.CDS_RL.core.env import MRNADesignEnvFast
from mRNA_RL.CDS_RL.core.reward import compute_naturalness


class FakeTokenizer:
    def __init__(self):
        tokens = ["<pad>", "<prompt>"] + [f"C_{codon}" for codon in CODONS]
        self.token_to_id = {token: i for i, token in enumerate(tokens)}
        self.id_to_token = {i: token for token, i in self.token_to_id.items()}
        self.pad_token_id = self.token_to_id["<pad>"]
        self.vocab_size = len(tokens)

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self.token_to_id[tokens]
        return [self.token_to_id[token] for token in tokens]

    def convert_ids_to_tokens(self, ids):
        return [self.id_to_token[int(token_id)] for token_id in ids]


class RecordingRewardPipeline:
    def __init__(self):
        self.initial_cds = None
        self.initial_tokens = None
        self.steps = []

    def reset(self, initial_cds="", initial_tokens=None):
        self.initial_cds = initial_cds
        self.initial_tokens = list(initial_tokens or [])

    def step(self, cds_seq, current_tokens, obs, force_metrics=False):
        self.steps.append((cds_seq, list(current_tokens), force_metrics))
        return 1.25, {"cds": cds_seq, "ss": "." * len(cds_seq)}


class FakeLM(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.vocab_size = vocab_size

    def forward(self, input_ids):
        batch, length = input_ids.shape
        values = torch.arange(
            batch * length * self.vocab_size,
            dtype=torch.float32,
            device=input_ids.device,
        )
        logits = values.reshape(batch, length, self.vocab_size) / 17.0
        return SimpleNamespace(logits=logits + self.anchor)


def test_fast_env_uses_prompt_seed_codon_and_appends_in_constant_time():
    tokenizer = FakeTokenizer()
    rewards = RecordingRewardPipeline()
    env = MRNADesignEnvFast(
        tokenizer=tokenizer,
        protein="VV",
        prompt="<prompt> C_GTG",
        reward_pipeline=rewards,
        max_len=4,
    )

    obs, _ = env.reset(seed=7)
    expected_prompt = tokenizer.convert_tokens_to_ids(["<prompt>", "C_GTG"])
    np.testing.assert_array_equal(obs[:2], expected_prompt)
    assert rewards.initial_cds == "GTG"
    assert rewards.initial_tokens == expected_prompt

    action = env.action_to_codon_id.index(tokenizer.token_to_id["C_GTC"])
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert next_obs[2] == tokenizer.token_to_id["C_GTC"]
    assert (reward, terminated, truncated) == (1.25, False, False)
    assert rewards.steps[0][0] == "GTGGTC"
    assert info["cds_len"] == 2


def test_fast_naturalness_matches_explicit_log_p_plus_eps_formula():
    model = FakeLM(vocab_size=12)
    prompt_ids = [1, 2, 3]
    cds_ids = [4, 5, 6]
    eps = 1e-8

    all_ids = prompt_ids + cds_ids
    input_ids = torch.tensor(all_ids).unsqueeze(0)
    logits = model(input_ids).logits[0].float()
    pred_logits = logits[len(prompt_ids) - 2 : -1]
    target_ids = input_ids[0, len(prompt_ids) - 1 :]
    target_probs = torch.softmax(pred_logits, dim=-1)[
        torch.arange(target_ids.numel()), target_ids
    ]
    expected = float(torch.exp(torch.log(target_probs + eps).mean()).item())

    actual = compute_naturalness(model, prompt_ids, cds_ids, "cpu", eps=eps)
    assert actual == expected


def test_checkpoint_loader_accepts_compiled_and_plain_backbone_keys():
    from mRNA_RL.CDS_RL.core.checkpoint import _load_agent_state_compat

    source = torch.nn.Module()
    source.lm_model = torch.nn.Linear(3, 2)
    source.value_heads = torch.nn.Linear(3, 1)
    target = torch.nn.Module()
    target.lm_model = torch.nn.Linear(3, 2)
    target.value_heads = torch.nn.Linear(3, 1)
    for compiled in (False, True):
        state = {
            key.replace("lm_model.", "lm_model._orig_mod.") if compiled else key: value
            for key, value in source.state_dict().items()
        }
        _load_agent_state_compat(target, state)
        for key, value in source.state_dict().items():
            torch.testing.assert_close(target.state_dict()[key], value)
