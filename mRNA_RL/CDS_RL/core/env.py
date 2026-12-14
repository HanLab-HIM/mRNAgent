"""
env_fast.py
===========
Drop-in accelerated gymnasium environment for mRNA CDS RL.

Optimization versus env.py
--------------------------
The original ``MRNADesignEnv.step()`` rebuilds the full token list back into a
string and re-parses the CDS on every single step:

    text = self.tokenizer.convert_ids_to_tokens(self._current_tokens)   # O(T)
    cds_tokens = text[self.mRNA_offset - 1:]
    cds_seq = remove_prefix_cds(cds_tokens)                             # O(T)

For a long protein (e.g. SPIKE_SARS2, ~1260 codons) this is O(T) per step and
O(T^2) per episode, dominated by the per-token tokenizer lookup list build.

``MRNADesignEnvFast`` instead:

  * Maintains ``self._cds_seq`` (a Python ``str``) directly.
  * ``reset()`` initialises ``self._cds_seq`` from the prompt's trailing
    codon token, matching the standard environment for any valid prompt.
  * ``step(action)`` only appends the chosen codon's bare 3-nt string,
    avoiding any per-step token→string rebuild.

The public surface is identical to ``MRNADesignEnv``:
  * ``current_tokens`` / obs / action_space / observation_space /
    reward_pipeline wiring all unchanged.
  * ``info["cds_len"]`` is the number of CDS codons emitted so far
    (== ``len(self._cds_seq) // 3``), matching the original semantics where
    ``cds_len`` was ``len(cds_tokens)`` (number of C_* tokens).
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from mRNA_RL.CDS_RL.core.reward import RewardPipeline
from mRNA_RL.CDS_RL.core.cds_utils import CODONS, build_codon_vocab


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class MRNADesignEnvFast(gym.Env):
    """Single-agent CDS generation env with append-only CDS string tracking.

    Functionally equivalent to ``MRNADesignEnv``; only the per-step CDS-string
    reconstruction is avoided. Reward is still fully delegated to
    ``RewardPipeline`` (see reward.py / reward_fast.py).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        tokenizer,
        protein: str,
        prompt: str,
        reward_pipeline: RewardPipeline,
        max_len: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.tokenizer = tokenizer
        self.protein = protein
        self.prompt_ids: List[int] = tokenizer.convert_tokens_to_ids(prompt.split())
        self.max_len = max_len
        self.mRNA_offset = len(self.prompt_ids)

        self.action_space = spaces.Discrete(len(CODONS))
        self.observation_space = spaces.Box(
            low=0,
            high=self.tokenizer.vocab_size - 1,
            shape=(self.max_len,),
            dtype=np.int64,
        )

        # action 0-63 → sorted token ids (same ordering as the original env)
        codon_token_ids, _, id2codon, _ = build_codon_vocab(tokenizer)
        self.action_to_codon_id: List[int] = codon_token_ids
        # action 0-63 → bare 3-nt codon string ("ATG", ...) for O(1) append.
        # Uses build_codon_vocab's id2codon so it stays consistent with the
        # sorted action ordering above.
        self._action_to_codon_str: List[str] = [
            id2codon[tid] for tid in codon_token_ids
        ]
        self._id_to_codon_str = id2codon

        self._current_tokens: List[int] = []
        self._cds_seq: str = ""
        self._obs: Optional[np.ndarray] = None
        self.reward_pipeline = reward_pipeline

    # ------------------------------------------------------------------
    # Gym interface
    # ------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):  # noqa: ARG002
        super().reset(seed=seed)
        self._current_tokens = list(self.prompt_ids)
        self._obs = np.full((self.max_len,), fill_value=self.tokenizer.pad_token_id, dtype=np.int64)
        self._obs[: len(self._current_tokens)] = np.asarray(self._current_tokens, dtype=np.int64)
        # The standard env treats the prompt's trailing C_* token as the first
        # CDS codon. Resolve it dynamically instead of assuming C_ATG so this
        # remains a true drop-in replacement for custom prompts.
        trailing_token_id = self._current_tokens[-1] if self._current_tokens else None
        self._cds_seq = self._id_to_codon_str.get(trailing_token_id, "")

        # Seed reward-pipeline baselines with the prompt-only state so the
        # first codon step does not produce a spurious delta spike.
        self.reward_pipeline.reset(
            initial_cds=self._cds_seq,
            initial_tokens=self._current_tokens,
        )
        return self._get_obs(), {}

    def step(self, action: int):
        codon_token_id = self.action_to_codon_id[int(action)]
        self._current_tokens.append(codon_token_id)
        if self._obs is None:
            self._obs = np.full((self.max_len,), fill_value=self.tokenizer.pad_token_id, dtype=np.int64)
        pos = len(self._current_tokens) - 1
        if pos < self.max_len:
            self._obs[pos] = codon_token_id
        # O(1) append of the bare 3-nt codon string — no per-step token→str rebuild.
        self._cds_seq += self._action_to_codon_str[int(action)]

        obs = self._get_obs()
        done = len(self._current_tokens) >= self.max_len
        reward, info = self.reward_pipeline.step(
            cds_seq=self._cds_seq,
            current_tokens=self._current_tokens,
            obs=obs,
            force_metrics=done,
        )

        info["step_reward"] = reward
        # cds_len = number of CDS codons emitted, same semantics as original
        # (len(cds_tokens) == len(self._cds_seq) // 3).
        info["cds_len"] = len(self._cds_seq) // 3
        if not done:
            # Training only needs raw_* rewards on intermediate steps. Keeping
            # full CDS/SS strings in every SubprocVecEnv info dict creates
            # avoidable IPC overhead for 1000+ AA proteins.
            info.pop("cds", None)
            info.pop("ss", None)
        return obs, float(reward), bool(done), False, info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        if self._obs is None:
            self._obs = np.full((self.max_len,), fill_value=self.tokenizer.pad_token_id, dtype=np.int64)
            self._obs[: len(self._current_tokens)] = np.asarray(self._current_tokens, dtype=np.int64)
        return self._obs.copy()
