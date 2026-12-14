"""
policy_fast.py
==============
Drop-in accelerated LMActorMultiHeadPolicy for CDS RL.

Optimizations versus policy.py:
  1. get_action_and_value/evaluate_actions use one LM forward for both actor
     logits and critic features instead of two separate forwards.
  2. Synonymous-codon masks are precomputed in action space once at init time,
     avoiding per-step tokenizer calls and per-sample scatter over full vocab.

The public API is intentionally identical to LMActorMultiHeadPolicy so it can be
used by the existing trainer/ppo code without changes.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Categorical


def _layer_init(layer: nn.Linear, std: float = 1.0, bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class LMActorMultiHeadPolicyFast(nn.Module):
    """Actor-critic with a shared LM forward for actor and critic."""

    def __init__(
        self,
        lm_model,
        tokenizer,
        protein: str,
        prompt: str,
        k: int = 3,
        hidden_dim: Optional[int] = None,
        device: str = "cuda",
    ):
        super().__init__()
        from mRNA_RL.CDS_RL.core.cds_utils import CODONS, build_codon_vocab
        from mRNA_RL.CDS_RL.core.reward import CODON_SPACE

        self.lm_model = lm_model
        self.tokenizer = tokenizer
        self.protein = protein
        self.prompt = prompt
        self.k = k
        self.device = device

        self._aa_to_codon: Dict[str, List[str]] = {}
        for codon, aa in CODON_SPACE.items():
            self._aa_to_codon.setdefault(aa, []).append(codon)
        self._all_codons = CODONS

        self.codon_token_ids, self.CODON_TOKENS, _, _ = build_codon_vocab(tokenizer)
        self.n_actions = len(self.codon_token_ids)
        self.prompt_ids: List[int] = tokenizer.convert_tokens_to_ids(prompt.split())
        self.generate_id = tokenizer.convert_tokens_to_ids("<generate_CDS>")
        try:
            self.generate_pos = self.prompt_ids.index(self.generate_id)
        except ValueError:
            self.generate_pos = 0

        if hidden_dim is None:
            hidden_dim = lm_model.config.embed_dim
        self.hidden_dim = hidden_dim

        self.value_heads = nn.ModuleList([
            _layer_init(nn.Linear(hidden_dim, 1), std=1.0)
            for _ in range(k)
        ])
        self.register_buffer("reward_weights", torch.ones(k, dtype=torch.float32) / k)

        codon_id_tensor = torch.tensor(self.codon_token_ids, dtype=torch.long)
        self.register_buffer("_codon_id_tensor", codon_id_tensor, persistent=False)

        action_masks = []
        all_true = torch.ones(self.n_actions, dtype=torch.bool)
        codon_to_action = {tok.replace("C_", ""): i for i, tok in enumerate(self.CODON_TOKENS)}
        for aa in self.protein:
            valid_codons = self._aa_to_codon.get(aa)
            if not valid_codons:
                action_masks.append(all_true.clone())
                continue
            mask = torch.zeros(self.n_actions, dtype=torch.bool)
            for codon in valid_codons:
                idx = codon_to_action.get(codon)
                if idx is not None:
                    mask[idx] = True
            if not mask.any():
                mask = all_true.clone()
            action_masks.append(mask)
        if not action_masks:
            action_masks = [all_true.clone()]
        self.register_buffer("_action_mask_by_pos", torch.stack(action_masks), persistent=False)

        # Pre-allocate buffers for common operations to reduce allocation overhead
        self._max_expected_batch = 64  # Will auto-expand if needed
        self._batch_idx_buffer: Optional[torch.Tensor] = None
        self._mask_buffer: Optional[torch.Tensor] = None

    def _transformer_forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        need_logits: bool,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Return last hidden state and optional logits without all hidden layers.

        The project mRNA LM exposes ``transformer`` and ``lm_head``. Calling
        them directly avoids ``output_hidden_states=True``, which otherwise
        materializes every layer's activations for long 1000+ AA sequences.
        A fallback keeps compatibility with generic CausalLM-style models.
        """
        if hasattr(self.lm_model, "transformer") and hasattr(self.lm_model, "lm_head"):
            outputs = self.lm_model.transformer(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                return_dict=True,
            )
            hidden = outputs.last_hidden_state
            logits = self.lm_model.lm_head(hidden).to(torch.float32) if need_logits else None
            return hidden, logits

        outputs = self.lm_model(
            input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = outputs.hidden_states[-1]
        logits = outputs.logits if need_logits else None
        return hidden, logits

    def _prepare_lm_inputs(self, obs: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        obs = obs.long()
        attention_mask = (obs != self.tokenizer.pad_token_id).long()
        lengths = attention_mask.sum(dim=1)
        max_len = int(lengths.max().item())
        return obs[:, :max_len], attention_mask[:, :max_len], lengths

    def _forward_shared(self, obs: Tensor) -> Tuple[Tensor, Tensor]:
        """Return (action_logits[B,64], values[B,K]) using one LM call."""
        lm_input, lm_mask, lengths = self._prepare_lm_inputs(obs)
        B = lm_input.shape[0]
        hidden, logits = self._transformer_forward(lm_input, lm_mask, need_logits=True)
        assert logits is not None

        # Reuse pre-allocated batch_idx buffer to avoid per-call allocation
        if self._batch_idx_buffer is None or self._batch_idx_buffer.shape[0] < B:
            self._batch_idx_buffer = torch.arange(max(B, self._max_expected_batch), device=lm_input.device)
        batch_idx = self._batch_idx_buffer[:B]

        last_idx = lengths - 1
        lm_logits = logits[batch_idx, last_idx, :]
        action_logits = lm_logits.index_select(-1, self._codon_id_tensor)

        aa_idx_in_protein = lengths - self.generate_pos - 1
        valid_pos = (aa_idx_in_protein > 0) & (aa_idx_in_protein < len(self.protein))
        pos = aa_idx_in_protein.clamp(0, max(len(self.protein) - 1, 0)).to(torch.long)
        mask = self._action_mask_by_pos.index_select(0, pos)
        if not bool(valid_pos.all()):
            mask = torch.where(valid_pos.view(-1, 1), mask, torch.ones_like(mask))
        action_logits = torch.where(mask, action_logits, torch.full_like(action_logits, -1e8))

        idx = last_idx.view(-1, 1, 1).expand(-1, 1, hidden.size(-1))
        features = hidden.gather(1, idx).squeeze(1).to(dtype=torch.float32)
        values = torch.cat([h(features) for h in self.value_heads], dim=-1)
        return action_logits, values

    def _get_critic_features(self, obs: Tensor) -> Tensor:
        lm_input, lm_mask, lengths = self._prepare_lm_inputs(obs)
        hidden, _ = self._transformer_forward(lm_input, lm_mask, need_logits=False)
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, hidden.size(-1))
        return hidden.gather(1, idx).squeeze(1).to(dtype=torch.float32)

    def _lm_action_logits(self, obs_ids: Tensor) -> Tensor:
        action_logits, _ = self._forward_shared(obs_ids)
        return action_logits

    def get_value(self, obs: Tensor) -> Tensor:
        features = self._get_critic_features(obs)
        return torch.cat([h(features) for h in self.value_heads], dim=-1)

    def get_action_and_value(
        self, obs: Tensor, action: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        action_logits, values = self._forward_shared(obs)
        dist = Categorical(logits=action_logits)
        actions = dist.sample() if action is None else action
        return actions, dist.log_prob(actions), dist.entropy(), values

    def evaluate_actions(self, obs: Tensor, actions: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        action_logits, values = self._forward_shared(obs)
        dist = Categorical(logits=action_logits)
        return values, dist.log_prob(actions), dist.entropy()


LMActorMultiHeadPolicy = LMActorMultiHeadPolicyFast
