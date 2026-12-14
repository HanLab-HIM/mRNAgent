"""
popart.py
=========
PopArt reward normalisation for MultiHead PPO (Hessel et al. 2019).
"""
from __future__ import annotations

import math
from typing import Dict, List

import torch


# ===========================================================================
# MultiHead PopArt — used by mRNA_CDS_RL_MultiHead / finetune_cds
# ===========================================================================

class PopArtHead:
    """PopArt state for one value head (one nn.Linear).

    Algorithm (Hessel et al. 2019, Algorithm 1):
      ART step: update EMA of μ and ν = E[R²] → derive σ = sqrt(ν - μ²)
      POP step: rescale W and b so that σ_new·h(x)·W + b is preserved
                i.e.  W' = W·(σ_old/σ_new),  b' = (b·σ_old + μ_old - μ_new) / σ_new
      Normalise target: ŷ = (y - μ_new) / σ_new  → unit-variance regression
    """

    def __init__(self, head: "torch.nn.Linear", beta: float = 0.9999, warmup: int = 50):
        self.head = head
        self.beta = beta
        self.warmup = warmup
        self.update_count = 0

        self.mu: float = 0.0
        self.nu: float = 1.0
        self.sigma: float = 1.0
        self.mu_new: float = 0.0
        self.sigma_new: float = 1.0

    def compute_art(self, returns: "torch.Tensor") -> None:
        self.update_count += 1
        batch_mean = returns.mean().item()
        batch_mean_sq = (returns ** 2).mean().item()
        self.mu_new = self.beta * self.mu + (1.0 - self.beta) * batch_mean
        self.nu = self.beta * self.nu + (1.0 - self.beta) * batch_mean_sq
        var_new = self.nu - self.mu_new ** 2
        self.sigma_new = math.sqrt(max(var_new, 1e-8))

    def apply_pop_and_commit(self) -> None:
        if self.is_warmup():
            return
        ratio = self.sigma / (self.sigma_new + 1e-8)
        with torch.no_grad():
            self.head.weight.data.mul_(ratio)
            self.head.bias.data.mul_(ratio).add_(
                (self.mu - self.mu_new) / (self.sigma_new + 1e-8)
            )
        self.mu = self.mu_new
        self.sigma = self.sigma_new

    def normalize(self, returns: "torch.Tensor") -> "torch.Tensor":
        return (returns - self.mu_new) / (self.sigma_new + 1e-8)

    def is_warmup(self) -> bool:
        return self.update_count < self.warmup

    def stats_dict(self, name: str) -> Dict[str, float]:
        return {
            f"popart/{name}_mu": self.mu,
            f"popart/{name}_sigma": self.sigma,
            f"popart/{name}_mu_new": self.mu_new,
            f"popart/{name}_sigma_new": self.sigma_new,
        }


class PopArtMultiHead:
    """Manages K independent PopArtHead instances (one per reward component).

    Parameters
    ----------
    value_heads : nn.ModuleList of K nn.Linear layers
    reward_keys : list of K names (for logging)
    beta        : EMA decay shared across all heads
    warmup      : warmup steps shared across all heads
    """

    def __init__(
        self,
        value_heads: "torch.nn.ModuleList",
        reward_keys: List[str],
        beta: float = 0.9999,
        warmup: int = 50,
    ):
        assert len(value_heads) == len(reward_keys)
        self.reward_keys = reward_keys
        self.k = len(reward_keys)
        self.heads: List[PopArtHead] = [
            PopArtHead(value_heads[i], beta=beta, warmup=warmup)
            for i in range(self.k)
        ]

    def compute_art(self, returns: "torch.Tensor") -> None:
        """Update EMA stats for all heads. returns: (B, K)."""
        for i, head in enumerate(self.heads):
            head.compute_art(returns[:, i])

    def apply_pop_and_commit(self) -> None:
        for head in self.heads:
            head.apply_pop_and_commit()

    def normalize_returns(self, returns: "torch.Tensor") -> "torch.Tensor":
        """Normalise per-head returns. returns: (B, K) → (B, K)."""
        import torch as _torch
        out = _torch.zeros_like(returns)
        for i, head in enumerate(self.heads):
            if head.is_warmup():
                out[:, i] = returns[:, i]
            else:
                out[:, i] = head.normalize(returns[:, i])
        return out

    def get_stats_dict(self) -> Dict[str, float]:
        result: Dict[str, float] = {}
        for head, name in zip(self.heads, self.reward_keys):
            result.update(head.stats_dict(name))
        return result

    def state_dict(self) -> list:
        return [(h.mu, h.sigma, h.nu, h.update_count, h.mu_new, h.sigma_new)
                for h in self.heads]

    def load_state_dict(self, states: list) -> None:
        for h, (mu, sigma, nu, count, mu_new, sigma_new) in zip(self.heads, states):
            h.mu, h.sigma, h.nu = mu, sigma, nu
            h.update_count = count
            h.mu_new, h.sigma_new = mu_new, sigma_new
