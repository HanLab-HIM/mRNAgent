"""
buffer.py
=========
RolloutBuffer — pre-allocated tensor buffer for PPO rollout collection.
"""
from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor


class RolloutBuffer:
    """Simple pre-allocated rollout buffer.

    Shapes
    ------
    obs        : (T, N, obs_dim)
    actions    : (T, N)
    logprobs   : (T, N)
    rewards    : (T, N, K)   ← per-component raw rewards [naturalness, cai, mfe]
    curiosity  : (T, N)      ← raw RND bonus (NOT a PopArt head, added directly)
    values     : (T, N, K)   ← critic output
    dones      : (T, N)
    advantages : (T, N, K)   ← filled by compute_gae
    returns    : (T, N, K)   ← filled by compute_gae
    """

    def __init__(self, n_steps: int, n_envs: int, obs_dim: int, k: int, device: torch.device):
        self.T = n_steps
        self.N = n_envs
        self.k = k
        self.device = device
        self.pos = 0

        self.obs        = torch.zeros(n_steps, n_envs, obs_dim, dtype=torch.int64, device=device)
        self.actions    = torch.zeros(n_steps, n_envs, dtype=torch.int64, device=device)
        self.logprobs   = torch.zeros(n_steps, n_envs, device=device)
        self.rewards    = torch.zeros(n_steps, n_envs, k, device=device)
        self.curiosity  = torch.zeros(n_steps, n_envs, device=device)
        self.values     = torch.zeros(n_steps, n_envs, k, device=device)
        self.dones      = torch.zeros(n_steps, n_envs, dtype=torch.bool, device=device)
        self.advantages = torch.zeros(n_steps, n_envs, k, device=device)
        self.returns    = torch.zeros(n_steps, n_envs, k, device=device)

    def add(
        self,
        obs: Tensor, actions: Tensor, logprobs: Tensor,
        values: Tensor, rewards: Tensor, curiosity: Tensor, dones: Tensor,
    ) -> None:
        t = self.pos
        self.obs[t].copy_(obs)
        self.actions[t].copy_(actions)
        self.logprobs[t].copy_(logprobs)
        self.values[t].copy_(values)
        self.rewards[t].copy_(rewards)
        self.curiosity[t].copy_(curiosity)
        self.dones[t].copy_(dones)
        self.pos = (t + 1) % self.T

    def compute_gae(
        self,
        next_obs: Tensor,
        next_done: Tensor,
        get_value_fn,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Compute per-component GAE advantages and returns in-place."""
        with torch.no_grad():
            next_value = get_value_fn(next_obs)   # (N, K)

        lastgaelam = torch.zeros(self.N, self.k, device=self.device)
        nextnonterminal = (~next_done).float()
        nextvalues = next_value
        gamma_lambda = gamma * gae_lambda  # Precompute constant

        for t in range(self.T - 1, -1, -1):
            mask = nextnonterminal.unsqueeze(-1)
            delta = self.rewards[t] + gamma * nextvalues * mask - self.values[t]
            gae_t = delta + gamma_lambda * mask * lastgaelam
            self.advantages[t] = gae_t
            lastgaelam = gae_t
            nextnonterminal = (~self.dones[t]).float()
            nextvalues = self.values[t]

        self.returns = self.advantages + self.values

    def flatten(self) -> Dict[str, Tensor]:
        """Flatten (T, N, ...) → (T*N, ...) for minibatch sampling."""
        BN = self.T * self.N
        return {
            "obs":        self.obs.view(BN, -1),
            "actions":    self.actions.view(BN),
            "logprobs":   self.logprobs.view(BN),
            "values":     self.values.view(BN, self.k),
            "rewards":    self.rewards.view(BN, self.k),
            "curiosity":  self.curiosity.view(BN),
            "advantages": self.advantages.view(BN, self.k),
            "returns":    self.returns.view(BN, self.k),
        }
