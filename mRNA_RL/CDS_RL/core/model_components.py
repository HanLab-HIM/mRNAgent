"""
model_components.py
===================
Neural-network building blocks for CDS RL training.

Classes
-------
RNDNetwork — Random Network Distillation for intrinsic curiosity
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# RND Network
# ---------------------------------------------------------------------------

class RNDNetwork(nn.Module):
    """
    Random Network Distillation (Burda et al., arXiv:1810.12894).

    A frozen *target_network* and a trained *predictor_network* share the
    same architecture.  The intrinsic reward is the MSE between their outputs:
    high for novel observations, low for familiar ones.
    """

    def __init__(self, obs_dim: int, hidden_dim: int = 2048) -> None:
        super().__init__()
        self.target_network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.predictor_network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        # Target weights are fixed
        for param in self.target_network.parameters():
            param.requires_grad = False

    def forward(self, obs: Tensor) -> Tuple[Tensor, Tensor]:
        with torch.no_grad():
            target_feature = self.target_network(obs)
        pred_feature = self.predictor_network(obs)
        return target_feature, pred_feature

    def compute_rnd_intrinsic_reward(self, obs: Tensor) -> Tensor:
        target_feature, pred_feature = self.forward(obs)
        return (target_feature - pred_feature).pow(2).mean(dim=1)

