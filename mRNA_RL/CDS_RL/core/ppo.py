"""
ppo.py
======
PPO update step + reward extraction helpers.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor


def ppo_update(
    agent,
    popart,
    optimizer: optim.Optimizer,
    flat: Dict[str, Tensor],
    clip_coef: float,
    ent_coef: float,
    vf_coef: float,
    max_grad_norm: float,
    curiosity_weight: float = 0.0,
    clip_vloss: bool = True,
    norm_adv: bool = True,
    use_popart: bool = True,
    weight_value_loss: bool = False,
    mixed_precision: bool = False,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Dict[str, float]:
    """One minibatch PPO update.

    Policy loss : clipped surrogate on merged advantage:
                  sum_i(w_i * A_i)  +  curiosity_weight * raw_curiosity
    Value loss  : per-head (K heads), on PopArt-normalised or raw returns.
    Entropy     : subtracted scaled bonus.
    """
    obs        = flat["obs"].to(agent.device, non_blocking=True)
    actions    = flat["actions"].to(agent.device, non_blocking=True)
    logprobs   = flat["logprobs"].to(agent.device, non_blocking=True)
    advantages = flat["advantages"].to(agent.device, non_blocking=True)
    returns    = flat["returns"].to(agent.device, non_blocking=True)
    old_vals   = flat["values"].to(agent.device, non_blocking=True)
    curiosity  = flat["curiosity"].to(agent.device, non_blocking=True)

    _amp_dtype = next(agent.parameters()).dtype
    if _amp_dtype == torch.float32:
        _amp_dtype = torch.bfloat16

    if mixed_precision:
        with torch.autocast(device_type="cuda", dtype=_amp_dtype):
            new_values, new_logprobs, entropy = agent.evaluate_actions(obs, actions)
    else:
        new_values, new_logprobs, entropy = agent.evaluate_actions(obs, actions)

    new_values   = new_values.float()
    new_logprobs = new_logprobs.float()
    entropy      = entropy.float()

    weights = agent.reward_weights
    merged_adv = (advantages * weights.unsqueeze(0)).sum(-1)
    merged_adv = merged_adv + curiosity_weight * curiosity

    if norm_adv and merged_adv.std() > 1e-8:
        merged_adv = (merged_adv - merged_adv.mean()) / (merged_adv.std() + 1e-8)

    logratio = new_logprobs - logprobs
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1.0) - logratio).mean()
        clipfrac = ((ratio - 1.0).abs() > clip_coef).float().mean()

    pg_loss1 = -merged_adv * ratio
    pg_loss2 = -merged_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    normed_returns = popart.normalize_returns(returns) if use_popart else returns
    v_loss = torch.tensor(0.0, device=agent.device)
    for i in range(agent.k):
        nv = new_values[:, i]
        nr = normed_returns[:, i]
        if clip_vloss:
            ov = old_vals[:, i]
            v_unclipped = (nv - nr) ** 2
            v_clipped_pred = ov + torch.clamp(nv - ov, -clip_coef, clip_coef)
            v_clipped = (v_clipped_pred - nr) ** 2
            v_loss_i = 0.5 * torch.max(v_unclipped, v_clipped).mean()
        else:
            v_loss_i = 0.5 * ((nv - nr) ** 2).mean()
        if weight_value_loss:
            v_loss = v_loss + weights[i] * v_loss_i
        else:
            v_loss = v_loss + v_loss_i

    entropy_loss = entropy.mean()
    loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

    optimizer.zero_grad()
    if mixed_precision and scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
        optimizer.step()

    return {
        "pg_loss":       pg_loss.item(),
        "v_loss":        v_loss.item(),
        "entropy_loss":  entropy_loss.item(),
        "approx_kl":     approx_kl.item(),
        "old_approx_kl": old_approx_kl.item(),
        "clipfrac":      clipfrac.item(),
        "grad_norm":     grad_norm.item() if isinstance(grad_norm, Tensor) else float(grad_norm),
    }


def extract_reward_vector(
    infos: List[dict],
    reward_keys: List[str],
    device: torch.device,
) -> Tensor:
    """Extract raw per-component rewards from info dicts. → (N, K)."""
    N, K = len(infos), len(reward_keys)
    arr = np.zeros((N, K), dtype=np.float32)
    for i, info in enumerate(infos):
        for j, key in enumerate(reward_keys):
            arr[i, j] = info.get(f"raw_{key}", 0.0)
    return torch.as_tensor(arr, device=device)


def extract_curiosity(infos: List[dict], device: torch.device) -> Tensor:
    """Extract raw RND curiosity bonus from info dicts. → (N,)."""
    arr = np.array([info.get("raw_curiosity", 0.0) for info in infos], dtype=np.float32)
    return torch.as_tensor(arr, device=device)
