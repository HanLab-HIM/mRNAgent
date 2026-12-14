"""
checkpoint.py
=============
CheckpointManager — save / load / rotate PPO checkpoints.
"""
from __future__ import annotations

import glob
import os

import torch
import torch.nn as nn
import torch.optim as optim


def _load_agent_state_compat(agent: nn.Module, state_dict: dict) -> None:
    """Load agent weights across torch.compile/non-compile checkpoint formats.

    Checkpoints saved from a compiled LM contain keys such as
    ``lm_model._orig_mod.transformer...``.  When resuming without
    ``torch.compile`` we need the corresponding ``lm_model.transformer...``
    names.  Try the exact load first, then fall back to this prefix-normalized
    form.
    """
    try:
        agent.load_state_dict(state_dict)
        return
    except RuntimeError as exc:
        if not any("lm_model._orig_mod." in key for key in state_dict):
            raise exc

    normalized = {}
    for key, value in state_dict.items():
        normalized[key.replace("lm_model._orig_mod.", "lm_model.")] = value
    agent.load_state_dict(normalized)
    print("[Checkpoint] Normalized torch.compile '_orig_mod' keys for non-compiled resume.")


class CheckpointManager:
    def __init__(self, save_dir: str, prefix: str = "multihead_ppo", max_to_keep: int = 10):
        self.save_dir = save_dir
        self.prefix = prefix
        self.max_to_keep = max_to_keep
        os.makedirs(save_dir, exist_ok=True)

    def save(
        self,
        agent: nn.Module,
        optimizer: optim.Optimizer,
        popart,
        step: int,
        rnd_net=None,
        rnd_optimizer=None,
    ) -> str:
        path = os.path.join(self.save_dir, f"{self.prefix}_step{step}.pt")
        ckpt = {
            "step":      step,
            "agent":     agent.state_dict(),
            "optimizer": optimizer.state_dict(),
            "popart":    popart.state_dict(),
        }
        if rnd_net is not None:
            ckpt["rnd"] = rnd_net.state_dict()
        if rnd_optimizer is not None:
            ckpt["rnd_optimizer"] = rnd_optimizer.state_dict()
        torch.save(ckpt, path)
        self._rotate()
        return path

    def load_latest(
        self,
        agent: nn.Module,
        optimizer: optim.Optimizer,
        popart,
        rnd_net=None,
        rnd_optimizer=None,
    ) -> int:
        ckpts = sorted(
            glob.glob(os.path.join(self.save_dir, f"{self.prefix}_step*.pt")),
            key=os.path.getmtime,
        )
        if not ckpts:
            return 0
        ckpt = torch.load(ckpts[-1], map_location=next(agent.parameters()).device)
        _load_agent_state_compat(agent, ckpt["agent"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "popart" in ckpt:
            popart.load_state_dict(ckpt["popart"])
        if rnd_net is not None and "rnd" in ckpt:
            rnd_net.load_state_dict(ckpt["rnd"])
            print("[Checkpoint] RND network restored.")
        if rnd_optimizer is not None and "rnd_optimizer" in ckpt:
            rnd_optimizer.load_state_dict(ckpt["rnd_optimizer"])
            print("[Checkpoint] RND optimizer restored.")
        step = ckpt["step"]
        print(f"[Checkpoint] Resumed from {ckpts[-1]} at step {step}")
        return step

    def _rotate(self) -> None:
        ckpts = sorted(
            glob.glob(os.path.join(self.save_dir, f"{self.prefix}_step*.pt")),
            key=os.path.getmtime,
        )
        for old in ckpts[: -self.max_to_keep]:
            try:
                os.remove(old)
            except OSError:
                pass
