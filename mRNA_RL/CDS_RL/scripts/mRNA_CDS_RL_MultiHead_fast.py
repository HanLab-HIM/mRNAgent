"""
mRNA_CDS_RL_MultiHead_fast.py
========================
Multi-value-head PPO training entry point for mRNA CDS design.

All implementation is split into dedicated modules:
  popart.py      — PopArtHead, PopArtMultiHead
  policy.py      — LMActorMultiHeadPolicy
  buffer.py      — RolloutBuffer
  ppo.py         — ppo_update, extract_reward_vector, extract_curiosity
  checkpoint.py  — CheckpointManager
  logger.py      — EpisodeTableLogger
  trainer.py     — run_training, _evaluate, _make_env

This file only owns REWARD_KEYS, K, and the Hydra entry point.

Usage:
  python -m mRNA_RL.CDS_RL.scripts.mRNA_CDS_RL_MultiHead_fast
  python -m mRNA_RL.CDS_RL.scripts.mRNA_CDS_RL_MultiHead_fast ppo.learning_rate=1e-4
  python -m mRNA_RL.CDS_RL.scripts.mRNA_CDS_RL_MultiHead_fast env.train_n_envs=4
"""
from __future__ import annotations

import atexit
import os
import random
import sys
from pathlib import Path
from typing import List

import hydra
import numpy as np
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from stable_baselines3.common.vec_env import SubprocVecEnv

os.environ["HF_HOME"] = "/root/autodl-tmp/huggingface_cache/"
sys.path.append(str(Path(__file__).resolve().parents[3]))

from mRNA_RL.CDS_RL.core.policy import LMActorMultiHeadPolicyFast as LMActorMultiHeadPolicy
from mRNA_RL.CDS_RL.core.trainer import run_training, _make_env

# ---------------------------------------------------------------------------
# Reward component keys (must match RewardPipeline info keys: raw_<key>)
# Curiosity (RND) is NOT a separate PopArt head — it is added as a direct
# scalar bonus (curiosity_weight * raw_curiosity) to the merged advantage.
# ---------------------------------------------------------------------------
REWARD_KEYS: List[str] = ["naturalness", "cai", "mfe"]
K = len(REWARD_KEYS)  # number of PopArt value heads (3)


# ===========================================================================
# Hydra entry point
# ===========================================================================

@hydra.main(
    config_path=str(Path(__file__).resolve().parents[2] / "conf" / "cds_ppo"),
    config_name="train_config",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMForCausalLM
    from transformers import PreTrainedTokenizerFast
    from utils.utils import prefix_amino_acid
    from mRNA_RL.CDS_RL.core.model_components import RNDNetwork
    from mRNA_RL.CDS_RL.core.reward import build_default_pipeline

    print(OmegaConf.to_yaml(cfg))

    # ── Seeding ─────────────────────────────────────────────────────────────
    seed = cfg.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    # ── Paths ────────────────────────────────────────────────────────────────
    save_base = cfg.paths.save_base_dir
    model_save_path = os.path.join(save_base, "model_checkpoints_multihead")
    os.makedirs(model_save_path, exist_ok=True)

    # ── Model / tokenizer ────────────────────────────────────────────────────
    fast_train_profile = str(cfg.get("fast_train_profile", "full")).lower()
    if fast_train_profile not in {"full", "value_only"}:
        raise ValueError("fast_train_profile must be one of ['full', 'value_only']")
    if fast_train_profile == "value_only":
        cfg.model.freeze_backbone = True
        print("[FastTrain] profile=value_only: freezing LM backbone; only lightweight heads are trained")
    else:
        print("[FastTrain] profile=full: training all parameters allowed by model.freeze_backbone")

    TOKENIZER = PreTrainedTokenizerFast.from_pretrained(cfg.model.checkpoint_path)

    _dtype_str = cfg.model.get("dtype", "float32")
    _dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    _model_dtype = _dtype_map.get(_dtype_str, torch.float32)
    if _dtype_str != "float32":
        print(f"[Memory] Loading LM in {_dtype_str} (weight mem ×0.5)")

    LM_MODEL = mRNA_LMForCausalLM.from_pretrained(
        cfg.model.checkpoint_path,
        torch_dtype=_model_dtype,
    ).to(cfg.ppo.device)
    if cfg.model.get("torch_compile", False):
        compile_mode = cfg.model.get("compile_mode", "reduce-overhead")
        print(f"[Speed] torch.compile ENABLED (mode={compile_mode})")
        LM_MODEL = torch.compile(LM_MODEL, mode=compile_mode)
    for param in LM_MODEL.parameters():
        param.requires_grad = not cfg.model.freeze_backbone

    use_grad_ckpt = cfg.model.get("gradient_checkpointing", False)
    if use_grad_ckpt:
        LM_MODEL.gradient_checkpointing_enable()
        LM_MODEL.config.gradient_checkpointing = True
        print("[Memory] Gradient checkpointing ENABLED")

    # ── Protein / prompt ─────────────────────────────────────────────────────
    protein = cfg.protein.sequence
    fast_test_len = cfg.get("fast_test_protein_len", 0)
    if fast_test_len:
        fast_test_len = int(fast_test_len)
        if fast_test_len < 2:
            raise ValueError("fast_test_protein_len must be >= 2")
        protein = "M" + "A" * (fast_test_len - 2) + "*"
        print(f"[FastTest] Using synthetic long protein length={fast_test_len}")
    display_protein = protein[:-1] if protein.endswith("*") else protein

    # Fast-only convenience mode for long proteins. It keeps exact-reward
    # behaviour opt-in: by default, all reward settings are still read from
    # cfg.reward exactly as before. When enabled, only missing reward knobs are
    # filled with long-protein defaults; explicit command-line overrides win.
    fast_long_mode = bool(cfg.get("fast_long_protein_mode", False))
    fast_long_min_aa = int(cfg.get("fast_long_min_aa", 1000))
    fast_long_profile = str(cfg.get("fast_long_profile", "balanced")).lower()
    fast_long_defaults = {
        "balanced": {"mfe_interval": 50, "nat_interval": 50, "mfe_window_nt": 600},
        "aggressive": {"mfe_interval": 50, "nat_interval": 50, "mfe_window_nt": 300},
    }
    if fast_long_profile not in fast_long_defaults:
        raise ValueError(
            "fast_long_profile must be one of "
            f"{sorted(fast_long_defaults)}, got {fast_long_profile!r}"
        )
    profile_defaults = fast_long_defaults[fast_long_profile]
    reward_mfe_interval = cfg.reward.get("mfe_interval", None)
    reward_nat_interval = cfg.reward.get("nat_interval", None)
    reward_mfe_window_nt = cfg.reward.get("mfe_window_nt", None)
    if fast_long_mode and len(display_protein) >= fast_long_min_aa:
        if reward_mfe_interval is None:
            override = cfg.get("fast_long_mfe_interval", None)
            reward_mfe_interval = int(profile_defaults["mfe_interval"] if override is None else override)
        if reward_nat_interval is None:
            override = cfg.get("fast_long_nat_interval", None)
            reward_nat_interval = int(profile_defaults["nat_interval"] if override is None else override)
        if reward_mfe_window_nt is None:
            override = cfg.get("fast_long_mfe_window_nt", None)
            reward_mfe_window_nt = int(profile_defaults["mfe_window_nt"] if override is None else override)
        print(
            "[FastLong] enabled "
            f"profile={fast_long_profile} "
            f"protein_aa={len(display_protein)} "
            f"mfe_interval={reward_mfe_interval} "
            f"nat_interval={reward_nat_interval} "
            f"mfe_window_nt={reward_mfe_window_nt}"
        )
    else:
        reward_mfe_interval = 1 if reward_mfe_interval is None else reward_mfe_interval
        reward_nat_interval = 1 if reward_nat_interval is None else reward_nat_interval
        reward_mfe_window_nt = 0 if reward_mfe_window_nt is None else reward_mfe_window_nt

    A_protein = " ".join(prefix_amino_acid(display_protein))
    prompt = (
        f"<species> {cfg.protein.species} </species> | "
        f"<protein> {A_protein} </protein> | "
        f"<generate_CDS> C_ATG"
    )
    prompt_ids = TOKENIZER.convert_tokens_to_ids(prompt.split())
    max_len = len(protein) + len(prompt_ids) - 1

    # ── Feature toggles ──────────────────────────────────────────────────────
    use_rnd    = cfg.get("use_rnd", True)
    use_popart = cfg.get("use_popart", True)

    # ── RND ──────────────────────────────────────────────────────────────────
    if use_rnd:
        RND_net = RNDNetwork(obs_dim=max_len, hidden_dim=cfg.rnd.hidden_dim)
        rnd_optimizer = torch.optim.Adam(
            RND_net.predictor_network.parameters(), lr=cfg.rnd.lr
        )
    else:
        RND_net, rnd_optimizer = None, None

    # ── Reward pipeline ───────────────────────────────────────────────────────
    reward_weights_cfg = {
        "cai":         cfg.reward.cai_weight,
        "mfe":         cfg.reward.mfe_weight,
        "naturalness": cfg.reward.naturalness_weight,
        "curiosity":   cfg.reward.curiosity_weight,
    }
    reward_pipeline = build_default_pipeline(
        score_model=LM_MODEL,
        tokenizer=TOKENIZER,
        prompt_len=len(prompt_ids),
        device=cfg.ppo.device,
        weights=reward_weights_cfg,
        use_rnd=use_rnd,
        rnd_model=RND_net,
        rnd_optimizer=rnd_optimizer,
        min_codons=cfg.reward.get("min_codons", 5),
        mfe_interval=reward_mfe_interval,
        nat_interval=reward_nat_interval,
        mfe_window_nt=reward_mfe_window_nt,
        mfe_backend=cfg.reward.get("mfe_backend", "vienna"),
        linearfold_binary=cfg.reward.get("linearfold_binary", None),
        linearfold_beam_size=cfg.reward.get("linearfold_beam_size", 100),
        compile_score_model=cfg.reward.get("compile_score_model", False),
    )

    # ── Environments ──────────────────────────────────────────────────────────
    n_envs      = cfg.env.train_n_envs
    n_eval_envs = cfg.env.get("eval_n_envs", 1)
    env_kwargs = dict(
        tokenizer=TOKENIZER,
        protein=protein,
        prompt=prompt,
        max_len=max_len,
        reward_pipeline=reward_pipeline,
        reward_keys=REWARD_KEYS,
        reward_weights={key: float(reward_weights_cfg[key]) for key in REWARD_KEYS},
        curiosity_weight=float(reward_weights_cfg.get("curiosity", 0.0)),
    )
    train_vec_env = SubprocVecEnv(
        [_make_env(**env_kwargs, seed=i) for i in range(n_envs)]
    )
    eval_vec_env = SubprocVecEnv(
        [_make_env(**env_kwargs, seed=1000 + i) for i in range(n_eval_envs)]
    )

    # ── Policy ────────────────────────────────────────────────────────────────
    rw = torch.tensor(
        [reward_weights_cfg[key] for key in REWARD_KEYS],
        dtype=torch.float32,
    )
    rw = rw / rw.sum()

    policy = LMActorMultiHeadPolicy(
        lm_model=LM_MODEL,
        tokenizer=TOKENIZER,
        protein=protein,
        prompt=prompt,
        k=K,
        hidden_dim=LM_MODEL.config.embed_dim,
        device=cfg.ppo.device,
    ).to(cfg.ppo.device)
    policy.reward_weights.copy_(rw)

    # ── W&B ───────────────────────────────────────────────────────────────────
    suffix = ("_rnd" if use_rnd else "") + ("_popart" if use_popart else "")
    run_name = cfg.callbacks.wandb.run_name + "_multihead" + suffix
    wandb.init(
        project=cfg.callbacks.wandb.project,
        name=run_name,
        save_code=True,
        config=OmegaConf.to_container(cfg, resolve=True),
    )

    # ── Graceful env cleanup ──────────────────────────────────────────────────
    def _close_envs():
        for ve in (train_vec_env, eval_vec_env):
            try:
                ve.close()
            except Exception:
                pass

    atexit.register(_close_envs)

    # ── Training ──────────────────────────────────────────────────────────────
    try:
        run_training(
            agent=policy,
            envs=train_vec_env,
            eval_envs=eval_vec_env,
            reward_keys=REWARD_KEYS,
            n_steps=cfg.ppo.n_steps,
            n_envs=n_envs,
            update_epochs=cfg.ppo.n_epochs,
            num_minibatches=cfg.ppo.get("num_minibatches", 4),
            gamma=cfg.ppo.gamma,
            gae_lambda=cfg.ppo.gae_lambda,
            clip_coef=cfg.ppo.clip_range,
            ent_coef=cfg.ppo.ent_coef,
            vf_coef=cfg.ppo.get("vf_coef", 0.5),
            max_grad_norm=cfg.ppo.get("max_grad_norm", 0.5),
            target_kl=cfg.ppo.get("target_kl", 0.2),
            total_timesteps=cfg.ppo.total_timesteps,
            learning_rate=cfg.ppo.learning_rate,
            anneal_lr=cfg.ppo.get("anneal_lr", True),
            clip_vloss=cfg.ppo.get("clip_vloss", True),
            norm_adv=cfg.ppo.get("norm_adv", True),
            use_popart=use_popart,
            weight_value_loss=cfg.ppo.get("weight_value_loss", False),
            log_advantage_correlations=cfg.ppo.get("log_advantage_correlations", False),
            curiosity_weight=reward_weights_cfg["curiosity"],
            popart_beta=cfg.reward.get("normalizer_beta", 0.9999),
            popart_warmup=cfg.reward.get("normalizer_warmup", 50),
            mixed_precision=cfg.model.get("mixed_precision", False),
            device=cfg.ppo.device,
            save_dir=model_save_path,
            eval_freq=cfg.callbacks.eval.eval_freq,
            n_eval_episodes=cfg.callbacks.eval.n_eval_episodes,
            early_stop_patience=cfg.training.get("early_stop_patience", 0),
            checkpoint_freq=cfg.callbacks.checkpoint.save_freq,
            checkpoint_max_to_keep=cfg.callbacks.checkpoint.get("max_to_keep", 10),
            log_freq=cfg.get("log_freq", 10),
            episode_table_path=cfg.paths.episode_table,
            eval_episode_table_path=cfg.paths.eval_episode_table,
            force_restart=cfg.training.get("force_restart", False),
            rnd_net=RND_net,
            rnd_optimizer=rnd_optimizer,
            profile_timing=cfg.get("profile_timing", False),
            profile_cuda_sync=cfg.get("profile_cuda_sync", True),
            finetune_checkpoint_path=cfg.finetune.get("checkpoint_path", None),
            finetune_reset_optimizer=cfg.finetune.get("reset_optimizer", True),
            finetune_reset_popart=cfg.finetune.get("reset_popart", True),
            preference_target_weights=rw,
            preference_transition_steps=int(cfg.finetune.get("preference_transition_steps", 0)),
        )
    finally:
        _close_envs()


if __name__ == "__main__":
    main()
