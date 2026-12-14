"""
mRNA RL Pipeline Runner
=======================
Orchestrates the full mRNA design pipeline in sequence:

  Stage 1 — CDS RL    : codon-optimisation via MultiHead PPO
                        script: CDS_RL/scripts/mRNA_CDS_RL_MultiHead_fast.py
  Stage 2 — CDS Gen   : generate CDS sequences + build UTR prompt JSONL
                        script: CDS_RL/scripts/cds_gen.py
  Stage 3 — UTR PPO   : 5'/3'-UTR design via TRL PPO
                        script: UTR_RL/UTR_PPO/mRNA_utr_ppo_trl.py
  Stage 4 — UTR Gen   : sample from trained UTR policy + score
                        script: UTR_RL/UTR_PPO/mRNA_utr_gen.py

Usage
-----
  # Full pipeline (all 4 stages)
  python run_pipeline.py

  # Smoke-test: run all enabled stages at minimal scale (~2 min total)
  python run_pipeline.py pipeline.smoke_test=true

  # Skip a stage
  python run_pipeline.py pipeline.stages.cds_rl=false

  # Override a shared param (propagates to all stages automatically)
  python run_pipeline.py shared.protein_sequence="MASK..."
  python run_pipeline.py shared.lm_ckpt=/new/ckpt/path

  # Override a stage-specific param
  python run_pipeline.py cds_rl.ppo.total_timesteps=200000
  python run_pipeline.py utr_ppo.ppo.total_episodes=5000

  # Run only stage 3 with an existing prompt JSONL
  python run_pipeline.py \\
      pipeline.stages.cds_rl=false \\
      pipeline.stages.cds_gen=false \\
      utr_ppo.dataset.train_path=/path/to/utr_prompts.jsonl

Notes
-----
- Each stage is launched as a subprocess so its Hydra working directory,
  logging, and GPU memory lifecycle are fully isolated.
- Stage 1 auto-wires its latest checkpoint → cds_gen.model.rl_checkpoint_path
  when both stages are enabled.
- Stage 2 auto-wires cds_gen.paths.utr_prompt_jsonl → utr_ppo.dataset.train_path
  (and → utr_gen.dataset.prompt_path) when the preceding stage also runs.
- Stage 3 auto-wires utr_ppo.ppo.output_dir → utr_gen.model.model_path.
- smoke_test=true reduces timesteps/episodes/generate counts to the absolute
  minimum so the full pipeline can be verified in minutes.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
PIPELINE_DIR = Path(__file__).parent.resolve()
CDS_RL_DIR   = PIPELINE_DIR / "CDS_RL"
UTR_PPO_DIR  = PIPELINE_DIR / "UTR_RL" / "UTR_PPO"

# ---------------------------------------------------------------------------
# Smoke-test overrides (minimal values for a quick end-to-end check)
# ---------------------------------------------------------------------------
_SMOKE_CDS_RL = {
    "ppo.total_timesteps": 200,
    "ppo.n_steps": 10,
    "env.train_n_envs": 1,
    "env.eval_n_envs": 1,
    "callbacks.checkpoint.save_freq": 100,
    "callbacks.eval.eval_freq": 100,
    "callbacks.eval.n_eval_episodes": 1,
}
_SMOKE_CDS_GEN = {
    "gen.total_generate": 4,
    "gen.batch_size": 2,
}
_SMOKE_UTR_PPO = {
    "ppo.total_episodes": 8,
    "ppo.per_device_train_batch_size": 2,
    "ppo.local_rollout_forward_batch_size": 1,
    "ppo.save_steps": 4,
    "ppo.num_sample_generations": 0,
    "ppo.logging_steps": 1,
    "ppo.warmup_steps": 0,
}
_SMOKE_UTR_GEN = {
    "gen.max_cds": 4,
    "gen.batch_size": 2,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _overrides(d: dict[str, Any]) -> list[str]:
    """Convert {key: value} → ['key=value', ...] Hydra override strings."""
    result = []
    for k, v in d.items():
        if v is None:
            result.append(f"{k}=null")
        elif isinstance(v, bool):
            result.append(f"{k}={'true' if v else 'false'}")
        elif isinstance(v, list):
            result.append(f"{k}=[{','.join(str(x) for x in v)}]")
        else:
            result.append(f"{k}={v}")
    return result


def _run(cmd: list[str], cwd: Path, stage_name: str, fail_fast: bool) -> int:
    """Run *cmd* in *cwd*, stream output, return exit code."""
    import subprocess
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"[Pipeline] Starting : {stage_name}")
    print(f"[Pipeline] CWD      : {cwd}")
    print(f"[Pipeline] CMD      : {' '.join(cmd)}")
    print(f"{sep}\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PIPELINE_DIR.parent) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(cmd, cwd=str(cwd), env=env)
    if result.returncode != 0:
        print(f"\n[Pipeline] FAILED : {stage_name}  (exit {result.returncode})")
        if fail_fast:
            sys.exit(result.returncode)
    else:
        print(f"\n[Pipeline] OK     : {stage_name}")
    return result.returncode


def _find_latest_checkpoint(ckpt_dir: str) -> str | None:
    """Return the most recently modified .pt file under *ckpt_dir*, or None."""
    pattern = os.path.join(ckpt_dir, "**", "*.pt")
    matches = glob.glob(pattern, recursive=True)
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------

def run_cds_rl(cfg: DictConfig, smoke: bool, fail_fast: bool) -> int:
    c = cfg.cds_rl
    params: dict[str, Any] = {
        # Model
        "model.checkpoint_path":          c.model.checkpoint_path,
        "model.freeze_backbone":          c.model.freeze_backbone,
        "model.dtype":                    c.model.dtype,
        "model.mixed_precision":          c.model.mixed_precision,
        "model.gradient_checkpointing":   c.model.gradient_checkpointing,
        # Protein
        "protein.sequence":               c.protein.sequence,
        "protein.species":                c.protein.species,
        # Feature toggles
        "use_rnd":                        c.use_rnd,
        "use_popart":                     c.use_popart,
        "fast_train_profile":             c.fast_train_profile,
        "fast_long_protein_mode":         c.fast_long_protein_mode,
        "fast_long_min_aa":               c.fast_long_min_aa,
        "fast_long_profile":              c.fast_long_profile,
        "fast_long_mfe_interval":         c.fast_long_mfe_interval,
        "fast_long_nat_interval":         c.fast_long_nat_interval,
        "fast_long_mfe_window_nt":        c.fast_long_mfe_window_nt,
        # Environment
        "env.train_n_envs":               c.env.train_n_envs,
        "env.eval_n_envs":                c.env.eval_n_envs,
        # Reward
        "reward.cai_weight":              c.reward.cai_weight,
        "reward.mfe_weight":              c.reward.mfe_weight,
        "reward.naturalness_weight":      c.reward.naturalness_weight,
        "reward.curiosity_weight":        c.reward.curiosity_weight,
        "reward.normalizer_beta":         c.reward.normalizer_beta,
        "reward.normalizer_warmup":       c.reward.normalizer_warmup,
        "reward.min_codons":              c.reward.min_codons,
        "reward.mfe_interval":            c.reward.mfe_interval,
        "reward.nat_interval":            c.reward.nat_interval,
        "reward.mfe_window_nt":           c.reward.mfe_window_nt,
        "reward.mfe_backend":             c.reward.mfe_backend,
        "reward.linearfold_binary":       c.reward.linearfold_binary,
        "reward.linearfold_beam_size":    c.reward.linearfold_beam_size,
        "reward.compile_score_model":     c.reward.compile_score_model,
        # RND
        "rnd.hidden_dim":                 c.rnd.hidden_dim,
        "rnd.lr":                         c.rnd.lr,
        # PPO
        "ppo.learning_rate":              c.ppo.learning_rate,
        "ppo.n_steps":                    c.ppo.n_steps,
        "ppo.n_epochs":                   c.ppo.n_epochs,
        "ppo.gamma":                      c.ppo.gamma,
        "ppo.gae_lambda":                 c.ppo.gae_lambda,
        "ppo.clip_range":                 c.ppo.clip_range,
        "ppo.ent_coef":                   c.ppo.ent_coef,
        "ppo.target_kl":                  c.ppo.target_kl,
        "ppo.total_timesteps":            c.ppo.total_timesteps,
        "ppo.anneal_lr":                  c.ppo.anneal_lr,
        "ppo.device":                     c.ppo.device,
        # Callbacks
        "callbacks.checkpoint.save_freq":   c.callbacks.checkpoint.save_freq,
        "callbacks.checkpoint.max_to_keep": c.callbacks.checkpoint.max_to_keep,
        "callbacks.eval.eval_freq":         c.callbacks.eval.eval_freq,
        "callbacks.eval.n_eval_episodes":   c.callbacks.eval.n_eval_episodes,
        "callbacks.wandb.project":          c.callbacks.wandb.project,
        "callbacks.wandb.run_name":         c.callbacks.wandb.run_name,
        # Paths
        "paths.save_base_dir":            c.paths.save_base_dir,
        "paths.episode_table":            c.paths.episode_table,
        "paths.eval_episode_table":       c.paths.eval_episode_table,
        # Training
        "training.force_restart":         c.training.force_restart,
        "log_freq":                       c.log_freq,
        "seed":                           c.seed,
    }
    if smoke:
        params.update(_SMOKE_CDS_RL)

    cmd = [sys.executable, "scripts/mRNA_CDS_RL_MultiHead_fast.py"] + _overrides(params)
    return _run(cmd, CDS_RL_DIR, "Stage 1 — CDS RL (MultiHead PPO)", fail_fast)


def run_cds_gen(cfg: DictConfig, smoke: bool, fail_fast: bool) -> int:
    c = cfg.cds_gen
    params: dict[str, Any] = {
        "model.checkpoint_path":    c.model.checkpoint_path,
        "model.rl_checkpoint_path": c.model.rl_checkpoint_path,
        "model.device":             c.model.device,
        "model.dtype":              c.model.dtype,
        "protein.sequence":         c.protein.sequence,
        "protein.species":          c.protein.species,
        "gen.total_generate":       c.gen.total_generate,
        "gen.batch_size":           c.gen.batch_size,
        "gen.do_sample":            c.gen.do_sample,
        "gen.temperature":          c.gen.temperature,
        "gen.top_k":                c.gen.top_k,
        "gen.top_p":                c.gen.top_p,
        "paths.output_csv":         c.paths.output_csv,
        "paths.utr_prompt_jsonl":   c.paths.utr_prompt_jsonl,
    }
    if smoke:
        params.update(_SMOKE_CDS_GEN)

    cmd = [sys.executable, "scripts/cds_gen.py"] + _overrides(params)
    return _run(cmd, CDS_RL_DIR, "Stage 2 — CDS Generation", fail_fast)


def run_utr_ppo(cfg: DictConfig, smoke: bool, fail_fast: bool) -> int:
    c = cfg.utr_ppo
    params: dict[str, Any] = {
        "model.model_name_or_path":             c.model.model_name_or_path,
        "model.reward_model_path":              c.model.reward_model_path,
        "dataset.train_path":                   c.dataset.train_path,
        "dataset.test_size":                    c.dataset.test_size,
        "dataset.seed":                         c.dataset.seed,
        "ppo.output_dir":                       c.ppo.output_dir,
        "ppo.total_episodes":                   c.ppo.total_episodes,
        "ppo.per_device_train_batch_size":      c.ppo.per_device_train_batch_size,
        "ppo.gradient_accumulation_steps":      c.ppo.gradient_accumulation_steps,
        "ppo.learning_rate":                    c.ppo.learning_rate,
        "ppo.response_length":                  c.ppo.response_length,
        "ppo.temperature":                      c.ppo.temperature,
        "ppo.kl_coef":                          c.ppo.kl_coef,
        "ppo.kl_estimator":                     c.ppo.kl_estimator,
        "ppo.cliprange":                        c.ppo.cliprange,
        "ppo.cliprange_value":                  c.ppo.cliprange_value,
        "ppo.vf_coef":                          c.ppo.vf_coef,
        "ppo.gamma":                            c.ppo.gamma,
        "ppo.lam":                              c.ppo.lam,
        "ppo.whiten_rewards":                   c.ppo.whiten_rewards,
        "ppo.missing_eos_penalty":              c.ppo.missing_eos_penalty,
        "ppo.num_ppo_epochs":                   c.ppo.num_ppo_epochs,
        "ppo.num_mini_batches":                 c.ppo.num_mini_batches,
        "ppo.local_rollout_forward_batch_size": c.ppo.local_rollout_forward_batch_size,
        "ppo.logging_steps":                    c.ppo.logging_steps,
        "ppo.save_steps":                       c.ppo.save_steps,
        "ppo.num_sample_generations":           c.ppo.num_sample_generations,
        "ppo.report_to":                        list(c.ppo.report_to),
        "ppo.ds3_gather_for_generation":        c.ppo.ds3_gather_for_generation,
        "reward.reward_fn_path":                c.reward.reward_fn_path,
        "utr.utr5_target_length":               c.reward.utr5_target_len,
        "utr.utr3_target_length":               c.reward.utr3_target_len,
    }
    if smoke:
        params.update(_SMOKE_UTR_PPO)

    cmd = [sys.executable, "mRNA_utr_ppo_trl.py"] + _overrides(params)
    return _run(cmd, UTR_PPO_DIR, "Stage 3 — UTR PPO (TRL)", fail_fast)


def run_utr_gen(cfg: DictConfig, smoke: bool, fail_fast: bool) -> int:
    c = cfg.utr_gen
    params: dict[str, Any] = {
        "model.model_path":        c.model.model_path,
        "model.reward_model_path": c.model.reward_model_path,
        "dataset.prompt_path":     c.dataset.prompt_path,
        "gen.max_cds":             c.gen.total_generate,
        "model.base_lm_path":      cfg.shared.lm_ckpt,
        "gen.batch_size":          c.gen.batch_size,
        "gen.max_new_tokens":      c.gen.max_new_tokens,
        "gen.temperature":         c.gen.temperature,
        "gen.top_k":               c.gen.top_k,
        "gen.top_p":               c.gen.top_p,
        "gen.device":              c.gen.device,
        "output.out_path":         c.output.out_path,
    }
    if smoke:
        params.update(_SMOKE_UTR_GEN)

    cmd = [sys.executable, "mRNA_utr_gen.py"] + _overrides(params)
    return _run(cmd, UTR_PPO_DIR, "Stage 4 — UTR Generation / Eval", fail_fast)


# ---------------------------------------------------------------------------
# Hydra entry point
# ---------------------------------------------------------------------------

@hydra.main(config_path="conf", config_name="pipeline", version_base=None)
def main(cfg: DictConfig) -> None:
    if not cfg.project_root:
        cfg.project_root = str(PIPELINE_DIR.parent)
    cfg.project_root = str(Path(cfg.project_root).expanduser().resolve())
    os.environ["MRNA_RLGEN_ROOT"] = cfg.project_root
    print(OmegaConf.to_yaml(cfg))

    # Ensure all output directories exist before any stage runs
    dirs = [
        cfg.cds_rl.paths.save_base_dir,
        Path(cfg.cds_rl.paths.episode_table).parent,
        Path(cfg.cds_gen.paths.output_csv).parent,
        Path(cfg.cds_gen.paths.utr_prompt_jsonl).parent,
        cfg.utr_ppo.ppo.output_dir,
        Path(cfg.utr_gen.output.out_path).parent,
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)

    stages    = cfg.pipeline.stages
    fail_fast = cfg.pipeline.fail_fast
    smoke     = cfg.pipeline.smoke_test

    if smoke:
        print("\n[Pipeline] *** SMOKE-TEST MODE: using minimal scale params ***\n")

    # ── Stage 1: CDS RL ──────────────────────────────────────────────────────
    return_codes = []
    if stages.cds_rl:
        return_codes.append(run_cds_rl(cfg, smoke, fail_fast))
    else:
        print("[Pipeline] Skipping Stage 1: CDS RL")

    # ── Stage 2: CDS Generation ───────────────────────────────────────────────
    if stages.cds_gen:
        # Auto-wire: find the latest MultiHead .pt checkpoint from Stage 1
        if stages.cds_rl:
            ckpt_dir = os.path.join(
                cfg.cds_rl.paths.save_base_dir, "model_checkpoints_multihead"
            )
            latest_ckpt = _find_latest_checkpoint(ckpt_dir)
            if latest_ckpt:
                print(f"[Pipeline] Auto-wiring CDS RL checkpoint → cds_gen.model.rl_checkpoint_path: {latest_ckpt}")
                OmegaConf.update(cfg, "cds_gen.model.rl_checkpoint_path", latest_ckpt)
            else:
                raise FileNotFoundError(f"No CDS checkpoint produced in {ckpt_dir}")

        return_codes.append(run_cds_gen(cfg, smoke, fail_fast))

        # Auto-wire: propagate the generated JSONL path to downstream stages
        generated_jsonl = str(cfg.cds_gen.paths.utr_prompt_jsonl)
        if stages.utr_ppo and str(cfg.utr_ppo.dataset.train_path) != generated_jsonl:
            print(f"[Pipeline] Auto-wiring UTR prompt → utr_ppo.dataset.train_path: {generated_jsonl}")
            OmegaConf.update(cfg, "utr_ppo.dataset.train_path", generated_jsonl)
        if stages.utr_gen and str(cfg.utr_gen.dataset.prompt_path) != generated_jsonl:
            print(f"[Pipeline] Auto-wiring UTR prompt → utr_gen.dataset.prompt_path: {generated_jsonl}")
            OmegaConf.update(cfg, "utr_gen.dataset.prompt_path", generated_jsonl)
    else:
        print("[Pipeline] Skipping Stage 2: CDS Generation")

    # ── Stage 3: UTR PPO ──────────────────────────────────────────────────────
    if stages.utr_ppo:
        return_codes.append(run_utr_ppo(cfg, smoke, fail_fast))

        # Auto-wire: stage 4 loads from stage 3 output dir
        if stages.utr_gen:
            utr_ckpt = str(cfg.utr_ppo.ppo.output_dir)
            print(f"[Pipeline] Auto-wiring UTR model → utr_gen.model.model_path: {utr_ckpt}")
            OmegaConf.update(cfg, "utr_gen.model.model_path", utr_ckpt)
    else:
        print("[Pipeline] Skipping Stage 3: UTR PPO")

    # ── Stage 4: UTR Generation / Eval ────────────────────────────────────────
    if stages.utr_gen:
        return_codes.append(run_utr_gen(cfg, smoke, fail_fast))
    else:
        print("[Pipeline] Skipping Stage 4: UTR Generation")

    if any(return_codes):
        raise SystemExit(1)
    print("\n[Pipeline] All requested stages finished.")


if __name__ == "__main__":
    main()
