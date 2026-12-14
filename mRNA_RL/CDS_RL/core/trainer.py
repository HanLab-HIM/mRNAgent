"""
trainer_fast.py
==============
run_training — main PPO training loop (fast variant).

This is a verbatim copy of ``trainer.py``'s training/eval logic, with two
changes only:

  1. ``_make_env`` builds ``MRNADesignEnvFast`` (env_fast.py) instead of
     ``MRNADesignEnv``.  The append-only CDS-string tracking avoids the
     O(T) per-step token→string rebuild that dominates long-protein episodes.
  2. Default import is ``policy_fast.LMActorMultiHeadPolicyFast``, but the
     functions accept any agent that exposes the same
     get_action_and_value / evaluate_actions / get_value / value_heads /
     reward_weights / device / k API (the original policy also satisfies it).

No original trainer.py file is modified.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.optim as optim
import wandb

from mRNA_RL.CDS_RL.core.buffer import RolloutBuffer
from mRNA_RL.CDS_RL.core.checkpoint import CheckpointManager
from mRNA_RL.CDS_RL.core.logger import EpisodeTableLogger
from mRNA_RL.CDS_RL.core.popart import PopArtMultiHead
from mRNA_RL.CDS_RL.core.policy import LMActorMultiHeadPolicyFast as LMActorMultiHeadPolicy
from mRNA_RL.CDS_RL.core.ppo import extract_curiosity, extract_reward_vector, ppo_update


def _episode_wandb_metrics(info: dict, split: str, env_id: int) -> Dict[str, float]:
    """Return scalar episode-end metrics mirroring the clean episode CSV.

    The clean CSV stores one row only when a full episode finishes.  These
    fields intentionally use the same semantics: endpoint sequence quality plus
    episode-level extrinsic/RND/component sums.  Sequence and structure strings
    are not logged to wandb history to keep online logging lightweight.
    """

    ep = info.get("episode", {})
    prefix = f"episode/{split}"
    return {
        f"{prefix}/completed": 1.0,
        f"{prefix}/env_id": float(env_id),
        f"{prefix}/episode_length": float(ep.get("l", 0) or 0),
        f"{prefix}/cai": float(info.get("cai", 0.0) or 0.0),
        f"{prefix}/mfe": float(info.get("mfe", 0.0) or 0.0),
        f"{prefix}/naturalness": float(info.get("nature_score", 0.0) or 0.0),
        f"{prefix}/reward_extrinsic": float(info.get("episode_reward_extrinsic", 0.0) or 0.0),
        f"{prefix}/reward_rnd": float(info.get("episode_reward_rnd", 0.0) or 0.0),
        f"{prefix}/raw_cai_sum": float(info.get("episode_raw_cai_sum", 0.0) or 0.0),
        f"{prefix}/raw_mfe_sum": float(info.get("episode_raw_mfe_sum", 0.0) or 0.0),
        f"{prefix}/raw_naturalness_sum": float(info.get("episode_raw_naturalness_sum", 0.0) or 0.0),
    }


def run_training(
    agent: LMActorMultiHeadPolicy,
    envs,
    eval_envs,
    reward_keys: List[str],
    n_steps: int,
    n_envs: int,
    update_epochs: int,
    num_minibatches: int,
    gamma: float,
    gae_lambda: float,
    clip_coef: float,
    ent_coef: float,
    vf_coef: float,
    max_grad_norm: float,
    target_kl: Optional[float],
    total_timesteps: int,
    learning_rate: float,
    anneal_lr: bool = True,
    clip_vloss: bool = True,
    norm_adv: bool = True,
    use_popart: bool = True,
    weight_value_loss: bool = False,
    log_advantage_correlations: bool = False,
    curiosity_weight: float = 0.0,
    popart_beta: float = 0.9999,
    popart_warmup: int = 50,
    mixed_precision: bool = False,
    device: str = "cuda",
    save_dir: str = "./checkpoints",
    eval_freq: int = 100,
    n_eval_episodes: int = 8,
    checkpoint_freq: int = 200,
    checkpoint_max_to_keep: int = 10,
    log_freq: int = 10,
    early_stop_patience: int = 0,
    start_step: int = 0,
    episode_table_path: str = "./train_ep_table.csv",
    eval_episode_table_path: str = "./eval_ep_table.csv",
    force_restart: bool = False,
    rnd_net=None,
    rnd_optimizer=None,
    profile_timing: bool = False,
    profile_cuda_sync: bool = True,
    finetune_checkpoint_path: Optional[str] = None,
    finetune_reset_optimizer: bool = True,
    finetune_reset_popart: bool = True,
    preference_target_weights: Optional[torch.Tensor] = None,
    preference_transition_steps: int = 0,
) -> None:
    k = len(reward_keys)
    device_t = torch.device(device)
    obs_dim = envs.observation_space.shape[0]
    batch_size = n_steps * n_envs
    minibatch_size = batch_size // num_minibatches
    n_iterations = total_timesteps // batch_size

    _model_dtype = next(agent.parameters()).dtype
    _use_scaler = mixed_precision and (_model_dtype in (torch.float16, torch.float32))
    scaler: Optional[torch.amp.GradScaler] = (
        torch.amp.GradScaler("cuda") if _use_scaler else None
    )
    if mixed_precision:
        _amp_label = str(_model_dtype).replace("torch.", "") if _model_dtype != torch.float32 else "bfloat16"
        print(f"[Memory] Mixed precision ENABLED (autocast dtype={_amp_label}"
              + (", GradScaler=ON" if scaler else "") + ")")

    popart = PopArtMultiHead(
        value_heads=agent.value_heads,
        reward_keys=reward_keys,
        beta=popart_beta,
        warmup=popart_warmup,
    )

    trainable_params = [p for p in agent.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters found for fast PPO training.")
    optimizer = optim.Adam(trainable_params, lr=learning_rate, eps=1e-5)
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in agent.parameters())
    print(f"[FastTrain] optimizer params: trainable={n_trainable:,} / total={n_total:,}")

    ckpt_mgr = CheckpointManager(save_dir, max_to_keep=checkpoint_max_to_keep)
    preference_start_weights: Optional[torch.Tensor] = None
    if finetune_checkpoint_path:
        ckpt = torch.load(finetune_checkpoint_path, map_location=device_t, weights_only=False)
        agent.load_state_dict(ckpt["agent"])
        source_step = int(ckpt.get("step", 0))
        preference_start_weights = agent.reward_weights.detach().float().clone()

        if not finetune_reset_optimizer and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
        if not finetune_reset_popart and "popart" in ckpt:
            popart.load_state_dict(ckpt["popart"])
        if rnd_net is not None and "rnd" in ckpt:
            rnd_net.load_state_dict(ckpt["rnd"])
        if rnd_optimizer is not None and not finetune_reset_optimizer and "rnd_optimizer" in ckpt:
            rnd_optimizer.load_state_dict(ckpt["rnd_optimizer"])

        global_step = 0
        print(
            f"[FastFinetune] Loaded {finetune_checkpoint_path} from source step {source_step}; "
            "fine-tune step counter reset to 0"
        )
        print(
            f"[FastFinetune] source weights={preference_start_weights.tolist()} "
            f"reset_optimizer={finetune_reset_optimizer} reset_popart={finetune_reset_popart}"
        )
    elif force_restart:
        global_step = start_step
        print("[Checkpoint] force_restart=True — starting from scratch (step=0).")
    elif start_step != 0:
        global_step = start_step
    else:
        global_step = ckpt_mgr.load_latest(
            agent, optimizer, popart,
            rnd_net=rnd_net, rnd_optimizer=rnd_optimizer,
        )

    last_log_step  = global_step
    last_eval_step = global_step
    last_ckpt_step = global_step

    buffer = RolloutBuffer(n_steps, n_envs, obs_dim, k, device_t)
    fresh_logs = force_restart or bool(finetune_checkpoint_path)
    ep_logger = EpisodeTableLogger(episode_table_path, append=not fresh_logs)
    eval_ep_logger = EpisodeTableLogger(eval_episode_table_path, append=not fresh_logs)

    next_obs_np = envs.reset()
    next_obs  = torch.tensor(next_obs_np, device=device_t, dtype=torch.int64)
    next_done = torch.zeros(n_envs, device=device_t, dtype=torch.bool)

    avg_extrinsic_returns: deque = deque(maxlen=20)
    avg_rnd_returns: deque = deque(maxlen=20)
    avg_train_cai: deque = deque(maxlen=20)
    avg_train_mfe: deque = deque(maxlen=20)
    avg_train_naturalness: deque = deque(maxlen=20)
    start_iter = global_step // batch_size
    start_time = time.time()

    best_eval_return = -float("inf")
    best_eval_step = global_step
    pending_episode_advantages = [[] for _ in range(n_envs)] if log_advantage_correlations else None

    def _profile_sync() -> None:
        if profile_timing and profile_cuda_sync and torch.cuda.is_available() and device_t.type == "cuda":
            torch.cuda.synchronize()

    target_weights: Optional[torch.Tensor] = None
    if preference_target_weights is not None:
        target_weights = preference_target_weights.detach().float().to(device_t)
        target_weights = target_weights / target_weights.sum()
        if preference_start_weights is None:
            preference_start_weights = agent.reward_weights.detach().float().clone()
        preference_start_weights = preference_start_weights.to(device_t)
        preference_start_weights = preference_start_weights / preference_start_weights.sum()
        print(
            f"[Preference] transition_steps={preference_transition_steps} "
            f"start={preference_start_weights.tolist()} target={target_weights.tolist()}"
        )

    for iteration in range(start_iter + 1, n_iterations + 1):
        if target_weights is not None and preference_start_weights is not None:
            if preference_transition_steps <= 0:
                preference_progress = 1.0
            else:
                preference_progress = min(1.0, global_step / preference_transition_steps)
            current_weights = (
                preference_start_weights * (1.0 - preference_progress)
                + target_weights * preference_progress
            )
            agent.reward_weights.copy_(current_weights)

        profile = {
            "rollout": 0.0,
            "policy": 0.0,
            "env_step": 0.0,
            "reward_extract": 0.0,
            "reward_total": 0.0,
            "reward_naturalness": 0.0,
            "reward_mfe": 0.0,
            "reward_cai": 0.0,
            "reward_rnd": 0.0,
            "gae": 0.0,
            "popart": 0.0,
            "update": 0.0,
        }
        if anneal_lr:
            frac = 1.0 - (iteration - 1.0) / n_iterations
            for pg in optimizer.param_groups:
                pg["lr"] = frac * learning_rate

        # ── Rollout ────────────────────────────────────────────────────────
        agent.eval()
        _profile_sync()
        rollout_t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_steps):
                curr_obs = next_obs

                _profile_sync()
                t0 = time.perf_counter()
                actions, logprobs, _, values = agent.get_action_and_value(curr_obs)
                _profile_sync()
                profile["policy"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                next_obs_np, _, next_done_np, infos = envs.step(actions.cpu().numpy())
                next_obs  = torch.tensor(next_obs_np, device=device_t, dtype=torch.int64)
                next_done = torch.tensor(next_done_np, device=device_t, dtype=torch.bool)
                profile["env_step"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                reward_vec  = extract_reward_vector(infos, reward_keys, device_t)
                curiosity_t = extract_curiosity(infos, device_t)
                profile["reward_extract"] += time.perf_counter() - t0
                if profile_timing:
                    for info in infos:
                        profile["reward_total"] += float(info.get("time_reward_total", 0.0))
                        profile["reward_naturalness"] += float(info.get("time_reward_naturalness", 0.0))
                        profile["reward_mfe"] += float(info.get("time_reward_mfe", 0.0))
                        profile["reward_cai"] += float(info.get("time_reward_cai", 0.0))
                        profile["reward_rnd"] += float(info.get("time_reward_rnd", 0.0))

                buffer.add(
                    obs=curr_obs, actions=actions, logprobs=logprobs,
                    values=values, rewards=reward_vec,
                    curiosity=curiosity_t, dones=next_done,
                )
                ep_logger.log_step(infos, global_step)
                for env_id, info in enumerate(infos):
                    if "episode" in info:
                        avg_extrinsic_returns.append(info.get("episode_reward_extrinsic", 0.0))
                        avg_rnd_returns.append(info.get("episode_reward_rnd", 0.0))
                        avg_train_cai.append(info.get("cai", 0.0) or 0.0)
                        avg_train_mfe.append(info.get("mfe", 0.0) or 0.0)
                        avg_train_naturalness.append(info.get("nature_score", 0.0) or 0.0)
                        wandb.log(
                            _episode_wandb_metrics(info, split="train", env_id=env_id),
                            step=global_step,
                        )
        _profile_sync()
        profile["rollout"] = time.perf_counter() - rollout_t0

        global_step += batch_size

        # ── GAE ────────────────────────────────────────────────────────────
        _profile_sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            buffer.compute_gae(next_obs, next_done, agent.get_value, gamma, gae_lambda)
        _profile_sync()
        profile["gae"] = time.perf_counter() - t0

        # ── PopArt ART + POP ───────────────────────────────────────────────
        t0 = time.perf_counter()
        flat = buffer.flatten()
        episode_corrs = []
        if log_advantage_correlations and pending_episode_advantages is not None:
            advantage_array = buffer.advantages.detach().float().cpu().numpy()
            done_array = buffer.dones.detach().cpu().numpy()
            for step_idx in range(advantage_array.shape[0]):
                for env_idx in range(n_envs):
                    pending_episode_advantages[env_idx].append(advantage_array[step_idx, env_idx, :])
                    if done_array[step_idx, env_idx]:
                        segment = np.stack(pending_episode_advantages[env_idx])
                        if segment.shape[0] > 1 and np.all(np.std(segment, axis=0) > 1e-8):
                            episode_corrs.append(np.corrcoef(segment, rowvar=False))
                        pending_episode_advantages[env_idx].clear()
        if use_popart:
            popart.compute_art(flat["returns"])
            popart.apply_pop_and_commit()
        profile["popart"] = time.perf_counter() - t0

        # ── PPO update ─────────────────────────────────────────────────────
        agent.train()
        update_metrics: List[Dict[str, float]] = []
        early_stop = False

        _profile_sync()
        update_t0 = time.perf_counter()
        for _ in range(update_epochs):
            if early_stop:
                break
            perm = torch.randperm(batch_size, device=device_t)
            for start in range(0, batch_size, minibatch_size):
                idx = perm[start : start + minibatch_size]
                mb = {k_: v[idx] for k_, v in flat.items()}
                metrics = ppo_update(
                    agent=agent, popart=popart, optimizer=optimizer,
                    flat=mb, clip_coef=clip_coef, ent_coef=ent_coef,
                    vf_coef=vf_coef, max_grad_norm=max_grad_norm,
                    curiosity_weight=curiosity_weight, clip_vloss=clip_vloss,
                    norm_adv=norm_adv, use_popart=use_popart,
                    weight_value_loss=weight_value_loss,
                    mixed_precision=mixed_precision, scaler=scaler,
                )
                update_metrics.append(metrics)
                if target_kl is not None and metrics["approx_kl"] > target_kl:
                    early_stop = True
                    break
        _profile_sync()
        profile["update"] = time.perf_counter() - update_t0

        # ── Logging ────────────────────────────────────────────────────────
        if global_step - last_log_step >= log_freq:
            elapsed = time.time() - start_time
            speed = global_step / (elapsed + 1e-8)
            avg_m = {key: float(np.mean([m[key] for m in update_metrics])) for key in update_metrics[0]}
            r_mean = flat["rewards"].mean().item()
            r_max  = flat["rewards"].max().item()
            avg_ext_ret = float(np.mean(list(avg_extrinsic_returns))) if avg_extrinsic_returns else 0.0
            avg_rnd_ret = float(np.mean(list(avg_rnd_returns))) if avg_rnd_returns else 0.0

            logs: Dict[str, float] = {
                "charts/global_step": global_step,
                "charts/sps": speed,
                "charts/lr": optimizer.param_groups[0]["lr"],
                "reward_extrinsic/train_episode_reward": avg_ext_ret,
                "reward_extrinsic/train_episode_reward_best20": max(avg_extrinsic_returns) if avg_extrinsic_returns else 0.0,
                "exploration_debug/train_rnd_episode_reward": avg_rnd_ret,
                "quality/train_cai": float(np.mean(list(avg_train_cai))) if avg_train_cai else 0.0,
                "quality/train_mfe": float(np.mean(list(avg_train_mfe))) if avg_train_mfe else 0.0,
                "quality/train_naturalness": float(np.mean(list(avg_train_naturalness))) if avg_train_naturalness else 0.0,
                "ppo_health/policy_loss": avg_m["pg_loss"],
                "ppo_health/value_loss": avg_m["v_loss"],
                "ppo_health/entropy": avg_m["entropy_loss"],
                "ppo_health/approx_kl": avg_m["approx_kl"],
                "ppo_health/clipfrac": avg_m["clipfrac"],
                "ppo_health/grad_norm": avg_m["grad_norm"],
            }
            for i, key in enumerate(reward_keys):
                logs[f"preference/{key}_weight"] = agent.reward_weights[i].item()
            if episode_corrs:
                mean_corr = np.nanmean(np.stack(episode_corrs), axis=0)
                for i in range(k):
                    for j in range(i + 1, k):
                        logs[f"advantage_correlation/{reward_keys[i]}__{reward_keys[j]}"] = float(mean_corr[i, j])
                logs["advantage_correlation/episode_count"] = len(episode_corrs)
                pairs = ", ".join(
                    f"{reward_keys[i]}__{reward_keys[j]}={mean_corr[i, j]:.6f}"
                    for i in range(k) for j in range(i + 1, k)
                )
                print(f"[AdvCorr] step={global_step} episodes={len(episode_corrs)} {pairs}")
            if use_popart:
                popart_stats = popart.get_stats_dict()
                for key, value in popart_stats.items():
                    logs[f"normalizer_debug/{key}"] = value
            if profile_timing:
                for key, value in profile.items():
                    logs[f"system/time_{key}_s"] = value
                denom = max(profile["rollout"] + profile["gae"] + profile["update"], 1e-12)
                logs["system/time_policy_frac"] = profile["policy"] / denom
                logs["system/time_env_step_frac"] = profile["env_step"] / denom
                logs["system/time_update_frac"] = profile["update"] / denom

            wandb.log(logs, step=global_step)
            if profile_timing:
                print(
                    "[Timing] "
                    f"rollout={profile['rollout']:.3f}s "
                    f"policy={profile['policy']:.3f}s "
                    f"env={profile['env_step']:.3f}s "
                    f"reward_extract={profile['reward_extract']:.4f}s "
                    f"reward_nat={profile['reward_naturalness']:.4f}s "
                    f"reward_mfe={profile['reward_mfe']:.4f}s "
                    f"reward_cai={profile['reward_cai']:.4f}s "
                    f"reward_rnd={profile['reward_rnd']:.4f}s "
                    f"gae={profile['gae']:.3f}s "
                    f"update={profile['update']:.3f}s"
                )
            print(
                f"[{iteration:5d}/{n_iterations}] step={global_step:8d} | "
                f"sps={speed:5.0f} | ext_ret={avg_ext_ret:6.2f} | "
                f"r={r_mean:5.3f} | kl={avg_m['approx_kl']:.4f} | "
                f"v_loss={avg_m['v_loss']:.4f} | pg_loss={avg_m['pg_loss']:.4f} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e} | "
                f"weights={[round(float(x), 4) for x in agent.reward_weights]}"
            )
            last_log_step = global_step

        # ── Eval ───────────────────────────────────────────────────────────
        if global_step - last_eval_step >= eval_freq:
            eval_metrics = _evaluate(agent, eval_envs, n_eval_episodes, reward_keys, device_t, eval_ep_logger, global_step)
            wandb.log(eval_metrics, step=global_step)
            last_eval_step = global_step

            if early_stop_patience > 0:
                curr_eval_return = eval_metrics["reward_extrinsic/eval_episode_reward"]
                if curr_eval_return > best_eval_return:
                    best_eval_return = curr_eval_return
                    best_eval_step = global_step
                steps_without_improvement = global_step - best_eval_step
                wandb.log({"early_stop/steps_without_improvement": steps_without_improvement}, step=global_step)
                if steps_without_improvement >= early_stop_patience:
                    print(f"[EarlyStop] No improvement for {steps_without_improvement} steps (patience={early_stop_patience}). Stopping training.")
                    print(f"[EarlyStop] Best eval return: {best_eval_return:.4f} at step {best_eval_step}")
                    break

        # ── Checkpoint ─────────────────────────────────────────────────────
        if global_step - last_ckpt_step >= checkpoint_freq:
            path = ckpt_mgr.save(agent, optimizer, popart, global_step,
                                 rnd_net=rnd_net, rnd_optimizer=rnd_optimizer)
            print(f"[Checkpoint] Saved → {path}")
            last_ckpt_step = global_step

    if global_step != last_ckpt_step:
        path = ckpt_mgr.save(agent, optimizer, popart, global_step,
                             rnd_net=rnd_net, rnd_optimizer=rnd_optimizer)
        print(f"[Checkpoint] Final save → {path}")

    ep_logger.flush()
    eval_ep_logger.flush()
    envs.close()
    eval_envs.close()


def _evaluate(
    policy: LMActorMultiHeadPolicy,
    eval_envs,
    n_episodes: int,
    reward_keys: List[str],
    device: torch.device,
    ep_logger: Optional[EpisodeTableLogger] = None,
    global_step: int = 0,
) -> Dict[str, float]:
    policy.eval()
    all_extrinsic_returns: List[float] = []
    all_rnd_returns: List[float] = []
    all_lengths: List[int] = []
    all_cai: List[float] = []
    all_mfe: List[float] = []
    all_naturalness: List[float] = []

    n_envs = eval_envs.num_envs
    episodes_done = 0

    obs_np = eval_envs.reset()
    obs = torch.as_tensor(obs_np, device=device, dtype=torch.int64)

    while episodes_done < n_episodes:
        with torch.no_grad():
            actions, _, _, _ = policy.get_action_and_value(obs)
        obs_np, rewards_np, done_np, infos = eval_envs.step(actions.cpu().numpy())
        obs = torch.as_tensor(obs_np, device=device, dtype=torch.int64)

        if ep_logger is not None:
            ep_logger.log_step(infos, global_step)

        for i, (done, info) in enumerate(zip(done_np, infos)):
            if not done:
                continue
            ep = info.get("episode", {})
            all_extrinsic_returns.append(float(info.get("episode_reward_extrinsic", 0.0)))
            all_rnd_returns.append(float(info.get("episode_reward_rnd", 0.0)))
            all_lengths.append(int(ep.get("l", 0)))
            all_cai.append(float(info.get("cai", 0.0) or 0.0))
            all_mfe.append(float(info.get("mfe", 0.0) or 0.0))
            all_naturalness.append(float(info.get("nature_score", 0.0) or 0.0))
            wandb.log(
                _episode_wandb_metrics(info, split="eval", env_id=i),
                step=global_step,
            )
            episodes_done += 1
            if episodes_done >= n_episodes:
                break

    return {
        "reward_extrinsic/eval_episode_reward": float(np.mean(all_extrinsic_returns)),
        "exploration_debug/eval_rnd_episode_reward": float(np.mean(all_rnd_returns)),
        "quality/eval_cai": float(np.mean(all_cai)),
        "quality/eval_mfe": float(np.mean(all_mfe)),
        "quality/eval_naturalness": float(np.mean(all_naturalness)),
        "quality/eval_episode_length": float(np.mean(all_lengths)),
    }


def _make_env(
    tokenizer,
    protein,
    prompt,
    max_len,
    reward_pipeline,
    seed,
    reward_keys: Optional[List[str]] = None,
    reward_weights: Optional[Dict[str, float]] = None,
    curiosity_weight: float = 0.0,
):
    """Zero-arg callable compatible with SubprocVecEnv.

    Builds MRNADesignEnvFast (append-only CDS string) instead of MRNADesignEnv.
    """
    from mRNA_RL.CDS_RL.core.env import MRNADesignEnvFast
    from gymnasium import Wrapper

    component_keys = list(reward_keys or ["naturalness", "cai", "mfe"])
    component_weights = {key: float((reward_weights or {}).get(key, 1.0)) for key in component_keys}
    rnd_weight = float(curiosity_weight)

    class EpisodeReturnTracker(Wrapper):
        def reset(self, **kwargs):
            self._ep_return = 0.0
            self._ep_length = 0
            self._raw_sums = {key: 0.0 for key in component_keys}
            self._raw_curiosity_sum = 0.0
            return super().reset(**kwargs)

        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            self._ep_return += float(reward)
            self._ep_length += 1
            for key in component_keys:
                self._raw_sums[key] += float(info.get(f"raw_{key}", 0.0))
            self._raw_curiosity_sum += float(info.get("raw_curiosity", 0.0))
            if terminated or truncated:
                extrinsic_reward = sum(
                    component_weights[key] * self._raw_sums.get(key, 0.0)
                    for key in component_keys
                )
                rnd_reward = rnd_weight * self._raw_curiosity_sum
                info["episode"] = {
                    "r": self._ep_return,
                    "l": self._ep_length,
                }
                info["episode_reward_extrinsic"] = extrinsic_reward
                info["episode_reward_rnd"] = rnd_reward
                info["episode_raw_cai_sum"] = self._raw_sums.get("cai", 0.0)
                info["episode_raw_mfe_sum"] = self._raw_sums.get("mfe", 0.0)
                info["episode_raw_naturalness_sum"] = self._raw_sums.get("naturalness", 0.0)
            return obs, reward, terminated, truncated, info

    def _init():
        env = MRNADesignEnvFast(
            tokenizer=tokenizer,
            protein=protein,
            prompt=prompt,
            max_len=max_len,
            reward_pipeline=reward_pipeline,
        )
        env = EpisodeReturnTracker(env)
        if seed is not None:
            env.reset(seed=seed)
        return env

    return _init
