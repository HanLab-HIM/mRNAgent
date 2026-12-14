"""
mRNA_UTR_PPO_TRL.py
====================
TRL PPO training entry point for mRNA UTR design (5' and 3' UTR).

Reward design  → utr_reward_fn.py   (check_extend_pair_valid, extend_pair_penalty)
Hydra config   → conf/config.yaml

Usage:
  python mRNA_UTR_PPO_TRL.py
  python mRNA_UTR_PPO_TRL.py ppo.learning_rate=1e-5
  python mRNA_UTR_PPO_TRL.py reward.reward_fn_path=/path/to/custom_reward.py
"""
from __future__ import annotations

import gc
import math
import os
import shutil
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator
from accelerate.utils import broadcast, gather_object
from datasets import Dataset, load_dataset
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from transformers import (
    GenerationConfig,
    PreTrainedTokenizerFast,
    TrainerCallback,
)
from transformers.utils import is_rich_available

from trl import get_peft_config
from trl.experimental.ppo.ppo_trainer import (
    INVALID_LOGPROB,
    PPOConfig,
    PPOTrainer,
    masked_mean,
    masked_whiten,
)
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.utils import (
    empty_cache,
    first_true_indices,
    forward,
    get_reward,
    log_table_to_comet_experiment,
    print_rich_table,
    selective_log_softmax,
    truncate_response,
)

# ---------------------------------------------------------------------------
# Project path setup
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("HF_HOME", "/root/autodl-tmp/huggingface_cache/")
os.environ.setdefault("WANDB_INIT_TIMEOUT", "120")

from utils.utils import remove_prefix_cds, remove_prefix_utr  # type: ignore[import]
from utr_reward_fn import check_extend_pair_valid, load_reward_fn
from utr_constraints import (
    TASK_3PRIME, TASK_5PRIME, TASK_TO_ID, BalancedTaskBatchSampler,
    apply_utr_action_mask, task_aware_batch_generation, utr_token_ids,
)


# ---------------------------------------------------------------------------
# Custom PPO Trainer
# ---------------------------------------------------------------------------

class Custom_PPO_Trainer(PPOTrainer):

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)

    def train(self):
        args = self.args
        accelerator = self.accelerator
        optimizer = self.optimizer
        model = self.model
        ref_policy = self.ref_model
        reward_model = self.reward_model
        processing_class = self.processing_class
        dataloader = self.dataloader
        device = accelerator.device

        def repeat_generator():
            while True:
                yield from dataloader

        iter_dataloader = iter(repeat_generator())
        generation_config = GenerationConfig(
            max_new_tokens=args.response_length,
            temperature=(args.temperature + 1e-7),
            top_k=0.0,
            top_p=1.0,
            do_sample=True,
            pad_token_id=processing_class.pad_token_id,
            eos_token_id=processing_class.eos_token_id,
        )
        token_ids = self._utr_token_ids
        length_bounds = self._utr_length_bounds

        accelerator.print("===training policy===")
        start_time = time.time()
        stats_shape = (args.num_ppo_epochs, args.num_mini_batches, args.gradient_accumulation_steps)
        approxkl_stats = torch.zeros(stats_shape, device=device)
        pg_clipfrac_stats = torch.zeros(stats_shape, device=device)
        pg_loss_stats = torch.zeros(stats_shape, device=device)
        vf_loss_stats = torch.zeros(stats_shape, device=device)
        vf_clipfrac_stats = torch.zeros(stats_shape, device=device)
        entropy_stats = torch.zeros(stats_shape, device=device)
        ratio_stats = torch.zeros(stats_shape, device=device)
        model.train()

        # Early stopping tracking
        best_score = -float("inf")
        best_score_step = 0
        early_stop_patience = getattr(args, "early_stop_patience", 0)
        early_stop_min_steps = getattr(args, "early_stop_min_steps", 1000)
        score_window_size = getattr(args, "score_window_size", 100)
        valid_threshold = getattr(args, "best_valid_threshold", 0.98)
        task_score_history = {
            TASK_5PRIME: deque(maxlen=score_window_size),
            TASK_3PRIME: deque(maxlen=score_window_size),
        }

        self.state.global_step = 0
        self.state.episode = 0
        self.state.max_steps = args.num_total_batches
        self.state.num_train_epochs = args.total_episodes / self.train_dataset_len
        if args.logging_steps is not None:
            if args.logging_steps < 1:
                self.state.logging_steps = math.ceil(self.state.max_steps * args.logging_steps)
            else:
                self.state.logging_steps = args.logging_steps
        if args.eval_steps is not None:
            if args.eval_steps < 1:
                self.state.eval_steps = math.ceil(self.state.max_steps * args.eval_steps)
            else:
                self.state.eval_steps = args.eval_steps
        if args.save_steps is not None:
            if args.save_steps < 1:
                self.state.save_steps = math.ceil(self.state.max_steps * args.save_steps)
            else:
                self.state.save_steps = args.save_steps
        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

        if self.is_deepspeed_enabled:
            self.deepspeed = self.model
            self.model_wrapped = self.model

        for update in range(1, args.num_total_batches + 1):
            self.state.episode += 1 * args.batch_size
            data = next(iter_dataloader)
            with torch.no_grad():
                queries = data["input_ids"].to(device)
                context_length = queries.shape[1]
                responses = []
                postprocessed_responses = []
                logprobs = []
                ref_logprobs = []
                scores = []
                extend_valids = []
                sequence_lengths = []
                values = []
                with unwrap_model_for_generation(
                    self.model, self.accelerator,
                    gather_deepspeed3_params=self.args.ds3_gather_for_generation,
                ) as unwrapped_model:
                    task_ids = data["task_id"].to(device)
                    prompt_utr_prefix_lens = data["prompt_utr_prefix_len"].to(device)
                    query_responses, logitss = task_aware_batch_generation(
                        unwrapped_model.policy,
                        queries,
                        task_ids,
                        prompt_utr_prefix_lens,
                        args.local_rollout_forward_batch_size,
                        processing_class.pad_token_id,
                        generation_config,
                        token_ids,
                        length_bounds,
                    )

                for i in range(0, queries.shape[0], args.local_rollout_forward_batch_size):
                    query = queries[i: i + args.local_rollout_forward_batch_size]
                    query_response = query_responses[i: i + args.local_rollout_forward_batch_size]
                    response = query_response[:, context_length:]
                    logits = logitss[i: i + args.local_rollout_forward_batch_size]
                    logprob = selective_log_softmax(logits, response)
                    del logits
                    empty_cache()

                    if ref_policy is None:
                        with self.null_ref_context():
                            ref_output = forward(model.policy, query_response, processing_class.pad_token_id)
                    else:
                        ref_output = forward(ref_policy, query_response, processing_class.pad_token_id)
                    ref_logits = ref_output.logits[:, context_length - 1: -1]
                    ref_logits /= args.temperature + 1e-7
                    ref_logits = apply_utr_action_mask(
                        ref_logits, response, task_ids[i:i + len(query)],
                        prompt_utr_prefix_lens[i:i + len(query)], token_ids, length_bounds,
                    )
                    ref_logprob = selective_log_softmax(ref_logits, response)
                    del ref_output, ref_logits
                    empty_cache()

                    postprocessed_response = response
                    if self.stop_token_id is not None:
                        postprocessed_response = truncate_response(
                            self.stop_token_id, processing_class.pad_token_id, response
                        )

                    postprocessed_query_response = torch.cat((query, postprocessed_response), 1)
                    sequence_length = first_true_indices(postprocessed_response == processing_class.pad_token_id) - 1
                    unwrapped_value_model = accelerator.unwrap_model(model).value_model
                    full_value, _, _ = get_reward(
                        unwrapped_value_model, query_response, processing_class.pad_token_id, context_length
                    )
                    value = full_value[:, context_length - 1: -1].squeeze(-1)
                    _, score, _ = get_reward(
                        reward_model, postprocessed_query_response, processing_class.pad_token_id, context_length
                    )

                    full_seq = [
                        " ".join(processing_class.convert_ids_to_tokens(seq))
                        for seq in postprocessed_query_response
                    ]
                    extend_valid = check_extend_pair_valid(full_seq).to(score.device)
                    extend_token_penalty = self._reward_fn(full_seq, device=score.device)
                    score += extend_token_penalty

                    responses.append(response)
                    postprocessed_responses.append(postprocessed_response)
                    logprobs.append(logprob)
                    ref_logprobs.append(ref_logprob)
                    sequence_lengths.append(sequence_length)
                    scores.append(score)
                    extend_valids.append(extend_valid)
                    values.append(value)

                responses = torch.cat(responses, 0)
                postprocessed_responses = torch.cat(postprocessed_responses, 0)
                logprobs = torch.cat(logprobs, 0)
                ref_logprobs = torch.cat(ref_logprobs, 0)
                sequence_lengths = torch.cat(sequence_lengths, 0)
                scores = torch.cat(scores, 0)
                extend_valid = torch.cat(extend_valids, 0)
                values = torch.cat(values, 0)
                del logprob, ref_logprob, full_value, value, score, unwrapped_model
                empty_cache()
                gc.collect()

                contain_eos_token = torch.any(postprocessed_responses == self.processing_class.eos_token_id, dim=-1)
                if self.args.missing_eos_penalty is not None:
                    scores[~contain_eos_token] -= self.args.missing_eos_penalty
                raw_scores_for_metrics = scores.clone()
                utr5_score_scale = float(getattr(args, "utr5_score_scale", 1.0))
                utr3_score_scale = float(getattr(args, "utr3_score_scale", 1.0))
                if utr5_score_scale != 1.0 or utr3_score_scale != 1.0:
                    score_scales = torch.ones_like(scores)
                    score_scales[task_ids == TASK_5PRIME] = utr5_score_scale
                    score_scales[task_ids == TASK_3PRIME] = utr3_score_scale
                    scores = scores * score_scales

                response_idxs = torch.arange(responses.shape[1], device=responses.device).repeat(responses.shape[0], 1)
                padding_mask = response_idxs > sequence_lengths.unsqueeze(1)
                logprobs = torch.masked_fill(logprobs, padding_mask, INVALID_LOGPROB)
                ref_logprobs = torch.masked_fill(ref_logprobs, padding_mask, INVALID_LOGPROB)
                sequence_lengths_p1 = sequence_lengths + 1
                padding_mask_p1 = response_idxs > (sequence_lengths_p1.unsqueeze(1))
                values = torch.masked_fill(values, padding_mask_p1, 0)

                logr = ref_logprobs - logprobs
                kl = -logr if args.kl_estimator == "k1" else (logr.exp() - 1) - logr
                non_score_reward = -args.kl_coef * kl
                rewards = non_score_reward.clone()
                actual_start = torch.arange(rewards.size(0), device=rewards.device)
                actual_end = torch.where(sequence_lengths_p1 < rewards.size(1), sequence_lengths_p1, sequence_lengths)
                rewards[actual_start, actual_end] += scores

                if args.whiten_rewards:
                    rewards = masked_whiten(rewards, mask=~padding_mask_p1, shift_mean=False)
                    rewards = torch.masked_fill(rewards, padding_mask_p1, 0)

                lastgaelam = 0
                advantages_reversed = []
                gen_length = responses.shape[1]
                for t in reversed(range(gen_length)):
                    nextvalues = values[:, t + 1] if t < gen_length - 1 else 0.0
                    delta = rewards[:, t] + args.gamma * nextvalues - values[:, t]
                    lastgaelam = delta + args.gamma * args.lam * lastgaelam
                    advantages_reversed.append(lastgaelam)
                advantages = torch.stack(advantages_reversed[::-1], axis=1)
                returns = advantages + values
                advantages = masked_whiten(advantages, ~padding_mask)
                advantages = torch.masked_fill(advantages, padding_mask, 0)
                empty_cache()

            for ppo_epoch_idx in range(args.num_ppo_epochs):
                b_inds = np.random.permutation(args.local_batch_size)
                minibatch_idx = 0
                for mini_batch_start in range(0, args.local_batch_size, args.local_mini_batch_size):
                    mini_batch_end = mini_batch_start + args.local_mini_batch_size
                    mini_batch_inds = b_inds[mini_batch_start:mini_batch_end]
                    gradient_accumulation_idx = 0
                    for micro_batch_start in range(0, args.local_mini_batch_size, args.per_device_train_batch_size):
                        with accelerator.accumulate(model):
                            micro_batch_end = micro_batch_start + args.per_device_train_batch_size
                            micro_batch_inds = mini_batch_inds[micro_batch_start:micro_batch_end]
                            mb_advantage = advantages[micro_batch_inds]
                            mb_responses = responses[micro_batch_inds]
                            mb_query_responses = query_responses[micro_batch_inds]
                            mb_logprobs = logprobs[micro_batch_inds]
                            mb_return = returns[micro_batch_inds]
                            mb_values = values[micro_batch_inds]

                            output, vpred_temp = forward(model, mb_query_responses, processing_class.pad_token_id)
                            logits = output.logits[:, context_length - 1: -1]
                            logits /= args.temperature + 1e-7
                            logits = apply_utr_action_mask(
                                logits, mb_responses, task_ids[micro_batch_inds],
                                prompt_utr_prefix_lens[micro_batch_inds], token_ids, length_bounds,
                            )
                            new_logprobs = selective_log_softmax(logits, mb_responses)
                            new_logprobs = torch.masked_fill(
                                new_logprobs, padding_mask[micro_batch_inds], INVALID_LOGPROB
                            )
                            vpred = vpred_temp[:, context_length - 1: -1].squeeze(-1)
                            vpred = torch.masked_fill(vpred, padding_mask_p1[micro_batch_inds], 0)
                            vpredclipped = torch.clamp(
                                vpred,
                                mb_values - args.cliprange_value,
                                mb_values + args.cliprange_value,
                            )
                            vf_losses1 = torch.square(vpred - mb_return)
                            vf_losses2 = torch.square(vpredclipped - mb_return)
                            vf_loss_max = torch.max(vf_losses1, vf_losses2)
                            vf_loss = 0.5 * masked_mean(vf_loss_max, ~padding_mask_p1[micro_batch_inds])
                            vf_clipfrac = masked_mean(
                                (vf_losses2 > vf_losses1).float(), ~padding_mask_p1[micro_batch_inds]
                            )
                            logprobs_diff = new_logprobs - mb_logprobs
                            ratio = torch.exp(logprobs_diff)
                            pg_losses = -mb_advantage * ratio
                            pg_losses2 = -mb_advantage * torch.clamp(ratio, 1.0 - args.cliprange, 1.0 + args.cliprange)
                            pg_loss_max = torch.max(pg_losses, pg_losses2)
                            pg_loss = masked_mean(pg_loss_max, ~padding_mask[micro_batch_inds])
                            loss = pg_loss + args.vf_coef * vf_loss
                            accelerator.backward(loss)
                            optimizer.step()
                            optimizer.zero_grad()
                            with torch.no_grad():
                                pg_clipfrac = masked_mean(
                                    (pg_losses2 > pg_losses).float(), ~padding_mask[micro_batch_inds]
                                )
                                prob_dist = torch.nn.functional.softmax(logits, dim=-1)
                                entropy = torch.logsumexp(logits, dim=-1) - torch.sum(prob_dist * logits, dim=-1)
                                approxkl = 0.5 * (logprobs_diff ** 2).mean()
                                approxkl_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = approxkl
                                pg_clipfrac_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = pg_clipfrac
                                pg_loss_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = pg_loss
                                vf_loss_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = vf_loss
                                vf_clipfrac_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = vf_clipfrac
                                entropy_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = entropy.mean()
                                ratio_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = ratio.mean()
                        gradient_accumulation_idx += 1
                    minibatch_idx += 1
                    del (
                        output, vpred_temp, logits, new_logprobs, vpred, vpredclipped,
                        vf_losses1, vf_losses2, vf_loss, vf_clipfrac, logprobs_diff,
                        ratio, pg_losses, pg_losses2, pg_loss_max, pg_loss, loss,
                        pg_clipfrac, prob_dist, entropy, approxkl, mb_return,
                        mb_advantage, mb_values, mb_responses, mb_query_responses, mb_logprobs,
                    )
                    empty_cache()

            with torch.no_grad():
                mean_kl = kl.sum(1).mean()
                mean_entropy = (-logprobs).sum(1).mean()
                mean_non_score_reward = non_score_reward.sum(1).mean()
                rlhf_reward = mean_non_score_reward + scores.mean()
                eps = int(self.state.episode / (time.time() - start_time))
                metrics = {}
                metrics["eps"] = eps
                metrics["objective/kl"] = self.accelerator.gather_for_metrics(mean_kl).mean().item()
                metrics["objective/entropy"] = self.accelerator.gather_for_metrics(mean_entropy).mean().item()
                metrics["objective/non_score_reward"] = self.accelerator.gather_for_metrics(mean_non_score_reward).mean().item()
                metrics["objective/rlhf_reward"] = self.accelerator.gather_for_metrics(rlhf_reward).mean().item()
                metrics["objective/scores"] = self.accelerator.gather_for_metrics(raw_scores_for_metrics.mean()).mean().item()
                metrics["objective/optimized_scores"] = self.accelerator.gather_for_metrics(scores.mean()).mean().item()
                metrics["objective/utr5_score_scale"] = utr5_score_scale
                metrics["objective/utr3_score_scale"] = utr3_score_scale
                metrics["format/extend_valid_rate"] = self.accelerator.gather_for_metrics(extend_valid.mean()).mean().item()
                base_ids = torch.as_tensor(token_ids["bases"], device=device)
                generated_lengths = (responses.unsqueeze(-1) == base_ids).any(-1).sum(1) + prompt_utr_prefix_lens
                per_task = {}
                for task_id, suffix in ((TASK_5PRIME, "utr5"), (TASK_3PRIME, "utr3")):
                    task_mask = task_ids == task_id
                    task_scores = raw_scores_for_metrics[task_mask]
                    task_optimized_scores = scores[task_mask]
                    task_valid = extend_valid[task_mask]
                    task_lengths = generated_lengths[task_mask].float()
                    minimum, maximum = length_bounds[task_id]
                    task_hit = ((task_lengths >= minimum) & (task_lengths <= maximum)).float()
                    task_kl = kl[task_mask].sum(1)
                    task_rlhf = non_score_reward[task_mask].sum(1) + task_optimized_scores
                    task_scores = self.accelerator.gather_for_metrics(task_scores)
                    task_optimized_scores = self.accelerator.gather_for_metrics(task_optimized_scores)
                    task_valid = self.accelerator.gather_for_metrics(task_valid)
                    task_lengths = self.accelerator.gather_for_metrics(task_lengths)
                    task_hit = self.accelerator.gather_for_metrics(task_hit)
                    task_kl = self.accelerator.gather_for_metrics(task_kl)
                    task_rlhf = self.accelerator.gather_for_metrics(task_rlhf)
                    per_task[task_id] = {"score": task_scores.mean().item(), "valid": task_valid.mean().item()}
                    metrics[f"objective/scores_{suffix}"] = task_scores.mean().item()
                    metrics[f"objective/optimized_scores_{suffix}"] = task_optimized_scores.mean().item()
                    metrics[f"objective/kl_{suffix}"] = task_kl.mean().item()
                    metrics[f"objective/rlhf_reward_{suffix}"] = task_rlhf.mean().item()
                    metrics[f"format/{suffix}_valid_rate"] = task_valid.mean().item()
                    metrics[f"length/{suffix}_mean"] = task_lengths.mean().item()
                    metrics[f"length/{suffix}_target_hit_rate"] = task_hit.mean().item()
                metrics["policy/approxkl_avg"] = self.accelerator.gather_for_metrics(approxkl_stats).mean().item()
                metrics["policy/clipfrac_avg"] = self.accelerator.gather_for_metrics(pg_clipfrac_stats).mean().item()
                metrics["loss/policy_avg"] = self.accelerator.gather_for_metrics(pg_loss_stats).mean().item()
                metrics["loss/value_avg"] = self.accelerator.gather_for_metrics(vf_loss_stats).mean().item()
                metrics["val/clipfrac_avg"] = self.accelerator.gather_for_metrics(vf_clipfrac_stats).mean().item()
                metrics["policy/entropy_avg"] = self.accelerator.gather_for_metrics(entropy_stats).mean().item()
                metrics["val/ratio"] = self.accelerator.gather_for_metrics(ratio_stats).mean().item()
                metrics["val/ratio_var"] = self.accelerator.gather_for_metrics(ratio_stats).var().item()
                metrics["val/num_eos_tokens"] = (responses == processing_class.eos_token_id).sum().item()
                metrics["lr"] = self.lr_scheduler.get_last_lr()[0]
                metrics["episode"] = self.state.episode
                self.state.epoch = self.state.episode / self.train_dataset_len
                self.state.global_step += 1
                for task_id in (TASK_5PRIME, TASK_3PRIME):
                    task_score_history[task_id].append(per_task[task_id]["score"])
                window_ready = all(len(history) == score_window_size for history in task_score_history.values())
                both_valid = all(per_task[task]["valid"] >= valid_threshold for task in per_task)
                if window_ready:
                    selection_utr5_weight = float(getattr(args, "selection_utr5_weight", 0.5))
                    selection_utr3_weight = float(getattr(args, "selection_utr3_weight", 1.0 - selection_utr5_weight))
                    total_selection_weight = selection_utr5_weight + selection_utr3_weight
                    if total_selection_weight <= 0:
                        selection_utr5_weight, selection_utr3_weight, total_selection_weight = 0.5, 0.5, 1.0
                    selection_utr5_weight /= total_selection_weight
                    selection_utr3_weight /= total_selection_weight
                    selection_score = selection_utr5_weight * sum(task_score_history[TASK_5PRIME]) / score_window_size
                    selection_score += selection_utr3_weight * sum(task_score_history[TASK_3PRIME]) / score_window_size
                    metrics["objective/selection_score"] = selection_score
                    metrics["objective/selection_utr5_weight"] = selection_utr5_weight
                    metrics["objective/selection_utr3_weight"] = selection_utr3_weight
                    if both_valid and selection_score > best_score:
                        best_score = selection_score
                        best_score_step = self.state.global_step
                        self._save_checkpoint(model, trial=None)
                        accelerator.print(f"[Best] selection_score={best_score:.4f} at step {best_score_step}")

                self.log(metrics)

                if early_stop_patience > 0 and self.state.global_step >= early_stop_min_steps and window_ready:
                    steps_without_improvement = self.state.global_step - best_score_step
                    if steps_without_improvement >= early_stop_patience:
                        accelerator.print(f"[EarlyStop] No improvement for {steps_without_improvement} steps (patience={early_stop_patience}). Stopping training.")
                        accelerator.print(f"[EarlyStop] Best score: {best_score:.4f} at step {best_score_step}")
                        break

            self.lr_scheduler.step()
            self.control = self.callback_handler.on_step_end(args, self.state, self.control)
            if self.control.should_save:
                self._save_checkpoint(model, trial=None)
                self.control = self.callback_handler.on_save(self.args, self.state, self.control)
            del kl, mean_kl, mean_entropy, mean_non_score_reward, scores, metrics, non_score_reward, raw_scores_for_metrics
            empty_cache()
            gc.collect()

            if args.num_sample_generations > 0 and (update - 1) % self.sample_generations_freq == 0:
                self.generate_completions(sampling=True)
                empty_cache()
            del (
                query_responses, responses, postprocessed_responses, logprobs, ref_logprobs,
                values, sequence_lengths, contain_eos_token, sequence_lengths_p1,
                response_idxs, padding_mask, padding_mask_p1, rewards,
                actual_start, actual_end, advantages, returns,
            )
            empty_cache()

        self.control = self.callback_handler.on_train_end(args, self.state, self.control)
        if self.control.should_save:
            self._save_checkpoint(model, trial=None)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)

    def generate_completions(self, sampling: bool = False):
        args = self.args
        processing_class = self.processing_class
        generation_config = GenerationConfig(
            max_new_tokens=self.args.response_length,
            temperature=(0.01 + 1e-7),
            top_k=0.0,
            top_p=1.0,
            do_sample=True,
            pad_token_id=processing_class.pad_token_id,
            eos_token_id=processing_class.eos_token_id,
        )

        table = defaultdict(list)
        with unwrap_model_for_generation(
            self.model, self.accelerator,
            gather_deepspeed3_params=self.args.ds3_gather_for_generation,
        ) as unwrapped_model:
            for batch in self.eval_dataloader:
                query = batch["input_ids"]
                with torch.no_grad():
                    context_length = query.shape[1]
                    task_ids = batch["task_id"].to(query.device)
                    prefix_lens = batch["prompt_utr_prefix_len"].to(query.device)
                    query_response, _ = task_aware_batch_generation(
                        unwrapped_model.policy,
                        query,
                        task_ids,
                        prefix_lens,
                        query.shape[0],
                        processing_class.pad_token_id,
                        generation_config,
                        self._utr_token_ids,
                        self._utr_length_bounds,
                    )
                    response = query_response[:, context_length:]
                    postprocessed_response = response
                    if self.stop_token_id is not None:
                        postprocessed_response = truncate_response(
                            self.stop_token_id, processing_class.pad_token_id, response
                        )
                    for i in query.tolist():
                        table["query"].append(
                            gather_object(" ".join(processing_class.convert_ids_to_tokens(i)))
                        )
                    for i in postprocessed_response.tolist():
                        tokens = processing_class.convert_ids_to_tokens(i)
                        for idx, token in enumerate(tokens):
                            if token.startswith("U_"):
                                tokens[idx] = token[2:]
                        table["model response"].append(
                            gather_object(" ".join(tokens))
                        )
                    postprocessed_query_response = torch.cat((query, postprocessed_response), 1)
                    _, score, _ = get_reward(
                        self.reward_model, postprocessed_query_response,
                        processing_class.pad_token_id, context_length,
                    )
                    table["score"].extend(self.accelerator.gather_for_metrics(score).float().cpu().numpy())

                if sampling:
                    break

        df = pd.DataFrame(table)
        if self.accelerator.is_main_process:
            if is_rich_available():
                print_rich_table(df.iloc[:5])
            if "wandb" in args.report_to:
                import wandb
                if wandb.run is not None:
                    wandb.log({"completions": wandb.Table(dataframe=df)})
            if "comet_ml" in args.report_to:
                log_table_to_comet_experiment(name="completions.csv", table=df)


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def _preprocess_dataset(dataset, tokenizer: PreTrainedTokenizerFast):
    """Tokenize complete prompts while preserving UTR task metadata."""
    def _map_fn(examples):
        prompt_tokens = [prompt.split() for prompt in examples["prompt"]]
        task_ids = []
        prefix_lens = []
        for task, tokens in zip(examples["task"], prompt_tokens):
            if task not in TASK_TO_ID:
                raise ValueError(f"Unknown UTR task: {task}")
            task_ids.append(TASK_TO_ID[task])
            extend_tag = f"<{task}>"
            extend_idx = tokens.index(extend_tag)
            prefix_lens.append(sum(token.startswith("U_") for token in tokens[extend_idx + 1:]))
        return {
            "input_ids": [tokenizer.convert_tokens_to_ids(tokens) for tokens in prompt_tokens],
            "task": examples["task"],
            "task_id": task_ids,
            "prompt_utr_prefix_len": prefix_lens,
        }

    return dataset.map(_map_fn, batched=True, remove_columns=dataset.column_names)


def _make_left_pad_collator(tokenizer: PreTrainedTokenizerFast, max_prompt_length: int | None = None):
    """Left-pad collator so all prompts in a batch share the same length."""
    def _collate(batch):
        prompt_ids = [torch.tensor(x["input_ids"], dtype=torch.long) for x in batch]
        max_len = max(len(p) for p in prompt_ids)
        if max_prompt_length is not None and max_len > max_prompt_length:
            raise ValueError(
                f"Prompt length {max_len} exceeds max_prompt_length={max_prompt_length}; "
                "refusing to truncate the CDS required by the reward model"
            )

        input_ids_out, attention_mask_out = [], []
        for p in prompt_ids:
            pad_len = max_len - len(p)
            input_ids_out.append(
                torch.cat([torch.full((pad_len,), tokenizer.pad_token_id), p])
            )
            attention_mask_out.append(
                torch.cat([torch.zeros(pad_len, dtype=torch.long), torch.ones(len(p), dtype=torch.long)])
            )
        return {
            "input_ids": torch.stack(input_ids_out),
            "attention_mask": torch.stack(attention_mask_out),
            "task_id": torch.tensor([x["task_id"] for x in batch], dtype=torch.long),
            "prompt_utr_prefix_len": torch.tensor(
                [x["prompt_utr_prefix_len"] for x in batch], dtype=torch.long
            ),
            "task": [x["task"] for x in batch],
        }

    return _collate


# ---------------------------------------------------------------------------
# Hydra entry point
# ---------------------------------------------------------------------------

@hydra.main(config_path=str(Path(__file__).resolve().parents[2] / "conf" / "utr_ppo"), config_name="train_config", version_base=None)
def main(cfg: DictConfig) -> None:
    from mRNA_LM.modeling_transformer.modeling_mrna_lm import (  # type: ignore[import]
        mRNA_LMForCausalLM,
        mRNA_LMForSequenceClassification,
    )

    print(OmegaConf.to_yaml(cfg))

    # --- Clean output dir ---
    output_dir = Path(cfg.ppo.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Training output directory must be empty: {output_dir}")

    # --- Tokenizer ---
    tokenizer = PreTrainedTokenizerFast.from_pretrained(Path(cfg.model.model_name_or_path))
    # --- Models (use Path() for local checkpoints to bypass HF hub validation) ---
    reward_model = mRNA_LMForSequenceClassification.from_pretrained(Path(cfg.model.reward_model_path))
    value_model = mRNA_LMForSequenceClassification.from_pretrained(Path(cfg.model.reward_model_path))
    policy_checkpoint = cfg.model.get("policy_checkpoint_path", None)
    policy_path = Path(policy_checkpoint) if policy_checkpoint else Path(cfg.model.model_name_or_path)
    policy = mRNA_LMForCausalLM.from_pretrained(policy_path)
    ref_policy = mRNA_LMForCausalLM.from_pretrained(Path(cfg.model.model_name_or_path))
    if policy_checkpoint:
        print(f"[WarmStart] policy={policy_path}; reference={cfg.model.model_name_or_path}")

    # --- Reward function ---
    reward_fn_path = cfg.reward.get("reward_fn_path", None)
    _reward_fn = load_reward_fn(reward_fn_path)
    utr5_target_len = cfg.utr.utr5_target_length
    utr3_target_len = cfg.utr.utr3_target_length

    # Bind reward fn with target lengths into the trainer
    import functools
    bound_reward_fn = functools.partial(
        _reward_fn,
        utr5_target_len=utr5_target_len,
        utr3_target_len=utr3_target_len,
    )

    # --- Dataset ---
    raw = load_dataset("json", data_files=cfg.dataset.train_path, split="train")
    split = raw.train_test_split(test_size=cfg.dataset.test_size, seed=cfg.dataset.seed)
    tokenized = {
        key: _preprocess_dataset(split[key], tokenizer)
        for key in ("train", "test")
    }

    # --- PPO config ---
    ppo_config = PPOConfig(
        output_dir=cfg.ppo.output_dir,
        total_episodes=cfg.ppo.total_episodes,
        per_device_train_batch_size=cfg.ppo.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.ppo.gradient_accumulation_steps,
        learning_rate=cfg.ppo.learning_rate,
        lr_scheduler_type=cfg.ppo.lr_scheduler_type,
        warmup_steps=cfg.ppo.warmup_steps,
        response_length=cfg.ppo.response_length,
        temperature=cfg.ppo.temperature,
        kl_coef=cfg.ppo.kl_coef,
        kl_estimator=cfg.ppo.kl_estimator,
        cliprange=cfg.ppo.cliprange,
        cliprange_value=cfg.ppo.cliprange_value,
        vf_coef=cfg.ppo.vf_coef,
        gamma=cfg.ppo.gamma,
        lam=cfg.ppo.lam,
        whiten_rewards=cfg.ppo.whiten_rewards,
        missing_eos_penalty=cfg.ppo.missing_eos_penalty,
        num_ppo_epochs=cfg.ppo.num_ppo_epochs,
        num_mini_batches=cfg.ppo.num_mini_batches,
        local_rollout_forward_batch_size=cfg.ppo.local_rollout_forward_batch_size,
        logging_steps=cfg.ppo.logging_steps,
        save_steps=cfg.ppo.save_steps,
        num_sample_generations=cfg.ppo.num_sample_generations,
        report_to=list(cfg.ppo.report_to),
        ds3_gather_for_generation=cfg.ppo.ds3_gather_for_generation,
        stop_token_id=tokenizer.eos_token_id,
        save_total_limit=cfg.ppo.get("save_total_limit", None),
        save_only_model=cfg.ppo.get("save_only_model", False),
    )
    ppo_config.early_stop_patience = cfg.ppo.get("early_stop_patience", 0)
    ppo_config.early_stop_min_steps = cfg.ppo.get("early_stop_min_steps", 1000)
    ppo_config.score_window_size = cfg.ppo.get("score_window_size", 100)
    ppo_config.best_valid_threshold = cfg.ppo.get("best_valid_threshold", 0.98)
    ppo_config.selection_utr5_weight = cfg.ppo.get("selection_utr5_weight", 0.5)
    ppo_config.selection_utr3_weight = cfg.ppo.get("selection_utr3_weight", 0.5)
    ppo_config.utr5_score_scale = cfg.reward.get("utr5_score_scale", 1.0)
    ppo_config.utr3_score_scale = cfg.reward.get("utr3_score_scale", 1.0)

    # --- Trainer ---
    trainer = Custom_PPO_Trainer(
        args=ppo_config,
        processing_class=tokenizer,
        data_collator=_make_left_pad_collator(tokenizer),
        model=policy,
        ref_model=ref_policy,
        reward_model=reward_model,
        value_model=value_model,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
    )
    # Attach the bound reward function so train() can call self._reward_fn(...)
    trainer._reward_fn = bound_reward_fn
    trainer._utr_token_ids = utr_token_ids(tokenizer)
    trainer._utr_length_bounds = {
        TASK_5PRIME: (cfg.utr.utr5_min_length, cfg.utr.utr5_max_length),
        TASK_3PRIME: (cfg.utr.utr3_min_length, cfg.utr.utr3_max_length),
    }
    configured_run_name = cfg.ppo.get("run_name", None)
    if configured_run_name:
        # PPOTrainer synthesizes a timestamped name in __init__; restore the
        # experiment-level name before callbacks (including W&B) are started.
        trainer.args.run_name = str(configured_run_name)
    if cfg.utr.enforce_generation_grammar is not True:
        raise ValueError("This trainer requires utr.enforce_generation_grammar=true for PPO consistency")
    if cfg.utr.balance_tasks_per_batch:
        balanced_sampler = BalancedTaskBatchSampler(
            tokenized["train"]["task_id"], trainer.args.local_batch_size, cfg.dataset.seed
        )
        balanced_loader = DataLoader(
            tokenized["train"], batch_sampler=balanced_sampler,
            collate_fn=_make_left_pad_collator(tokenizer),
        )
        trainer.dataloader = trainer.accelerator.prepare(balanced_loader)

    trainer.train()
    trainer.save_model(cfg.ppo.output_dir)


if __name__ == "__main__":
    main()
