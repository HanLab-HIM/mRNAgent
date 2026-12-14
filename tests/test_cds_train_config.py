from pathlib import Path

from hydra import compose, initialize_config_dir


CONFIG_DIR = Path(__file__).resolve().parents[1] / "mRNA_RL" / "conf" / "cds_ppo"


def _compose():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name="train_config")


def test_fast_train_config_declares_all_runtime_controls():
    cfg = _compose()
    assert set(cfg.model) >= {
        "checkpoint_path", "freeze_backbone", "dtype", "mixed_precision",
        "gradient_checkpointing", "torch_compile", "compile_mode",
    }
    assert set(cfg.reward) >= {
        "cai_weight", "mfe_weight", "naturalness_weight", "curiosity_weight",
        "normalizer_beta", "normalizer_warmup", "min_codons", "mfe_interval",
        "nat_interval", "mfe_window_nt", "mfe_backend", "linearfold_binary",
        "linearfold_beam_size", "compile_score_model",
    }
    assert set(cfg.ppo) >= {
        "learning_rate", "n_steps", "n_epochs", "num_minibatches", "gamma",
        "gae_lambda", "clip_range", "ent_coef", "vf_coef", "max_grad_norm",
        "target_kl", "total_timesteps", "anneal_lr", "clip_vloss", "norm_adv",
        "weight_value_loss", "log_advantage_correlations", "device",
    }
    for key in (
        "fast_train_profile", "fast_test_protein_len", "fast_long_protein_mode",
        "fast_long_min_aa", "fast_long_profile", "fast_long_mfe_interval",
        "fast_long_nat_interval", "fast_long_mfe_window_nt", "profile_timing",
        "profile_cuda_sync", "seed", "log_freq",
    ):
        assert key in cfg


def test_default_config_keeps_exact_rewards_until_long_mode_is_enabled():
    cfg = _compose()
    assert cfg.fast_long_protein_mode is False
    assert cfg.reward.mfe_interval is None
    assert cfg.reward.nat_interval is None
    assert cfg.reward.mfe_window_nt is None
    assert cfg.reward.mfe_backend == "vienna"


def test_finetune_uses_one_config_namespace():
    from mRNA_RL.CDS_RL.scripts.finetune_cds_fast import prepare_finetune_config

    cfg = _compose()
    cfg.finetune.checkpoint_path = "/tmp/checkpoint.pt"
    cfg.finetune.total_timesteps = 1234
    cfg.finetune.freeze_backbone = True
    cfg.finetune.save_suffix = "preference"
    cfg.finetune.preference_transition_steps = 500

    prepared = prepare_finetune_config(cfg)
    assert prepared.ppo.total_timesteps == 1234
    assert prepared.model.freeze_backbone is True
    assert prepared.training.force_restart is True
    assert str(prepared.paths.save_base_dir).endswith("/preference")
    assert prepared.finetune.preference_transition_steps == 500
    for obsolete in (
        "fast_finetune_checkpoint",
        "fast_finetune_reset_optimizer",
        "fast_finetune_reset_popart",
        "fast_preference_transition_steps",
    ):
        assert obsolete not in prepared
