"""Checkpoint fine-tuning entry point for CDS PPO.

All user-facing fine-tuning controls live under ``finetune.*`` in the shared
CDS training configuration. This entry point validates and applies those
controls, then delegates to the maintained CDS PPO training implementation.
"""
from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf

from mRNA_RL.CDS_RL.scripts.mRNA_CDS_RL_MultiHead_fast import main as train_main


def _is_checkpoint_set(value: object) -> bool:
    return value is not None and str(value).strip() not in {"", "???", "null", "None"}


def prepare_finetune_config(cfg: DictConfig) -> DictConfig:
    """Validate and apply the single public ``finetune.*`` configuration."""
    ft = cfg.finetune
    if not _is_checkpoint_set(ft.checkpoint_path):
        raise ValueError(
            "A checkpoint is required. Set "
            "finetune.checkpoint_path=/path/to/checkpoint.pt."
        )

    cfg.ppo.total_timesteps = int(ft.total_timesteps)
    cfg.model.freeze_backbone = bool(
        ft.freeze_backbone or cfg.model.freeze_backbone
    )

    save_suffix = str(ft.save_suffix).strip()
    if save_suffix and save_suffix != ".":
        cfg.paths.save_base_dir = str(Path(cfg.paths.save_base_dir) / save_suffix)

    # A fine-tune checkpoint is loaded explicitly by the trainer, so generic
    # auto-resume must not select a different checkpoint from the output path.
    cfg.training.force_restart = True
    cfg.callbacks.wandb.run_name = f"finetune_{cfg.callbacks.wandb.run_name}"
    return cfg


@hydra.main(
    config_path=str(Path(__file__).resolve().parents[2] / "conf" / "cds_ppo"),
    config_name="train_config",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    cfg = prepare_finetune_config(cfg)
    print("[Finetune] Effective configuration:")
    print(OmegaConf.to_yaml(cfg))
    train_main.__wrapped__(cfg)


if __name__ == "__main__":
    main()
