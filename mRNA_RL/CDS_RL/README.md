# CDS_RL

CDS 多目标强化学习实现。当前只有一套扁平化的生产核心实现。

## 结构

- `core/env.py`：append-only CDS Gymnasium 环境。
- `core/policy.py`：共享 LM forward 的多 value-head policy。
- `core/reward.py`：CAI、MFE、naturalness 和 RND reward pipeline。
- `core/trainer.py`：PPO 训练、评估、checkpoint 和日志循环。
- `core/ppo.py`、`buffer.py`、`popart.py`：PPO 公共组件。
- `scripts/mRNA_CDS_RL_MultiHead_fast.py`：训练入口。
- `scripts/finetune_cds_fast.py`：checkpoint 微调入口。
- `scripts/cds_gen.py`：CDS 生成和 UTR prompt 生成入口。
- `../conf/cds_ppo/`：实际 Hydra 配置目录。

## 命令

```bash
python -m mRNA_RL.CDS_RL.scripts.mRNA_CDS_RL_MultiHead_fast
python -m mRNA_RL.CDS_RL.scripts.finetune_cds_fast \
  finetune.checkpoint_path=/path/to/checkpoint.pt
python -m mRNA_RL.CDS_RL.scripts.cds_gen \
  model.rl_checkpoint_path=/path/to/checkpoint.pt
```

长蛋白优化直接通过训练配置覆盖：

```bash
python -m mRNA_RL.CDS_RL.scripts.mRNA_CDS_RL_MultiHead_fast \
  fast_long_protein_mode=true \
  fast_long_profile=balanced \
  model.dtype=bfloat16
```

所有新产物应保存到仓库根目录 `exp/CDS_RL/`。历史源码内结果已迁移到 `exp/CDS_RL/legacy_in_tree_artifacts/`。
