# mRNA_RL

mRNA 强化学习模块分为 CDS 设计、UTR 设计和统一流水线。

## 目录

- `CDS_RL/`：CDS 多目标 PPO，唯一实现位于 `core/`。
- `UTR_RL/UTR_PPO/`：UTR PPO、生成和筛选。
- `UTR_RL/UTR_RM/`：UTR reward model 训练与评估。
- `conf/cds_ppo/`：CDS 训练、微调、生成及消融配置。
- `conf/utr_ppo/`：UTR 训练、生成和评估配置。
- `conf/legacy/`：仅供追溯、不被生产入口加载的旧配置。
- `conf/pipeline.yaml`：四阶段统一流水线配置。
- `run_pipeline.py`：统一流水线入口。

运行产物、W&B、CSV、checkpoint 和图表应写入仓库根目录的 `exp/`，不应写入 `mRNA_RL/` 源码包。

配置默认使用 `/root/autodl-tmp/mRNA_RLGen`。在其他位置运行时设置：

```bash
export MRNA_RLGEN_ROOT=/path/to/mRNA_RLGen
```

## 常用入口

```bash
python -m mRNA_RL.CDS_RL.scripts.mRNA_CDS_RL_MultiHead_fast
python -m mRNA_RL.CDS_RL.scripts.finetune_cds_fast finetune.checkpoint_path=/path/to/checkpoint.pt
python -m mRNA_RL.CDS_RL.scripts.cds_gen model.rl_checkpoint_path=/path/to/checkpoint.pt
python -m mRNA_RL.UTR_RL.UTR_PPO.mRNA_utr_ppo_trl
python -m mRNA_RL.UTR_RL.UTR_PPO.mRNA_utr_gen
python -m mRNA_RL.run_pipeline
```
