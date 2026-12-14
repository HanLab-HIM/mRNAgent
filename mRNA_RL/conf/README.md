# Hydra configurations

- `cds_ppo/train_config.yaml`：CDS 训练与 Fast 微调的基础配置。
- `cds_ppo/gen_config.yaml`：CDS 生成配置。
- `cds_ppo/ablation/`：CDS 消融覆盖配置。
- `utr_ppo/train_config.yaml`：UTR PPO 训练配置。
- `utr_ppo/gen_config.yaml`：UTR 生成配置。
- `utr_ppo/eval_config.yaml`：UTR 评估配置。
- `pipeline.yaml`：四阶段流水线配置。
- `legacy/`：不被生产入口加载，仅供追溯的历史配置。

活动配置通过 `MRNA_RLGEN_ROOT` 环境变量支持不同安装位置，默认值为 `/root/autodl-tmp/mRNA_RLGen`。运行产物默认写入仓库根目录 `exp/`。
