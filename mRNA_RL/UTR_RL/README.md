# UTR_RL

- `UTR_PPO/`：UTR PPO 训练、生成、reward function 和筛选工具。
- `UTR_RM/`：UTR reward model 训练与评估。
- `../conf/utr_ppo/`：实际 Hydra 配置目录。

历史上混在源码目录中的 outputs、W&B 和湿实验 CSV 已完整迁移到：

```text
exp/UTR_RL/legacy_in_tree/
├── results/
└── tracking/wandb/
```

新运行产物必须继续写入 `exp/UTR_RL/`。
