# CDS_RL 目录结构

```text
CDS_RL/
├── core/
│   ├── env.py
│   ├── policy.py
│   ├── reward.py
│   ├── trainer.py
│   ├── ppo.py
│   ├── buffer.py
│   ├── popart.py
│   ├── checkpoint.py
│   ├── logger.py
│   ├── model_components.py
│   └── cds_utils.py
├── scripts/
│   ├── mRNA_CDS_RL_MultiHead_fast.py
│   ├── finetune_cds_fast.py
│   └── cds_gen.py
├── README.md
└── __init__.py
```

Hydra 配置不放在本目录，而统一位于 `mRNA_RL/conf/cds_ppo/`。实验产物统一位于仓库根目录 `exp/CDS_RL/`。
