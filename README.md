# mRNA-RLGen

项目包含预训练 mRNA 语言模型、CDS 和 UTR 强化学习训练与生成代码。主流程输入蛋白序列，依次执行 CDS PPO、CDS 生成、UTR PPO 和 UTR 配对生成。

## 四阶段小规模验证

在项目根目录创建 Python 3.12 环境并安装四阶段依赖。部署使用 CUDA 12.4 版 PyTorch 2.5.1。若服务器基础 Python 已有该版本的 GPU PyTorch，可用 `python -m venv --system-site-packages .venv` 复用。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-pipeline.txt
```

自动识别当前源码根目录，默认输出目录带有时间戳。设置 MRNA_RLGEN_ROOT 或 project_root 可覆盖根目录。激活环境后执行以下命令。

```bash
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled OMP_NUM_THREADS=2 \
  python -m mRNA_RL.run_pipeline \
  pipeline.smoke_test=true \
  'shared.protein_sequence=MSKGEELFTGVVPILVELDG*'
```

主流程需要基础模型位于 `ckpt/mRNA_LM/`，奖励模型位于 `ckpt/UTR_Reward_model/`。两处均包含实际模型文件和 tokenizer。奖励模型来自原项目的 `ribo_reward_unclustered_random_e50_seed42/checkpoint-65124`。四阶段依赖见 `requirements-pipeline.txt`。`requirements-inference.txt` 和下方 CPU Docker 镜像仅覆盖特征提取。

原服务器的验证位于 `exp/smoke_gfp/attempt1/`。CDS PPO 完成 200 步，UTR PPO 完成 8 个 episode、4 次更新，生成 4 组结果。该规模用于验证程序连接和实际参数更新，优化效果需更充分的实验评估。

- `CDS_RL/outputs/cds_generated.csv` 保存 CDS。
- `CDS_RL/outputs/utr_prompts.jsonl` 将同批 CDS 传入 UTR 训练与生成。
- `UTR_RL/outputs/utr_gen_results.csv` 保存配对的 UTR5、CDS、UTR3 和 full_mRNA。序列采用 A/C/G/T 字母表。
- `pipeline.log` 保存四阶段执行日志。
- `verification.json` 保存命令、版本、权重变化和结果一致性校验。

远程部署验证位于 `exp/remote_smoke/20261210_111812/`，四阶段均成功，18 项回归测试通过。运行环境为 Python 3.12、PyTorch 2.5.1+cu124、Transformers 4.56.1、TRL 0.26.0。验证结果记录两段策略的实际权重变化，并核对全部 4 组 CDS 的翻译、UTR 长度与完整序列拼接。

已部署服务器的运行脚本位于 `exp/deploy/run_smoke.sh`。在项目根目录执行 `bash exp/deploy/run_smoke.sh` 可创建新的时间戳目录，重新运行测试、四阶段流程和结果校验。最新运行目录记录在 `exp/deploy/latest_run.txt`。运行日志保存在各运行目录的 `pipeline.log`，退出码保存在 `exit_code`。完整安装版本记录位于 `exp/deploy/environment.freeze.txt`。

UTR 训练输出目录必须为空，避免覆盖已有训练结果。保留的独立研究配置中有历史路径，通过四阶段入口运行时由当前根目录与共享参数覆盖。

## 蛋白特征提取辅助入口

从仓库根目录运行，使用 Python 3.12。将已有基础模型的 `config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json` 和 `special_tokens_map.json` 放在同一目录。默认读取 `ckpt/mRNA_LM/`，也可以通过 `--checkpoint` 指定路径。权重独立于源码分发。

```bash
python3.12 -m venv .venv-infer
source .venv-infer/bin/activate
python -m pip install -r requirements-inference.txt
python -m mRNA_LM.infer --protein MSKGEELFTG > embedding.json
```

标准输出是一个 JSON 对象。`length` 为残基数，`embedding` 为浮点向量，维度取决于模型的 `embed_dim`。上例用仓库本机权重得到长度 10、维度 1024。输入支持标准氨基酸和 X，末尾的停止标记可省略。默认使用 CPU，CUDA 环境可传 `--device cuda`。

## 特征提取 Docker 镜像

镜像包含 CPU 版推理依赖和模型实现。权重在运行时以只读目录挂载。以下命令从仓库根目录执行。

```bash
docker build -t mrna-rlgen .
docker run --rm -v "$PWD/ckpt/mRNA_LM:/model:ro" mrna-rlgen \
  --checkpoint /model --protein MSKGEELFTG > embedding.json
```

## 源码导航

| 位置 | 内容 |
| --- | --- |
| `mRNA_LM/infer.py` | 蛋白特征推理命令 |
| `mRNA_LM/modeling_transformer/` | 模型配置与 Transformer 实现 |
| `mRNA_LM/PT_train.py`、`mRNA_LM/conf/train/` | 语言模型预训练及配置 |
| `mRNA_LM/generate_cds.py`、`mRNA_LM/generate_utr.py` | 原有语言模型生成脚本 |
| `mRNA_RL/CDS_RL/` | CDS 强化学习源码 |
| `mRNA_RL/UTR_RL/` | UTR 奖励模型与 PPO 训练源码 |
| `mRNA_RL/conf/` | 原研究流程的配置 |
| `tests/` | 研究代码的回归测试 |

训练使用原项目的 `pyproject.toml` 与 `uv.lock`。训练数据、权重、实验产物和稿件保存在本地。部分研究配置包含原实验机路径，迁移训练环境时需调整。Docker 的构建上下文由 `.dockerignore` 限定。
