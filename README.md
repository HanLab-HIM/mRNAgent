# mRNAgent

**Protein-guided full-length mRNA design with reinforcement learning**

mRNAgent takes a target protein sequence through CDS optimization and 5′/3′ UTR design. This repository contains the pretrained mRNA language model implementation, CDS and UTR reinforcement learning code, and a runner that connects them into one four-stage workflow.

[Quick start](#quick-start) · [Workflow](#workflow) · [Training](#training-and-configuration) · [Outputs](#outputs) · [Repository guide](#repository-guide)

> **Checkpoints are distributed separately.** This repository contains source code and configuration, but no pretrained weights, reward-model weights, training data, or experiment outputs. Compatible local checkpoints are required to run the design workflow.

## Workflow

| Stage | What it does | Main implementation |
| --- | --- | --- |
| 1. CDS PPO | Optimizes synonymous codons for the target protein using CAI, MFE, naturalness, and exploration rewards | [`mRNA_RL/CDS_RL/`](mRNA_RL/CDS_RL/) |
| 2. CDS generation | Samples CDS candidates from the trained policy and prepares UTR prompts | [`cds_gen.py`](mRNA_RL/CDS_RL/scripts/cds_gen.py) |
| 3. UTR PPO | Trains a policy to design 5′ and 3′ UTRs for those CDS candidates | [`mRNA_utr_ppo_trl.py`](mRNA_RL/UTR_RL/UTR_PPO/mRNA_utr_ppo_trl.py) |
| 4. UTR generation | Generates UTR pairs, scores them, and assembles `5′ UTR + CDS + 3′ UTR` | [`mRNA_utr_gen.py`](mRNA_RL/UTR_RL/UTR_PPO/mRNA_utr_gen.py) |

The [pipeline runner](mRNA_RL/run_pipeline.py) passes checkpoints and generated CDS prompts between stages. Its defaults are in [`mRNA_RL/conf/pipeline.yaml`](mRNA_RL/conf/pipeline.yaml). The output labeled `full_mRNA` contains these three sequence regions and uses **A/C/G/T** letters; cap, poly(A) tail, nucleotide modifications, and delivery formulation are outside this output.

## Quick start

### 1. Install the pipeline environment

Use Python 3.12 on a Linux machine with an NVIDIA GPU. The four-stage environment was validated with PyTorch 2.5.1+cu124, Transformers 4.56.1, and TRL 0.26.0. Install the pipeline requirements from the repository root:

```bash
git clone https://github.com/zhimingzhang275/mRNAgent.git
cd mRNAgent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-pipeline.txt
```

If your Python environment already provides a compatible GPU build of PyTorch, you can create the virtual environment with `--system-site-packages` and reuse it.

### 2. Provide checkpoints

Place compatible checkpoints at the default paths below, or override `shared.lm_ckpt` and `shared.reward_ckpt` in the command. The base-model directory must include its model configuration, weights, and tokenizer files.

```text
ckpt/
├── mRNA_LM/           # pretrained mRNA language model and tokenizer
└── UTR_Reward_model/  # UTR reward model and tokenizer
```

The checkpoint directories are excluded from Git. The UTR reward model used in the original experiments came from `ribo_reward_unclustered_random_e50_seed42/checkpoint-65124`.

The pretrained base model is published as [mRNAgent<sup>PT</sup>](https://huggingface.co/Min275/mRNAgent). To place it at the pipeline's default path:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('Min275/mRNAgent', local_dir='ckpt/mRNA_LM')
PY
```

The Hugging Face model card also shows direct `AutoTokenizer` and `AutoModelForCausalLM` usage. That repository contains the pretraining checkpoint only; it does not contain the UTR reward model or either RL-trained policy.

### 3. Run a four-stage smoke test

This short protein exercises CDS training, CDS generation, UTR training, and full-length sequence assembly at minimal scale:

```bash
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled OMP_NUM_THREADS=2 \
  python -m mRNA_RL.run_pipeline \
  pipeline.smoke_test=true \
  'shared.protein_sequence=MSKGEELFTGVVPILVELDG*'
```

The terminal `*` denotes the stop codon. Smoke-test settings reduce CDS PPO to 200 steps and UTR PPO to 8 episodes; they verify execution, not design quality or convergence. The runner resolves the repository root and creates a timestamped output directory under `exp/pipeline/`.

For checkpoints stored elsewhere, append overrides such as `shared.lm_ckpt=/path/to/mRNA_LM` and `shared.reward_ckpt=/path/to/UTR_Reward_model`.

## Training and configuration

Remove `pipeline.smoke_test=true` to use the full configuration. The committed defaults request **2,000,000 CDS PPO timesteps** and **20,000 UTR PPO episodes**; adjust them for your experiment. For example, append `cds_rl.ppo.total_timesteps=500000` to the pipeline command.

The runner starts each stage as a separate process, connects the latest CDS checkpoint to CDS generation, passes generated CDS prompts into UTR training, and loads the resulting UTR policy for final generation. You can enable or disable stages with `pipeline.stages.*` overrides. See the [CDS guide](mRNA_RL/CDS_RL/README.md), [UTR guide](mRNA_RL/UTR_RL/README.md), and [configuration guide](mRNA_RL/conf/README.md) for individual training commands and parameters.

Set `MRNA_RLGEN_ROOT=/path/to/checkout` when using individual stage scripts from a nonstandard location. Some standalone research configurations retain paths from the original experiment environment; the four-stage runner supplies its own resolved project root and shared paths.

## Outputs

A typical run writes to `exp/pipeline/<timestamp>/`:

```text
CDS_RL/
├── model_checkpoints_multihead/  # CDS PPO checkpoints
└── outputs/
    ├── cds_generated.csv         # generated CDS candidates
    └── utr_prompts.jsonl         # prompts passed to UTR stages
UTR_RL/
├── ppo_ckpt_output/              # trained UTR policy
└── outputs/
    └── utr_gen_results.csv       # UTR5, CDS, UTR3, full_mRNA, scores, structure
```

Experiment outputs and checkpoints remain local because `exp/` and `ckpt/` are ignored by Git. Before using a candidate in an experiment, confirm its CDS translation, stop codon, UTR boundaries, and complete synthesis construct.

## Optional: protein embeddings on CPU

[`mRNA_LM/infer.py`](mRNA_LM/infer.py) is a separate, lightweight entry point for extracting a mean-pooled protein representation from a compatible base checkpoint. It does **not** perform the four-stage mRNA design workflow.

```bash
python3.12 -m venv .venv-infer
source .venv-infer/bin/activate
python -m pip install -r requirements-inference.txt
python -m mRNA_LM.infer --checkpoint ckpt/mRNA_LM \
  --protein MSKGEELFTG > embedding.json
```

The resulting JSON contains the protein length and embedding vector. A CPU Docker image is available for this entry point only:

```bash
docker build -t mrnagent-embedding .
docker run --rm -v "$PWD/ckpt/mRNA_LM:/model:ro" mrnagent-embedding \
  --checkpoint /model --protein MSKGEELFTG > embedding.json
```

## Repository guide

| Path | Contents |
| --- | --- |
| [`mRNA_LM/`](mRNA_LM/) | Base language model, pretraining, and generation code |
| [`mRNA_RL/CDS_RL/`](mRNA_RL/CDS_RL/) | CDS PPO, reward calculation, and generation |
| [`mRNA_RL/UTR_RL/`](mRNA_RL/UTR_RL/) | UTR reward model, PPO, and generation |
| [`mRNA_RL/conf/`](mRNA_RL/conf/) | Hydra configurations for individual stages and the pipeline |
| [`tests/`](tests/) | Regression tests for training configuration and sequence constraints |

Run the code-level checks with `python -m pytest -q tests`. The source tree keeps the historical `mRNA_LM` package and model class names for checkpoint compatibility; **mRNAgent** names the complete design workflow.
