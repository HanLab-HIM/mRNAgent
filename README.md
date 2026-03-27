# mRNA-RLGen

A research framework for mRNA sequence generation and optimization, combining a custom autoregressive language model with reinforcement learning.

## Overview

The project is divided into two main components:

- **mRNA_LM** — A from-scratch Transformer language model (ProGen-style architecture) pre-trained on human mRNA sequences, capable of generating full mRNA structures (5'UTR | CDS | 3'UTR) conditioned on a species tag and protein sequence.
- **mRNA_RL** — Reinforcement learning pipelines that fine-tune the language model to optimize biologically relevant properties (e.g., translation efficiency, mRNA secondary structure stability, codon adaptation index).

---

## Project Structure

```
mRNA_RLGen/
├── data/
│   ├── pretrained_data/          # Pre-training corpus (human mRNA sequences)
│   └── UTR_RM_data/              # UTR reward model training data (translation-level labels)
│
├── mRNA_LM/                      # Language model module
│   ├── modeling_transformer/
│   │   ├── configuration_mrna_lm.py   # mRNA_LMConfig
│   │   └── modeling_mrna_lm.py        # mRNA_LMModel / mRNA_LMForCausalLM / mRNA_LMForSequenceClassification
│   ├── tokenizer_configs/        # Tokenizer files (HuggingFace FastTokenizer format)
│   ├── PT_train.py               # Pre-training script
│   ├── generate.py               # Constrained CDS batch generation
│   └── tokenizer.py              # Tokenizer construction utilities
│
├── mRNA_RL/
│   ├── CDS_RL/
│   │   ├── mRNA_CDS_RL_SB3.py        # PPO (Stable-Baselines3) for CDS codon optimization
│   │   └── mRNA_CDS_RL_SB3_Gen.py    # Generation / evaluation for CDS RL policy
│   └── UTR_RL/
│       ├── UTR_RM/
│       │   └── Reward_train.py        # Reward model training (sequence → translation level)
│       └── UTR_PPO/
│           ├── mRNA_UTR_PPO_TRL.py        # Custom PPO trainer (TRL-based) for UTR optimization
│           ├── mRNA_UTR_PPO_TRL_Gen_Eval.py  # Generation & evaluation
│           └── mRNA_UTR_PPO_TRL_script.py    # Launch script
│
├── utils/
│   └── utils.py                  # Shared token prefix/unprefix helpers
│
└── pyproject.toml
```

---

## Tokenization

The tokenizer uses a prefix scheme to keep sequence regions unambiguous:

| Region | Prefix | Example |
|--------|--------|---------|
| Amino acid | `A_` | `A_M`, `A_K` |
| CDS codon | `C_` | `C_ATG`, `C_AAA` |
| UTR nucleotide | `U_` | `U_A`, `U_G` |

A full mRNA prompt looks like:

```
<species> S_HUMAN </species> | <protein> A_M A_S A_K ... </protein> | <generate_CDS>
```

Helper functions in `utils/utils.py`:

```python
prefix_amino_acid(seq)    # "MK" → ["A_M", "A_K"]
prefix_cds(seq)           # "ATGAAA" → ["C_ATG", "C_AAA"]
prefix_utr(seq)           # "AGCT" → ["U_A", "U_G", "U_C", "U_T"]
remove_prefix_amino_acid(prefixed)
remove_prefix_cds(prefixed)
remove_prefix_utr(prefixed)
```

---

## Installation

Requires Python >= 3.12. Uses [uv](https://github.com/astral-sh/uv) as the package manager.

```bash
# Install dependencies (CUDA 12.8 build of PyTorch)
uv sync

# Or with pip
pip install -e .
```

Key dependencies: `torch==2.7.0`, `transformers==4.55.0`, `trl>=0.22.2`, `stable-baselines3>=2.7.1`, `viennarna>=2.7.2`, `biopython>=1.86`, `gymnasium>=1.2.3`, `wandb`.

---

## Usage

### 1. Pre-training the Language Model

```bash
python -m mRNA_LM.PT_train \
    --data_file data/pretrained_data/human_mRNA_dataset_for_pretrain_no_shuffled.txt \
    --cache_path /tmp/tokenized_cache \
    --tokenizer_path mRNA_LM/tokenizer_configs \
    --output_dir ckpt/pretrain \
    --max_length 8192 \
    --stride 4096 \
    --batch_size 2 \
    --grad_accum_steps 4 \
    --epochs 10 \
    --lr 1e-4
```

Training is logged to W&B. Checkpoints are saved to `--output_dir` every `--save_steps` steps.

### 2. Constrained CDS Generation

Generate CDS sequences for a given protein, enforcing amino-acid fidelity at every decoding step via a custom `LogitsProcessor`:

```bash
python -m mRNA_LM.generate \
    --checkpoint ckpt/pretrain \
    --protein "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLK...*" \
    --out generated_seqs.csv \
    --total 100 \
    --batch-size 8 \
    --temperature 1.0 \
    --top-k 3
```

Each line of the output CSV is a decoded CDS nucleotide string.

### 3. UTR Reward Model Training

Train a sequence-classification model that predicts mRNA translation efficiency from the UTR:

```bash
python mRNA_RL/UTR_RL/UTR_RM/Reward_train.py \
    --data_path data/UTR_RM_data/utr_translation_level_data_dedup.jsonl \
    --model_name_or_path ckpt/pretrain \
    --output_dir ckpt/reward_model
```

Evaluation metrics: Pearson r, Spearman ρ, R², MAE.

### 4. UTR Optimization via PPO (TRL)

Fine-tune the LM to generate high-translation-efficiency UTRs using PPO:

```bash
python mRNA_RL/UTR_RL/UTR_PPO/mRNA_UTR_PPO_TRL_script.py
```

Or directly:

```bash
python mRNA_RL/UTR_RL/UTR_PPO/mRNA_UTR_PPO_TRL.py \
    --model_name_or_path ckpt/pretrain \
    --reward_model_path ckpt/reward_model/checkpoint-383000 \
    --dataset_name data/utr_prompts.jsonl \
    --output_dir ckpt/utr_ppo \
    --total_episodes 100000 \
    --kl_coef 0.02 \
    --temperature 1.1
```

Rewards are computed by the pre-trained reward model; a KL penalty against the reference model prevents reward hacking.

### 5. CDS Codon Optimization via PPO (Stable-Baselines3)

Optimize codon usage in a CDS sequence to maximize a composite reward (MFE + CAI):

```bash
python mRNA_RL/CDS_RL/mRNA_CDS_RL_SB3.py
```

The environment models codon selection as a sequential decision problem; the actor uses the pre-trained LM logits masked to valid codons for the current amino acid.

---

## Model Architecture

`mRNA_LMForCausalLM` is a decoder-only Transformer with:

- Rotary positional embeddings (RoPE)
- Pre-norm layer normalization
- Configurable depth / width (`n_layer`, `embed_dim`, `n_head`)
- Separate embedding and LM-head vocabulary sizes (`vocab_size_emb`, `vocab_size_lm_head`)
- Fully compatible with HuggingFace `generate()` and `Trainer`

Default config (50M parameter scale): `embed_dim=1024`, `n_layer=6`, `n_head=16`, `n_positions=4096`.

---

## Reward Signals

| Pipeline | Reward |
|----------|--------|
| UTR PPO | Predicted translation efficiency (reward model) |
| CDS PPO (SB3) | Weighted MFE + CAI (ViennaRNA + codon table) |
