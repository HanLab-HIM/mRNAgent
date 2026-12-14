"""
cds_gen.py
==========
CDS generation entry point — MultiHead PPO checkpoint version.

Loads a `.pt` checkpoint produced by mRNA_CDS_RL_MultiHead_fast.py (or
finetune_cds_fast.py), runs autoregressive codon-by-codon generation with
synonymous-codon constraints, scores each sequence (MFE, CAI, naturalness),
and writes results to CSV + a UTR-prompt JSONL for Stage 3 (UTR PPO).

Architecture note
-----------------
The policy (LMActorMultiHeadPolicy) wraps the LM backbone.  For generation
we only need the backbone directly:

    policy.lm_model.generate(...)

The prompt format matches training exactly:
    <species> S_HUMAN </species> | <protein> A_M A_S ... </protein> | <generate_CDS> C_ATG

ATG (the start codon) is already part of the prompt, so the constraint
processor begins constraining from the *second* amino acid onward.

Usage
-----
  python -m mRNA_RL.CDS_RL.scripts.cds_gen
  python -m mRNA_RL.CDS_RL.scripts.cds_gen gen.total_generate=500
  python -m mRNA_RL.CDS_RL.scripts.cds_gen model.rl_checkpoint_path=/path/to/multihead_ppo_step500000.pt
  python -m mRNA_RL.CDS_RL.scripts.cds_gen gen.temperature=0.8 gen.top_k=20
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from typing import List

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList, PreTrainedTokenizerFast

# ---------------------------------------------------------------------------
# Project path setup — must happen before local imports
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("HF_HOME", "/root/autodl-tmp/huggingface_cache/")

from mRNA_RL.CDS_RL.core.reward import CodonAdaptationIndex, compute_mfe, compute_naturalness, HUMAN_CODON_FREQ, CODON_SPACE
from mRNA_RL.CDS_RL.core.checkpoint import _load_agent_state_compat
from mRNA_RL.CDS_RL.core.cds_utils import build_AA_to_codons, tokens_to_cds
from utils.utils import prefix_amino_acid, prefix_cds, prefix_utr  # type: ignore[import]


# ---------------------------------------------------------------------------
# Codon constraint logits processor — aligned with training prompt format
# ---------------------------------------------------------------------------

class CDSConstraintProcessor(LogitsProcessor):
    """Constrain each generation step to synonymous codons for the target protein.

    The prompt ends with ``<generate_CDS> C_ATG``, so ATG (the Met start
    codon) is already provided.  The processor therefore starts constraining
    from the *second* amino acid (index 1) of the protein sequence.

    Parameters
    ----------
    protein      : full amino-acid sequence including the stop codon ('*').
    tokenizer    : the same tokenizer used during training.
    prompt_len   : number of tokens in the full prompt (including C_ATG).
    """

    def __init__(
        self,
        protein: str,
        tokenizer: PreTrainedTokenizerFast,
        prompt_len: int,
    ) -> None:
        self.protein = protein
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.aa_to_token_ids = build_AA_to_codons(tokenizer)
        # All valid codon token ids (union of every amino acid's allowed set)
        all_codon_ids: list[int] = []
        for ids in self.aa_to_token_ids.values():
            all_codon_ids.extend(ids)
        self.all_codon_ids = list(set(all_codon_ids))

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        # How many codon tokens have been generated so far.
        # prompt already contains C_ATG (the first codon / aa index 0),
        # so generated codons start at aa index 1.
        n_generated = input_ids.shape[1] - self.prompt_len   # 0-based count of new tokens
        aa_idx = n_generated + 1   # +1 because prompt already covers aa[0] = M

        if aa_idx < len(self.protein):
            aa = self.protein[aa_idx]
            allowed = self.aa_to_token_ids.get(aa, self.all_codon_ids)
            mask = torch.full_like(scores, float("-inf"))
            for tid in allowed:
                mask[:, tid] = 0.0
            return scores + mask

        # Past last amino acid → force EOS
        eos_id = self.tokenizer.eos_token_id
        mask = torch.full_like(scores, float("-inf"))
        mask[:, eos_id] = 0.0
        return mask


# ---------------------------------------------------------------------------
# UTR prompt builder (generation-only helper)
# ---------------------------------------------------------------------------

KOZAK_MOTIF = "GCCACC"


def _build_utr_prompts(
    cds_list: List[str],
    protein: str,
    species: str,
    jsonl_path: Path,
) -> None:
    """Convert generated CDS sequences into UTR-prompt JSONL format.

    For each CDS two records are written:
      - extend_3prime : <extend_3prime> C_ATG C_GCA ...           (forward CDS)
      - extend_5prime : <extend_5prime> C_GAT C_CGC ... U_C U_C   (reversed CDS + reversed Kozak)
    """
    display_protein = protein[:-1] if protein.endswith("*") else protein
    A_protein = " ".join(prefix_amino_acid(display_protein))
    kozak_utr5_tokens = prefix_utr(KOZAK_MOTIF[::-1])   # reversed Kozak for 5′ extension

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    sample_id = 0

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for cds in cds_list:
            prefix_cds_fwd = " ".join(prefix_cds(cds))
            prefix_cds_rev = " ".join(prefix_cds(cds[::-1]))

            # --- UTR3 ---
            utr3_prompt = (
                f"<species> {species} </species> | "
                f"<protein> {A_protein} </protein> | "
                f"<extend_3prime> {prefix_cds_fwd}"
            )
            json.dump(
                {"id": sample_id, "task": "extend_3prime", "prompt": utr3_prompt},
                f, ensure_ascii=False,
            )
            f.write("\n")
            sample_id += 1

            # --- UTR5 ---
            utr5_prompt = (
                f"<species> {species} </species> | "
                f"<protein> {A_protein} </protein> | "
                f"<extend_5prime> {prefix_cds_rev} {' '.join(kozak_utr5_tokens)}"
            )
            json.dump(
                {"id": sample_id, "task": "extend_5prime", "prompt": utr5_prompt},
                f, ensure_ascii=False,
            )
            f.write("\n")
            sample_id += 1

    print(f"[CDS Gen] Wrote {sample_id} UTR prompts ({len(cds_list)} CDS × 2) → {jsonl_path}")


# ---------------------------------------------------------------------------
# Hydra entry point
# ---------------------------------------------------------------------------

@hydra.main(
    config_path=str(Path(__file__).resolve().parents[2] / "conf" / "cds_ppo"),
    config_name="gen_config",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMForCausalLM  # type: ignore[import]
    from mRNA_RL.CDS_RL.core.policy import LMActorMultiHeadPolicyFast as LMActorMultiHeadPolicy
    K = 3  # naturalness, cai, mfe value heads; keep generation independent of training deps.

    print(OmegaConf.to_yaml(cfg))
    torch.manual_seed(int(cfg.get("seed", 42)))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.get("seed", 42)))

    device  = cfg.model.device
    protein = cfg.protein.sequence
    species = cfg.protein.species

    # -----------------------------------------------------------------------
    # Load base LM + tokenizer (same path used during training)
    # -----------------------------------------------------------------------
    print(f"[CDS Gen] Loading base LM: {cfg.model.checkpoint_path}")
    TOKENIZER: PreTrainedTokenizerFast = PreTrainedTokenizerFast.from_pretrained(
        cfg.model.checkpoint_path
    )

    _dtype_str = cfg.model.get("dtype", "float32")
    _dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    _model_dtype = _dtype_map.get(_dtype_str, torch.float32)

    LM_MODEL = mRNA_LMForCausalLM.from_pretrained(
        cfg.model.checkpoint_path,
        torch_dtype=_model_dtype,
    ).to(device)
    LM_MODEL.eval()

    # -----------------------------------------------------------------------
    # Naturalness scorer — deepcopy BEFORE policy construction.
    # LMActorMultiHeadPolicy stores LM_MODEL by reference; load_state_dict()
    # below will overwrite its weights in-place.  We must snapshot the
    # original pretrained weights now, matching RewardPipeline which does:
    #   self.score_model = copy.deepcopy(score_model); self.score_model.half()
    # -----------------------------------------------------------------------
    score_model = copy.deepcopy(LM_MODEL)
    score_model.half().eval()   # fp16, frozen — matches training pipeline

    # -----------------------------------------------------------------------
    # Build prompt — must match training exactly
    # -----------------------------------------------------------------------
    display_protein = protein[:-1] if protein.endswith("*") else protein
    A_protein = " ".join(prefix_amino_acid(display_protein))
    prompt = (
        f"<species> {species} </species> | "
        f"<protein> {A_protein} </protein> | "
        f"<generate_CDS> C_ATG"
    )
    prompt_ids = TOKENIZER.convert_tokens_to_ids(prompt.split())
    prompt_len = len(prompt_ids)

    # -----------------------------------------------------------------------
    # Build policy and load RL checkpoint
    # -----------------------------------------------------------------------
    rl_ckpt_path = cfg.model.rl_checkpoint_path
    print(f"[CDS Gen] Loading RL checkpoint: {rl_ckpt_path}")

    policy = LMActorMultiHeadPolicy(
        lm_model=LM_MODEL,
        tokenizer=TOKENIZER,
        protein=protein,
        prompt=prompt,
        k=K,
        hidden_dim=LM_MODEL.config.embed_dim,
        device=device,
    ).to(device)

    ckpt = torch.load(rl_ckpt_path, map_location=device)
    _load_agent_state_compat(policy, ckpt["agent"])
    print(f"[CDS Gen] Checkpoint loaded (training step = {ckpt.get('step', '?')})")
    policy.eval()

    # RL-finetuned backbone for generation
    lm_model = policy.lm_model

    cai_scorer = CodonAdaptationIndex(HUMAN_CODON_FREQ, CODON_SPACE)

    # -----------------------------------------------------------------------
    # Logits processor — codon constraints aligned with training prompt format
    # -----------------------------------------------------------------------
    logits_processors = LogitsProcessorList([
        CDSConstraintProcessor(protein, TOKENIZER, prompt_len)
    ])

    # -----------------------------------------------------------------------
    # Generation loop
    # -----------------------------------------------------------------------
    total_generate = cfg.gen.total_generate
    batch_size     = cfg.gen.batch_size

    # max_new_tokens: one codon per amino acid in protein (including stop '*'),
    # minus 1 because C_ATG (Met) is already in the prompt.
    max_new_tokens = len(protein) - 1

    out_path = Path(cfg.paths.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    atg_id = TOKENIZER.convert_tokens_to_ids("C_ATG")
    prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long).unsqueeze(0).to(device)
    generated_cds: List[str] = []

    max_iters = total_generate * 10  # guard against infinite loop if cds is always empty
    n_iters = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        fout.write("sequence,mfe,cai,naturalness\n")
        with torch.no_grad():
            pbar = tqdm(total=total_generate, desc="Generating CDS")
            while len(generated_cds) < total_generate and n_iters < max_iters:
                n_iters += 1
                # Expand prompt to batch dimension (contiguous copy required by generate)
                batch_prompt = prompt_tensor.expand(batch_size, -1).contiguous()

                gen_ids = lm_model.generate(
                    input_ids=batch_prompt,
                    max_new_tokens=max_new_tokens,
                    do_sample=cfg.gen.do_sample,
                    temperature=cfg.gen.temperature,
                    top_k=cfg.gen.top_k,
                    top_p=cfg.gen.top_p,
                    pad_token_id=TOKENIZER.pad_token_id,
                    eos_token_id=TOKENIZER.eos_token_id,
                    logits_processor=logits_processors,
                )
                # gen_ids: (batch_size, prompt_len + new_tokens)
                for seq_ids in gen_ids:
                    if len(generated_cds) >= total_generate:
                        break

                    # Strip prompt; keep only newly generated codon tokens (no ATG)
                    new_token_ids = seq_ids[prompt_len:].tolist()
                    if TOKENIZER.eos_token_id in new_token_ids:
                        new_token_ids = new_token_ids[:new_token_ids.index(TOKENIZER.eos_token_id)]

                    # Full CDS for string reconstruction: ATG (from prompt) + rest
                    full_cds_ids = [atg_id] + new_token_ids
                    cds = tokens_to_cds(TOKENIZER.convert_ids_to_tokens(full_cds_ids))

                    if not cds:
                        continue

                    _, mfe = compute_mfe(cds)
                    cai = cai_scorer.calculate(cds) or 0.0

                    # Naturalness: matches RewardPipeline._score_naturalness exactly.
                    # prompt_ids already ends with C_ATG, so cds_ids must NOT include ATG
                    # again — pass new_token_ids only (same split as current_tokens[prompt_len:]).
                    naturalness = compute_naturalness(score_model, prompt_ids, new_token_ids, device)

                    fout.write(f"{cds},{mfe:.4f},{cai:.4f},{naturalness:.6f}\n")
                    generated_cds.append(cds)
                    pbar.update(1)
            pbar.close()
    if len(generated_cds) < total_generate:
        print(f"[CDS Gen] WARNING: only generated {len(generated_cds)}/{total_generate} valid sequences after {max_iters} batches")

    print(f"[CDS Gen] Saved {len(generated_cds)} sequences → {out_path}")

    # -----------------------------------------------------------------------
    # Deduplicate CDS (preserve first-occurrence order) before UTR prompts,
    # otherwise downstream UTR grouping would collapse duplicates into one.
    # -----------------------------------------------------------------------
    unique_cds: List[str] = list(dict.fromkeys(generated_cds))
    n_dup = len(generated_cds) - len(unique_cds)
    if n_dup > 0:
        print(f"[CDS Gen] Deduplicated {n_dup} repeated CDS → {len(unique_cds)} unique")

    # -----------------------------------------------------------------------
    # Build UTR prompt JSONL for Stage 3
    # -----------------------------------------------------------------------
    _build_utr_prompts(unique_cds, protein, species, Path(cfg.paths.utr_prompt_jsonl))


if __name__ == "__main__":
    main()
