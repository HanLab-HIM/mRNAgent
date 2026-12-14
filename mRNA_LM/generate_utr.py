# generate_utr.py — UTR generation from parsed CSV (protein + CDS)
"""
Generate UTR sequences from a parsed mRNA CSV file.

Input CSV columns (as produced by sampled_eval_data/parse_sequences.py):
  For 3'UTR:  species, protein, cds, utr3
  For 5'UTR:  species, protein, utr5, cds

Usage:
  python generate_utr.py \\
      checkpoint=/path/to/ckpt \\
      input=parsed_utr3.csv \\
      output=generated_utr3.csv \\
      utr_type=3prime
"""
import os
from multiprocessing import Pool

import hydra
import pandas as pd
import torch
from omegaconf import DictConfig
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList, PreTrainedTokenizerFast

from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMForCausalLM
from utils.utils import remove_prefix_utr


# ── UTR constraint processor ────────────────────────────────────────────────────

class UTRConstraintProcessor(LogitsProcessor):
    """Restrict decoding to UTR-legal tokens only."""
    def __init__(self, tokenizer):
        allowed = ["U_A", "U_C", "U_T", "U_G",
                   "<|pad|>", "<|eos|>", "</extend_5prime>", "</extend_3prime>"]
        self.allowed_ids = {tok: tokenizer.convert_tokens_to_ids(tok) for tok in allowed}

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        mask = torch.full_like(scores, float("-inf"))
        for b in range(input_ids.shape[0]):
            seq = input_ids[b].tolist()
            if self.allowed_ids["</extend_5prime>"] in seq:
                ok = [v for k, v in self.allowed_ids.items() if k != "</extend_3prime>"]
            elif self.allowed_ids["</extend_3prime>"] in seq:
                ok = [v for k, v in self.allowed_ids.items() if k != "</extend_5prime>"]
            else:
                ok = list(self.allowed_ids.values())
            mask[b, ok] = 0
        return scores + mask


# ── Prompt construction ─────────────────────────────────────────────────────────

def build_prompt(protein: str, cds: str, species: str, utr_type: str,
                 tokenizer) -> tuple[list[int], str]:
    """
    Build tokenized prompt from raw protein + CDS sequences.

    3'UTR:  CDS is kept forward:               ... <extend_3prime> C_ATG ... C_TGA
    5'UTR:  CDS is reverse-complemented:       ... <extend_5prime> C_CAT ... C_TAA (rc of CDS)
    """
    protein_tokens = " ".join(f"A_{aa}" for aa in protein if aa.isalpha())

    cds_seq = cds.upper()[::-1] if utr_type == "5prime" else cds.upper()
    cds_tokens = " ".join(
        f"C_{cds_seq[i:i+3]}" for i in range(0, len(cds_seq) - 2, 3)
    )

    tag = "<extend_5prime>" if utr_type == "5prime" else "<extend_3prime>"
    prompt_text = (
        f"<species> S_{species.upper()} </species> | "
        f"<protein> {protein_tokens} </protein> | "
        f"{tag} {cds_tokens}"
    )
    # This tokenizer is space-separated, NOT BPE — use convert_tokens_to_ids
    token_ids = tokenizer.convert_tokens_to_ids(prompt_text.split())
    return token_ids, prompt_text


# ── Response parsing ────────────────────────────────────────────────────────────

def parse_response(response: str, utr_type: str) -> str:
    """Extract UTR nucleotide sequence from model response."""
    end_tag = "</extend_3prime>" if utr_type == "3prime" else "</extend_5prime>"
    bases = []
    for tok in response.split():
        if tok in (end_tag, "<|eos|>"):
            break
        if tok.startswith("U_"):
            bases.append(tok[2:])
    seq = "".join(bases)
    # 5'UTR tokens were generated in reverse order; reverse back to forward
    return seq[::-1] if utr_type == "5prime" else seq


# ── Multi-GPU worker ────────────────────────────────────────────────────────────

def _worker(args):
    gpu_id, rows, checkpoint, utr_type, temperatures, max_new_tokens, batch_size, output_file = args

    device = torch.device(f"cuda:{gpu_id}")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(checkpoint)
    model = mRNA_LMForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).to(device)
    model.eval()
    model = torch.compile(model, mode="reduce-overhead")

    logits_proc = LogitsProcessorList([UTRConstraintProcessor(tokenizer)])
    utr_col = "utr3" if utr_type == "3prime" else "utr5"
    tmp = f"{output_file}.gpu{gpu_id}.tmp"

    # Pre-build all prompts once
    prompts = []
    for row in rows:
        ids, text = build_prompt(row["protein"], row["cds"], row["species"], utr_type, tokenizer)
        prompts.append({"idx": row["idx"], "ids": ids, "text": text})

    results = []
    with torch.no_grad():
        for temp in temperatures:
            for start in tqdm(range(0, len(prompts), batch_size),
                              desc=f"GPU {gpu_id} T={temp}", position=gpu_id):
                batch = prompts[start: start + batch_size]
                max_len = max(len(p["ids"]) for p in batch)

                # Left-pad
                padded = [
                    [tokenizer.pad_token_id] * (max_len - len(p["ids"])) + p["ids"]
                    for p in batch
                ]
                inp = torch.tensor(padded, device=device)
                attn = (inp != tokenizer.pad_token_id).long()

                out = model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temp,
                    top_k=10,
                    top_p=1.0,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                    logits_processor=logits_proc,
                )

                for i, p in enumerate(batch):
                    gen_toks = tokenizer.convert_ids_to_tokens(out[i])[max_len:]
                    response = " ".join(gen_toks)
                    utr = parse_response(response, utr_type)
                    results.append({
                        "idx": p["idx"],
                        "temperature": temp,
                        "prompt": p["text"],
                        "response": response,
                        utr_col: utr,
                    })

                # Incremental save
                pd.DataFrame(results).to_csv(
                    tmp, mode="a", header=not os.path.exists(tmp), index=False
                )
                results = []

    if results:
        pd.DataFrame(results).to_csv(
            tmp, mode="a", header=not os.path.exists(tmp), index=False
        )
    return tmp


# ── Main ────────────────────────────────────────────────────────────────────────

def generate_utr(
    checkpoint: str,
    input_file: str,
    output_file: str,
    utr_type: str = "3prime",
    temperatures: list[float] = None,
    max_new_tokens: int = 1024,
    num_gpus: int = 7,
    batch_size: int = 8,
) -> None:
    """
    Generate UTR sequences from a parsed mRNA CSV file.

    The CSV must have columns:  species, protein, cds
    (plus utr3 or utr5 columns which are ignored during generation).
    """
    if temperatures is None:
        temperatures = [1.0]

    df = pd.read_csv(input_file)
    for col in ("species", "protein", "cds"):
        if col not in df.columns:
            raise ValueError(f"Input CSV missing required column: '{col}'")

    # Validate stop codons
    STOPS = {"TAA", "TAG", "TGA"}
    no_stop = df["cds"].apply(
        lambda s: not any(s.upper()[i:i+3] in STOPS for i in range(0, len(s) - 2, 3))
    )
    if no_stop.any():
        print(f"WARNING: {no_stop.sum()} CDS sequences have no stop codon — "
              f"generation may produce empty UTRs.")

    rows = [{"idx": i, **r} for i, r in enumerate(df[["species", "protein", "cds"]].to_dict("records"))]
    print(f"Loaded {len(rows)} sequences from {input_file}")
    print(f"utr_type={utr_type} | GPUs={num_gpus} | batch_size={batch_size}")
    print(f"temperatures={temperatures} | max_new_tokens={max_new_tokens}")

    chunk = (len(rows) + num_gpus - 1) // num_gpus
    tasks = [
        (gpu_id,
         rows[gpu_id * chunk: min((gpu_id + 1) * chunk, len(rows))],
         checkpoint, utr_type, temperatures, max_new_tokens, batch_size, output_file)
        for gpu_id in range(num_gpus)
        if gpu_id * chunk < len(rows)
    ]

    with Pool(processes=num_gpus) as pool:
        tmp_files = pool.map(_worker, tasks)

    all_dfs = []
    for f in tmp_files:
        if f and os.path.exists(f):
            all_dfs.append(pd.read_csv(f))
            os.remove(f)

    if all_dfs:
        out = pd.concat(all_dfs, ignore_index=True).sort_values("idx")
        out.to_csv(output_file, index=False)
        expected = len(rows) * len(temperatures)
        print(f"\nSaved {len(out)} rows → {output_file}")
        print(f"  {len(rows)} sequences × {len(temperatures)} temperatures = {expected} expected, {len(out)} actual")
    else:
        print("ERROR: No results generated!")


@hydra.main(config_path="conf/generate", config_name="utr", version_base=None)
def main(cfg: DictConfig) -> None:
    generate_utr(
        checkpoint=cfg.checkpoint,
        input_file=cfg.input,
        output_file=cfg.output,
        utr_type=cfg.utr_type,
        temperatures=list(cfg.temperatures),
        max_new_tokens=cfg.get("max_new_tokens", 1024),
        num_gpus=cfg.get("num_gpus", 7),
        batch_size=cfg.get("batch_size", 8),
    )


if __name__ == "__main__":
    main()
