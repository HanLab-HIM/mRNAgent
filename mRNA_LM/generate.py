import argparse
from collections import defaultdict

import torch
from Bio.Data import CodonTable
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList, PreTrainedTokenizerFast

from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMForCausalLM
from utils.utils import prefix_amino_acid, remove_prefix_cds


def build_aa_to_codons(tokenizer, table_name: str = "Standard") -> dict:
    table = CodonTable.unambiguous_dna_by_name[table_name]

    aa_to_codons: dict[str, list[int]] = defaultdict(list)
    for codon, aa in table.forward_table.items():
        tok_id = tokenizer.convert_tokens_to_ids("C_" + codon)
        if tok_id:
            aa_to_codons[aa].append(tok_id)

    stop_ids = [
        tokenizer.convert_tokens_to_ids("C_" + codon)
        for codon in table.stop_codons
    ]
    aa_to_codons["*"] = [x for x in stop_ids if x]
    return dict(aa_to_codons)


class CDSConstraintProcessor(LogitsProcessor):
    """Forces decoding to follow a given amino-acid sequence codon-by-codon."""

    def __init__(self, aa_seq: str, tokenizer):
        self.aa_seq = aa_seq
        self.aa_to_codons = build_aa_to_codons(tokenizer)
        self.eos_token_id = tokenizer.eos_token_id
        # number of prefix tokens before the CDS region begins
        self._prefix_offset = len(aa_seq) + 7

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        current_pos = input_ids.shape[1] - self._prefix_offset

        if current_pos < len(self.aa_seq):
            aa = self.aa_seq[current_pos]
            allowed = self.aa_to_codons[aa]
        elif current_pos == len(self.aa_seq):
            allowed = [self.eos_token_id]
        else:
            return scores

        mask = torch.full_like(scores, float("-inf"))
        mask[:, allowed] = 0
        return scores + mask


def build_prompt(protein: str, tokenizer, device: torch.device) -> torch.Tensor:
    aa_tokens = " ".join(prefix_amino_acid(protein[:-1]))  # strip stop codon
    prompt_text = f"<species> S_HUMAN </species> | <protein> {aa_tokens} </protein> | <generate_CDS>"
    token_ids = tokenizer.convert_tokens_to_ids(prompt_text.split())
    return torch.tensor(token_ids, device=device).unsqueeze(0)


def generate(
    checkpoint: str,
    protein: str,
    out_path: str,
    total: int = 100,
    batch_size: int = 8,
    max_length: int = 1000,
    temperature: float = 1.0,
    top_k: int = 3,
    device: str = "cuda",
) -> None:
    dev = torch.device(device)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(checkpoint)
    model = mRNA_LMForCausalLM.from_pretrained(checkpoint).to(dev)
    model.eval()

    prompt_ids = build_prompt(protein, tokenizer, dev)
    logits_processors = LogitsProcessorList([CDSConstraintProcessor(protein, tokenizer)])

    num_batches = (total + batch_size - 1) // batch_size

    with open(out_path, "a", encoding="utf-8") as fout, torch.no_grad():
        for _ in tqdm(range(num_batches), desc="Generating"):
            gen_ids = model.generate(
                input_ids=prompt_ids,
                max_length=max_length,
                do_sample=True,
                temperature=temperature,
                top_k=top_k,
                top_p=1.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                logits_processor=logits_processors,
                num_return_sequences=batch_size,
            )
            prompt_len = prompt_ids.shape[1]
            for seq in gen_ids:
                toks = tokenizer.convert_ids_to_tokens(seq)[prompt_len:]
                cds = remove_prefix_cds(toks[:-1])  # drop EOS
                fout.write(cds + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="mRNA CDS batch generation")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--protein", required=True, help="Amino-acid sequence (including stop '*')")
    parser.add_argument("--out", default="generated_seqs.csv", help="Output file path")
    parser.add_argument("--total", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate(
        checkpoint=args.checkpoint,
        protein=args.protein,
        out_path=args.out,
        total=args.total,
        batch_size=args.batch_size,
        max_length=args.max_length,
        temperature=args.temperature,
        top_k=args.top_k,
        device=args.device,
    )
