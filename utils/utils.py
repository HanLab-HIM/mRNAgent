from __future__ import annotations
from typing import Dict, List

import torch
import torch.nn.functional as F


CODON_SPACE: Dict[str, str] = {
    'AAA': 'K', 'AAC': 'N', 'AAG': 'K', 'AAT': 'N',
    'ACA': 'T', 'ACC': 'T', 'ACG': 'T', 'ACT': 'T',
    'AGA': 'R', 'AGC': 'S', 'AGG': 'R', 'AGT': 'S',
    'ATA': 'I', 'ATC': 'I', 'ATG': 'M', 'ATT': 'I',
    'CAA': 'Q', 'CAC': 'H', 'CAG': 'Q', 'CAT': 'H',
    'CCA': 'P', 'CCC': 'P', 'CCG': 'P', 'CCT': 'P',
    'CGA': 'R', 'CGC': 'R', 'CGG': 'R', 'CGT': 'R',
    'CTA': 'L', 'CTC': 'L', 'CTG': 'L', 'CTT': 'L',
    'GAA': 'E', 'GAC': 'D', 'GAG': 'E', 'GAT': 'D',
    'GCA': 'A', 'GCC': 'A', 'GCG': 'A', 'GCT': 'A',
    'GGA': 'G', 'GGC': 'G', 'GGG': 'G', 'GGT': 'G',
    'GTA': 'V', 'GTC': 'V', 'GTG': 'V', 'GTT': 'V',
    'TAA': '*', 'TAC': 'Y', 'TAG': '*', 'TAT': 'Y',
    'TCA': 'S', 'TCC': 'S', 'TCG': 'S', 'TCT': 'S',
    'TGA': '*', 'TGC': 'C', 'TGG': 'W', 'TGT': 'C',
    'TTA': 'L', 'TTC': 'F', 'TTG': 'L', 'TTT': 'F',
}


# ---------------------------------------------------------------------------
# Sequence prefix helpers
# ---------------------------------------------------------------------------

def prefix_amino_acid(seq):
    return [f"A_{aa}" for aa in seq]

def prefix_utr(seq):
    return [f"U_{base}" for base in seq]

def prefix_cds(seq):
    return [f"C_{seq[i:i+3]}" for i in range(0, len(seq), 3)]

def remove_prefix_amino_acid(prefixed_seq):
    return "".join([x[2:] if x.startswith("A_") else x for x in prefixed_seq])

def remove_prefix_utr(prefixed_seq):
    return "".join([x[2:] if x.startswith("U_") else x for x in prefixed_seq])

def remove_prefix_cds(prefixed_seq):
    return "".join([x[2:] if x.startswith("C_") else x for x in prefixed_seq])


# ---------------------------------------------------------------------------
# Naturalness scoring
# ---------------------------------------------------------------------------

def compute_naturalness(
    lm_model,
    prompt_ids: List[int],
    cds_token_ids: List[int],
    device: str,
    eps: float = 1e-8,
) -> float:
    """Geometric-mean per-token probability of *cds_token_ids* under the LM.

    The probability is conditioned on the prompt. Mirrors the implementation
    in mRNA_RL/CDS_RL/reward.py for use outside the RL training loop.
    """
    all_ids = list(prompt_ids) + list(cds_token_ids)
    input_ids = torch.tensor(all_ids, dtype=torch.long).unsqueeze(0).to(device)
    prompt_len = len(prompt_ids)

    if len(cds_token_ids) == 0:
        return 0.0

    _model_dtype = next(lm_model.parameters()).dtype
    _model_device = next(lm_model.parameters()).device
    input_ids = input_ids.to(_model_device)
    with torch.no_grad():
        if _model_dtype in (torch.float16, torch.bfloat16):
            with torch.autocast(device_type=_model_device.type, dtype=_model_dtype):
                logits = lm_model(input_ids).logits[0]
        else:
            logits = lm_model(input_ids).logits[0]
    logits = logits.float()

    # logits[i] predicts token[i+1]; score CDS tokens starting at prompt_len
    pred_logits = logits[prompt_len - 2: -1]
    target_ids = input_ids[0, prompt_len - 1:]

    probs = F.softmax(pred_logits, dim=-1)
    target_probs = probs[torch.arange(target_ids.size(0), device=input_ids.device), target_ids]
    log_ll = torch.sum(torch.log(target_probs + eps))
    return float(torch.exp(log_ll / target_ids.size(0)).item())


def score_cds_naturalness(cds_seq: str, model, tokenizer, device: str) -> float:
    """Score a full CDS nucleotide sequence (DNA or RNA) with the mRNA LM.

    Translates the CDS to amino acids, builds the standard human-species
    prompt, then returns the geometric-mean per-token probability.
    """
    dna = cds_seq.upper().replace("U", "T")
    aa_list = []
    for i in range(0, len(dna) - 2, 3):
        codon = dna[i:i + 3]
        aa = CODON_SPACE.get(codon)
        if aa is None or aa == "*":
            break
        aa_list.append(aa)

    aa_prefixed = " ".join(prefix_amino_acid(aa_list))
    prompt_str = (
        f"<species> S_HUMAN </species> | "
        f"<protein> {aa_prefixed} </protein> | <generate_CDS>"
    )
    cds_str = " ".join(prefix_cds(dna))

    # The tokenizer vocab uses single whitespace-delimited tokens; convert_tokens_to_ids
    # is the correct API (encode() uses byte-level BPE which misses these tokens).
    prompt_ids = tokenizer.convert_tokens_to_ids(prompt_str.split())
    cds_token_ids = tokenizer.convert_tokens_to_ids(cds_str.split())

    return compute_naturalness(model, prompt_ids, cds_token_ids, device)
