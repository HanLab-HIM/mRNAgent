"""
cds_utils.py
============
Shared codon/token utilities used by both training (mRNA_CDS_RL_SB3.py)
and generation (cds_gen.py).

Public API
----------
build_AA_to_codons(tokenizer)       -> dict[str, list[int]]
build_codon_vocab(tokenizer)        -> (token_ids, tokens, id2codon, codon2id)
CDSConstraintProcessor              -> LogitsProcessor subclass
tokens_to_cds(tokens)              -> str
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
from Bio.Data import CodonTable
from transformers import LogitsProcessor, PreTrainedTokenizerFast


# ---------------------------------------------------------------------------
# Codon constants
# ---------------------------------------------------------------------------

BASES: List[str] = ["A", "T", "C", "G"]
CODONS: List[str] = ["".join(p) for p in itertools.product(BASES, repeat=3)]


# ---------------------------------------------------------------------------
# AA → allowed codon token-id mapping
# ---------------------------------------------------------------------------

def build_AA_to_codons(
    tokenizer: PreTrainedTokenizerFast,
    table_name: str = "Standard",
) -> Dict[str, List[int]]:
    """
    Return a dict mapping each amino-acid (single letter) to the list of
    token IDs in the tokenizer that correspond to its synonymous codons.
    The stop codon is stored under key '*'.
    """
    table = CodonTable.unambiguous_dna_by_name[table_name]

    aa_to_codons: Dict[str, List[str]] = defaultdict(list)
    for codon, aa in table.forward_table.items():
        aa_to_codons[aa].append(codon)

    AA_to_tokenids: Dict[str, List[int]] = {}
    for aa, codons in aa_to_codons.items():
        ids = [tokenizer.convert_tokens_to_ids("C_" + c) for c in codons]
        AA_to_tokenids[aa] = [x for x in ids if x is not None]

    stop_ids = [tokenizer.convert_tokens_to_ids("C_" + c) for c in table.stop_codons]
    AA_to_tokenids["*"] = [x for x in stop_ids if x is not None]
    return AA_to_tokenids


# ---------------------------------------------------------------------------
# Codon vocabulary (sorted by token id, used by the RL policy action space)
# ---------------------------------------------------------------------------

def build_codon_vocab(
    tokenizer: PreTrainedTokenizerFast,
) -> Tuple[List[int], List[str], Dict[int, str], Dict[str, int]]:
    """
    Build a sorted codon vocabulary aligned to the tokenizer.

    Returns
    -------
    codon_token_ids : list[int]   — sorted token ids for all 64 codons
    codon_tokens    : list[str]   — corresponding 'C_XXX' token strings
    id2codon        : dict        — token_id  → bare codon string (e.g. 'ATG')
    codon2id        : dict        — bare codon → token_id
    """
    tokens = [f"C_{codon}" for codon in CODONS]
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    sorted_pairs = sorted(zip(token_ids, tokens), key=lambda x: x[0])
    token_ids, tokens = zip(*sorted_pairs)
    codon_token_ids = list(token_ids)
    codon_tokens = list(tokens)
    id2codon = {tid: tok.replace("C_", "") for tid, tok in zip(codon_token_ids, codon_tokens)}
    codon2id = {tok.replace("C_", ""): tid for tid, tok in zip(codon_token_ids, codon_tokens)}
    return codon_token_ids, codon_tokens, id2codon, codon2id


# ---------------------------------------------------------------------------
# Logits processor: constrain generation to synonymous codons
# ---------------------------------------------------------------------------

class CDSConstraintProcessor(LogitsProcessor):
    """
    At each generation step, mask out all codon tokens that are not
    synonymous with the next amino acid in *aa_seq*.  Forces an EOS token
    after the last codon.
    """

    def __init__(self, aa_seq: str, tokenizer: PreTrainedTokenizerFast) -> None:
        self.aa_seq = aa_seq
        self.AA_to_codons = build_AA_to_codons(tokenizer)
        self.tokenizer = tokenizer

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        # Number of CDS tokens already generated (prompt length is fixed)
        current_pos = input_ids.shape[1] - len(self.aa_seq) - 7

        if current_pos < len(self.aa_seq):
            aa = self.aa_seq[current_pos]
            allowed = self.AA_to_codons[aa]
            mask = torch.full_like(scores, float("-inf"))
            mask[:, allowed] = 0
            scores = scores + mask

        elif current_pos == len(self.aa_seq):
            eos_id = self.tokenizer.eos_token_id
            mask = torch.full_like(scores, float("-inf"))
            mask[:, eos_id] = 0
            scores = mask

        return scores


# ---------------------------------------------------------------------------
# Token → CDS string conversion
# ---------------------------------------------------------------------------

def tokens_to_cds(tokens: List[str]) -> str:
    """Strip the 'C_' prefix from codon tokens and concatenate."""
    return "".join(t[2:] if t.startswith("C_") else t for t in tokens)
