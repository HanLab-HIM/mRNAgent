"""
utr_reward_fn.py
================
Expert-rule reward functions for UTR RL training.

Functions
---------
check_extend_pair_valid  — structural validity check (returns 0/1 tensor)
extend_pair_penalty      — expert-rule penalty (returns float tensor)
load_reward_fn           — load a custom reward fn from a file path, falling
                           back to the built-in extend_pair_penalty
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import RNA
import torch


# ---------------------------------------------------------------------------
# Structural validity
# ---------------------------------------------------------------------------

def check_extend_pair_valid(seqs: list[str]) -> torch.Tensor:
    """
    Return a float32 tensor of shape (len(seqs),) where 1.0 means the sequence
    has exactly one valid <extend_5prime>...</extend_5prime> OR
    <extend_3prime>...</extend_3prime> pair (with correct open < close order and
    no mixing of the two tag types), and 0.0 otherwise.
    """
    valids = []
    for seq in seqs:
        c5o = seq.count("<extend_5prime>")
        c5c = seq.count("</extend_5prime>")
        c3o = seq.count("<extend_3prime>")
        c3c = seq.count("</extend_3prime>")

        valid_5 = (
            c5o == 1 and c5c == 1
            and c3o == 0 and c3c == 0
            and seq.find("<extend_5prime>") < seq.find("</extend_5prime>")
        )
        valid_3 = (
            c3o == 1 and c3c == 1
            and c5o == 0 and c5c == 0
            and seq.find("<extend_3prime>") < seq.find("</extend_3prime>")
        )
        valids.append(valid_5 or valid_3)

    return torch.tensor(valids, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Expert-rule penalty
# ---------------------------------------------------------------------------

def extend_pair_penalty(
    seqs: list[str],
    utr5_target_len: int = 40,
    utr3_target_len: int = 80,
    device=None,
) -> torch.Tensor:
    """
    Compute expert-rule penalties for a batch of decoded sequence strings.

    Each string is space-separated token form, e.g.:
      "<species> S_HUMAN </species> | ... <extend_3prime> C_ATG ... U_A U_G ..."

    Returns a float32 tensor of shape (len(seqs),):
      0.0   for a valid sequence with no violations
      <0.0  for each rule violation (typically -1.0 per rule)
      -8.0  for structurally invalid sequences (missing / mismatched tags)
    """
    def _ordered(seq: str, open_tag: str, close_tag: str) -> bool:
        return seq.find(open_tag) < seq.find(close_tag)

    penalties: list[float] = []

    for seq in seqs:
        tokens = seq.split()

        c5o = seq.count("<extend_5prime>")
        c5c = seq.count("</extend_5prime>")
        c3o = seq.count("<extend_3prime>")
        c3c = seq.count("</extend_3prime>")

        valid_5 = (
            c5o == 1 and c5c == 1
            and c3o == 0 and c3c == 0
            and _ordered(seq, "<extend_5prime>", "</extend_5prime>")
        )
        valid_3 = (
            c3o == 1 and c3c == 1
            and c5o == 0 and c5c == 0
            and _ordered(seq, "<extend_3prime>", "</extend_3prime>")
        )

        if not (valid_5 or valid_3):
            penalties.append(-8.0)
            continue

        extra_penalty = 0.0

        if valid_5:
            start_idx = tokens.index("<extend_5prime>")
            # Find first U_ token (CDS/UTR boundary)
            C2U_idx = start_idx
            for i, tok in enumerate(tokens[start_idx + 1:]):
                if tok.startswith("U_"):
                    C2U_idx = i + start_idx
                    break
            end_idx = tokens.index("</extend_5prime>")

            # UTR5 tokens are in 3'→5' order; reverse to get biological sequence
            utr5_tokens = tokens[C2U_idx + 1:end_idx]
            utr5 = "".join(t[2:] for t in utr5_tokens)[::-1]
            cds_tokens = tokens[start_idx + 1:C2U_idx + 1]
            cds = "".join(t[2:] for t in cds_tokens)[::-1]

            L = len(utr5)
            if L == 0:
                penalties.append(-8.0)
                continue

            # Length reward (soft + hard)
            extra_penalty -= 0.05 * abs(L - utr5_target_len)
            if abs(L - utr5_target_len) > 10:
                extra_penalty -= 3.0

            # No upstream AUG (uORF)
            if "ATG" in utr5.upper():
                extra_penalty -= 1.0

            # GC content
            gc = (utr5.upper().count("G") + utr5.upper().count("C")) / L
            if gc < 0.35 or gc > 0.6:
                extra_penalty -= 1.0

            # Secondary structure of UTR5 + first 20 nt of CDS
            fold_seq = (utr5 + cds[:20]).upper().replace("T", "U")
            ss, mfe = RNA.fold(fold_seq)
            if mfe < -50.0 or mfe > -5.0:
                extra_penalty -= 1.0

            # First 10 nt of UTR5 should be unstructured
            if "(" in ss[:10] or ")" in ss[:10]:
                extra_penalty -= 1.0

            # ±10 nt around AUG start codon should be unstructured
            ss_aug = ss[len(utr5) - 10:len(utr5) + 10]
            if "(" in ss_aug or ")" in ss_aug:
                extra_penalty -= 1.0

            # No homopolymer runs ≥ 8 nt
            if re.search(r"(A{8,}|T{8,}|C{8,}|G{8,})", utr5):
                extra_penalty -= 1.0

        if valid_3:
            start_idx = tokens.index("<extend_3prime>")
            C2U_idx = start_idx
            for i, tok in enumerate(tokens[start_idx + 1:]):
                if tok.startswith("U_"):
                    C2U_idx = i + start_idx
                    break
            end_idx = tokens.index("</extend_3prime>")

            utr3_tokens = tokens[C2U_idx + 1:end_idx]
            utr3 = "".join(t[2:] for t in utr3_tokens)

            L = len(utr3)
            if L == 0:
                penalties.append(-8.0)
                continue

            # Length reward (soft + hard)
            extra_penalty -= 0.05 * abs(L - utr3_target_len)
            if abs(L - utr3_target_len) > 20:
                extra_penalty -= 3.0

            # No homopolymer runs ≥ 8 nt
            if re.search(r"(A{8,}|T{8,}|C{8,}|G{8,})", utr3):
                extra_penalty -= 1.0

            # GC content
            gc = (utr3.upper().count("G") + utr3.upper().count("C")) / L
            if gc < 0.35 or gc > 0.6:
                extra_penalty -= 1.0

        penalties.append(extra_penalty)

    return torch.tensor(penalties, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# Dynamic loader
# ---------------------------------------------------------------------------

def load_reward_fn(reward_fn_path: str | None = None):
    """
    Load a custom `extend_pair_penalty` function from *reward_fn_path*.
    Falls back to the built-in function if path is None or not provided.

    The file at reward_fn_path must define:
        def extend_pair_penalty(seqs, utr5_target_len=40, utr3_target_len=80, device=None)
    """
    if reward_fn_path is None:
        return extend_pair_penalty

    path = Path(reward_fn_path)
    spec = importlib.util.spec_from_file_location("custom_reward_fn", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fn = getattr(module, "extend_pair_penalty", None)
    if fn is None:
        raise AttributeError(
            f"[utr_reward_fn] No 'extend_pair_penalty' found in {reward_fn_path}"
        )

    print(f"[utr_reward_fn] Loaded custom reward function from: {reward_fn_path}")
    return fn
