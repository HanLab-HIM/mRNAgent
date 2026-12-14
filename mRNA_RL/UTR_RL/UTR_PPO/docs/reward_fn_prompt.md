# mRNA UTR Reward Function — Agent Prompt Template

Use this prompt to ask an LLM/Agent to write a custom `extend_pair_penalty`
reward function. The generated file can then be passed to training via
`--reward_fn_path <path>`.

---

## System message (for LLM)

You are an expert in mRNA molecular biology and reinforcement learning reward
design. Your task is to write a Python reward-shaping function for an RL agent
that generates mRNA 5' UTR or 3' UTR sequences.

---

## User prompt template

```
Write a Python file that implements the following function:

    def extend_pair_penalty(
        seqs: list[str],
        utr5_target_len: int = 40,
        utr3_target_len: int = 80,
        device=None,
    ) -> torch.Tensor:

INPUT FORMAT
------------
Each element of `seqs` is a space-separated token string. Two formats exist:

  5' UTR extension:
    <extend_5prime> [CDS tokens C_X...] [boundary token U_X] [UTR5 tokens U_X...] </extend_5prime>

  3' UTR extension:
    <extend_3prime> [CDS tokens C_X...] [boundary token U_X] [UTR3 tokens U_X...] </extend_3prime>

- CDS tokens start with "C_" (e.g. "C_A", "C_T")
- UTR tokens start with "U_" (e.g. "U_A", "U_G")
- The first "U_" token after the open tag is the CDS/UTR boundary marker itself
  (not part of the UTR sequence). UTR tokens start AFTER it.
- For 5' UTR: the UTR sequence reads 3'→5' in token order
  (reverse the list to get the biological 5'→3' sequence).
- For 3' UTR: tokens are already in 5'→3' order.

To get the nucleotide string from a token list, strip the two-character prefix:
    utr5_nt = "".join(t[2:] for t in utr5_tokens)[::-1]  # reverse for 5' UTR
    utr3_nt = "".join(t[2:] for t in utr3_tokens)        # forward for 3' UTR

REQUIRED IMPORTS
----------------
import re
import torch
import RNA   # ViennaRNA Python bindings

RETURN VALUE
------------
torch.Tensor of shape (len(seqs),), dtype=torch.float32, on `device`.
- 0.0 for a valid sequence with no violations.
- Negative values for rule violations (each rule typically subtracts 1.0).
- -8.0 (or lower) for sequences with invalid tag structure.

STRUCTURAL VALIDITY CHECK
--------------------------
A sequence is structurally valid if it contains EXACTLY one open+close tag pair
(either 5' OR 3'), in the correct order, with no tags from the other type.
Invalid sequences must receive -8.0 immediately.

EXPERT RULES TO IMPLEMENT
--------------------------
[FILL IN YOUR DESIRED RULES HERE]

Examples of rules you might specify:
- 5' UTR length should be between 30 and 80 nt; target {utr5_target_len} nt
- No upstream ATG (uORF) in the 5' UTR
- GC content between 35% and 60%
- The 5' UTR + first 20 nt of CDS should fold with MFE between -50 and -5 kcal/mol
- The first 10 nt of the 5' UTR should be single-stranded (no brackets in dot-bracket)
- The ±10 nt window around the AUG start codon should be unstructured
- No homopolymer runs ≥ 8 nt (AAAAAAAA, TTTTTTTT, etc.)
- 3' UTR length between 60 and 150 nt; target {utr3_target_len} nt
- No homopolymer runs in 3' UTR
- 3' UTR GC content between 35% and 60%
- [YOUR ADDITIONAL RULES]

OUTPUT FILE REQUIREMENTS
-------------------------
- The file must be importable standalone (no relative imports).
- It must define `extend_pair_penalty` with exactly the signature above.
- Include brief inline comments explaining each rule.
- Do NOT import from `utr_reward_fn` or any project-local module except
  standard library, torch, RNA, and re.
```

---

## Usage after generation

Save the LLM output to a file, e.g. `my_reward_fn.py`, then run training:

```bash
python mRNA_UTR_PPO_TRL.py \
    --reward_fn_path /path/to/my_reward_fn.py \
    ... (other PPO args)
```

The training script will print:
```
[utr_reward_fn] Loaded custom reward function from: /path/to/my_reward_fn.py
```

If `--reward_fn_path` is omitted, the built-in expert rules in
`utr_reward_fn.py` are used.

---

## Iterative improvement loop (Agent workflow)

1. Agent generates initial `reward_fn_v1.py` based on literature / user spec.
2. Train for N steps; collect metrics (`objective/scores`, `format/extend_valid_rate`).
3. Feed metrics back to Agent: "The mean score is X, GC violations are Y%...
   revise the reward function to address this."
4. Agent produces `reward_fn_v2.py`.
5. Repeat.
