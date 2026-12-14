"""
mRNA_utr_gen.py
===============
Generation & evaluation script for the RL-trained mRNA UTR policy.

流程
----
1. 读取 cds_gen.py 产出的 prompt JSONL（每条 CDS 对应 extend_3prime 和 extend_5prime 两条 prompt）。
2. 按 CDS 把两条 prompt 聚合在一起。
3. 对每条 CDS 分别用 5′ / 3′ prompt 生成 `pairs_per_cds` 条 UTR5 / UTR3，按 index 配成 N 对。
4. 打分前强制校正 seq_ids 格式：结尾必须是 </extend_Xprime> <|eos|>，否则截断后强制补上。
5. 把 UTR5 + CDS + UTR3 拼成全长 mRNA，计算 CDS 及全长 mRNA 各项指标。
6. 写 CSV：cds_id,pair_id,UTR5,CDS,UTR3,full_mRNA,utr5_reward,utr3_reward,mean_reward,
           cds_cai,cds_mfe,cds_naturalness,cds_structure,full_mRNA_mfe,full_mRNA_structure。

Hydra 配置 → conf/utr_ppo/gen_config.yaml

Usage
-----
  python mRNA_utr_gen.py
  python mRNA_utr_gen.py gen.pairs_per_cds=4 gen.batch_size=8
  python mRNA_utr_gen.py gen.max_cds=20 output.out_path=results.csv
"""
from __future__ import annotations

import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from transformers import LogitsProcessorList, PreTrainedTokenizerFast

# ---------------------------------------------------------------------------
# Project path setup
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "mRNA_RL" / "CDS_RL"))

os.environ.setdefault("HF_HOME", "/root/autodl-tmp/huggingface_cache/")

from utils.utils import remove_prefix_cds, remove_prefix_utr, prefix_cds  # type: ignore[import]
from mRNA_RL.CDS_RL.core.reward import (  # type: ignore[import]
    CodonAdaptationIndex,
    compute_mfe,
    compute_naturalness,
    HUMAN_CODON_FREQ,
    CODON_SPACE,
)
from mRNA_RL.UTR_RL.UTR_PPO.utr_constraints import (
    TASK_3PRIME,
    TASK_5PRIME,
    TaskAwareUTRLogitsProcessor,
    utr_token_ids,
)


# ---------------------------------------------------------------------------
# Logits processor: constrain UTR token generation
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

def _strip_pad(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t != "<|pad|>"]


def _extract_cds_seq_from_prompt(prompt_tokens: list[str], task: str) -> tuple[str, int]:
    """返回 (CDS 的正向 nt 串, extend 标签在 prompt 里的 index)。"""
    if task == "extend_3prime":
        idx = prompt_tokens.index("<extend_3prime>")
        c_tokens = [t for t in prompt_tokens[idx + 1:] if t.startswith("C_")]
        return remove_prefix_cds(c_tokens), idx

    idx = prompt_tokens.index("<extend_5prime>")
    c_tokens_rev: list[str] = []
    for t in prompt_tokens[idx + 1:]:
        if t.startswith("U_"):
            break
        if t.startswith("C_"):
            c_tokens_rev.append(t)
    # nt 串整体反转才是原 CDS
    return remove_prefix_cds(c_tokens_rev)[::-1], idx


def load_and_group_prompts(prompt_path: str) -> "OrderedDict[str, dict]":
    """读取 JSONL，按 CDS 序列聚合两种 prompt。"""
    groups: "OrderedDict[str, dict]" = OrderedDict()
    with open(prompt_path, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            task = entry["task"]
            prompt_text = entry["prompt"]
            tokens = prompt_text.split()

            cds_seq, _ = _extract_cds_seq_from_prompt(tokens, task)

            if cds_seq not in groups:
                groups[cds_seq] = {"extend_3prime": None, "extend_5prime": None}
            groups[cds_seq][task] = prompt_text
    return groups


# ---------------------------------------------------------------------------
# Format enforcement: 打分前强制校正 seq_ids 末尾格式
# ---------------------------------------------------------------------------

def _enforce_closing_format(
    seq_ids: torch.Tensor,
    tokenizer: PreTrainedTokenizerFast,
    close_tag: str,          # "</extend_3prime>" or "</extend_5prime>"
    prompt_len: int,
) -> torch.Tensor:
    """确保 seq_ids 以 <close_tag> <|eos|> 结尾（在生成部分内）。

    策略：
    1. 找生成部分（prompt_len 之后）里最后一个 close_tag token 的位置。
    2. 若存在，截断到该位置（含），追加 eos。
    3. 若不存在（模型未生成 close tag），直接在生成内容末尾追加 close_tag + eos。
    """
    close_id = tokenizer.convert_tokens_to_ids(close_tag)
    eos_id = tokenizer.eos_token_id

    ids = seq_ids.tolist()
    gen_part = ids[prompt_len:]

    # 找最后一个 close_tag
    last_close = None
    for i in range(len(gen_part) - 1, -1, -1):
        if gen_part[i] == close_id:
            last_close = i
            break

    if last_close is not None:
        # 截断到 close_tag，追加 eos
        new_gen = gen_part[: last_close + 1] + [eos_id]
    else:
        # close_tag 完全缺失：去掉结尾多余 eos/pad，补 close_tag + eos
        while gen_part and gen_part[-1] in (eos_id, tokenizer.pad_token_id):
            gen_part.pop()
        new_gen = gen_part + [close_id, eos_id]

    new_ids = ids[:prompt_len] + new_gen
    return torch.tensor(new_ids, dtype=seq_ids.dtype)


# ---------------------------------------------------------------------------
# Decoding helpers（UTR 字符串提取）
# ---------------------------------------------------------------------------

def _decode_utr3_from_gen(gen_tokens: list[str]) -> str:
    """3′ 方向：生成 tokens 按顺序就是 UTR3，去掉 pad/eos 后还原碱基。"""
    cleaned = _strip_pad(gen_tokens)
    while cleaned and cleaned[-1] in ("<|eos|>", "</extend_3prime>"):
        cleaned.pop()
    return remove_prefix_utr(cleaned)


def _decode_utr5_from_gen(prompt_tokens: list[str], gen_tokens: list[str], extend_idx: int) -> str:
    """5′ 方向：prompt 里的反向 Kozak + 新生成的反向 UTR5 tokens，整体翻转回正向。"""
    kozak_tokens: list[str] = []
    first_u_idx: int | None = None
    for k_idx in range(extend_idx + 1, len(prompt_tokens)):
        if prompt_tokens[k_idx].startswith("U_"):
            first_u_idx = k_idx
            break
    if first_u_idx is not None:
        kozak_tokens = [t for t in prompt_tokens[first_u_idx:] if t.startswith("U_")]

    cleaned = _strip_pad(gen_tokens)
    while cleaned and cleaned[-1] in ("<|eos|>", "</extend_5prime>"):
        cleaned.pop()
    gen_u = [t for t in cleaned if t.startswith("U_")]

    full_rev = kozak_tokens + gen_u
    return remove_prefix_utr(list(reversed(full_rev)))


# ---------------------------------------------------------------------------
# Reward scoring（含格式强制校正）
# ---------------------------------------------------------------------------

def _reward_score(
    reward_model,
    tokenizer: PreTrainedTokenizerFast,
    device: str,
    seq_ids: torch.Tensor,
    close_tag: str,
    prompt_len: int,
) -> float:
    if seq_ids.dim() == 1:
        seq_ids = seq_ids.unsqueeze(0)
    attn = (seq_ids != tokenizer.pad_token_id).long()
    out = reward_model(seq_ids.to(device), attention_mask=attn.to(device))
    return out.logits.item()


# ---------------------------------------------------------------------------
# Single-prompt batch generation
# ---------------------------------------------------------------------------

def _generate_n(
    lm_model,
    tokenizer: PreTrainedTokenizerFast,
    prompt_text: str,
    n: int,
    cfg: DictConfig,
    device: str,
) -> tuple[list[torch.Tensor], list[list[str]], list[str], int, bool]:
    """批量生成 n 条样本。返回 (seq_ids_list, gen_tokens_list, prompt_tokens, extend_idx, allow_3prime)。"""
    prompt_tokens = prompt_text.split()
    allow_3prime = "<extend_3prime>" in prompt_tokens
    allow_5prime = not allow_3prime
    extend_idx = prompt_tokens.index("<extend_3prime>" if allow_3prime else "<extend_5prime>")

    prompt_ids = torch.tensor(
        tokenizer.convert_tokens_to_ids(prompt_tokens),
        dtype=torch.long,
    ).unsqueeze(0).to(device)

    seq_ids_out: list[torch.Tensor] = []
    gen_tokens_out: list[list[str]] = []

    batch_size = max(1, int(cfg.gen.batch_size))
    remaining = n
    while remaining > 0:
        bs = min(batch_size, remaining)
        task_id = TASK_3PRIME if allow_3prime else TASK_5PRIME
        prefix_len = sum(token.startswith("U_") for token in prompt_tokens[extend_idx + 1:])
        bounds = {
            TASK_5PRIME: (int(cfg.utr.utr5_min_length), int(cfg.utr.utr5_max_length)),
            TASK_3PRIME: (int(cfg.utr.utr3_min_length), int(cfg.utr.utr3_max_length)),
        }
        processor = TaskAwareUTRLogitsProcessor(
            context_length=prompt_ids.shape[1],
            task_ids=torch.full((bs,), task_id, dtype=torch.long, device=device),
            prefix_lens=torch.full((bs,), prefix_len, dtype=torch.long, device=device),
            token_ids=utr_token_ids(tokenizer),
            length_bounds=bounds,
        )
        gen_ids = lm_model.generate(
            input_ids=prompt_ids,
            max_new_tokens=cfg.gen.max_new_tokens,
            do_sample=True,
            temperature=cfg.gen.temperature,
            top_k=cfg.gen.top_k,
            top_p=cfg.gen.top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            logits_processor=LogitsProcessorList([processor]),
            num_return_sequences=bs,
        )
        for seq in gen_ids:
            seq_ids_out.append(seq.detach().cpu())
            gen_tokens_out.append(tokenizer.convert_ids_to_tokens(seq)[prompt_ids.shape[1]:])
        remaining -= bs

    return seq_ids_out, gen_tokens_out, prompt_tokens, extend_idx, allow_3prime


# ---------------------------------------------------------------------------
# CDS metrics
# ---------------------------------------------------------------------------

def _extract_nat_prompt_tokens(prompt_text: str) -> list[str] | None:
    """从 UTR prompt 里提取 CDS naturalness 打分用的 prompt tokens。"""
    toks = prompt_text.split()
    try:
        sp_start = toks.index("<species>")
        sp_end = toks.index("</species>")
        pr_start = toks.index("<protein>")
        pr_end = toks.index("</protein>")
    except ValueError:
        return None
    species_tokens = toks[sp_start:sp_end + 1]
    protein_tokens = toks[pr_start:pr_end + 1]
    return species_tokens + ["|"] + protein_tokens + ["|", "<generate_CDS>", "C_ATG"]


def _compute_cds_metrics(
    cds_seq: str,
    score_model,
    tokenizer: PreTrainedTokenizerFast,
    cai_scorer: CodonAdaptationIndex,
    device: str,
    nat_prompt_tokens: list[str] | None,
) -> dict:
    ss, mfe = compute_mfe(cds_seq)
    cai = cai_scorer.calculate(cds_seq)
    cai_val = cai if cai is not None else 0.0

    if nat_prompt_tokens is not None and len(cds_seq) >= 6:
        cds_tokens = prefix_cds(cds_seq)
        prompt_ids = tokenizer.convert_tokens_to_ids(nat_prompt_tokens)
        cds_token_ids = tokenizer.convert_tokens_to_ids(cds_tokens[1:])
        naturalness = compute_naturalness(score_model, prompt_ids, cds_token_ids, device)
    else:
        naturalness = 0.0

    return {"mfe": mfe, "cai": cai_val, "naturalness": naturalness, "structure": ss}


# ---------------------------------------------------------------------------
# Main generation + scoring loop
# ---------------------------------------------------------------------------

def generate_pairs_and_score(
    lm_model,
    reward_model,
    tokenizer: PreTrainedTokenizerFast,
    groups: "OrderedDict[str, dict]",
    cfg: DictConfig,
    fout,
    score_model=None,
):
    device = cfg.gen.device
    pairs_per_cds = int(cfg.gen.pairs_per_cds)
    max_cds = cfg.gen.get("max_cds", None)
    cai_scorer = CodonAdaptationIndex(HUMAN_CODON_FREQ, CODON_SPACE)
    nat_scorer = score_model if score_model is not None else lm_model

    cds_items: Iterable[tuple[str, dict]] = list(groups.items())
    if max_cds is not None and max_cds > 0:
        cds_items = cds_items[: int(max_cds)]

    pbar = tqdm(cds_items, desc="CDS")
    cds_idx = 0
    with torch.no_grad():
        for cds_seq, prompts in pbar:
            p3 = prompts.get("extend_3prime")
            p5 = prompts.get("extend_5prime")
            if p3 is None or p5 is None:
                continue

            # CDS metrics（每条 CDS 算一次）
            nat_prompt_tokens = _extract_nat_prompt_tokens(p3)
            cds_metrics = _compute_cds_metrics(
                cds_seq, nat_scorer, tokenizer, cai_scorer, device, nat_prompt_tokens
            )

            # Generate UTR3
            seq3_ids, gen3_tokens, ptoks3, ext3, _ = _generate_n(
                lm_model, tokenizer, p3, pairs_per_cds, cfg, device
            )
            prompt3_len = len(tokenizer.convert_tokens_to_ids(ptoks3))
            utr3_list = [_decode_utr3_from_gen(g) for g in gen3_tokens]
            utr3_rewards = [
                _reward_score(reward_model, tokenizer, device, s, "</extend_3prime>", prompt3_len)
                for s in seq3_ids
            ]

            # Generate UTR5
            seq5_ids, gen5_tokens, ptoks5, ext5, _ = _generate_n(
                lm_model, tokenizer, p5, pairs_per_cds, cfg, device
            )
            prompt5_len = len(tokenizer.convert_tokens_to_ids(ptoks5))
            utr5_list = [_decode_utr5_from_gen(ptoks5, g, ext5) for g in gen5_tokens]
            utr5_rewards = [
                _reward_score(reward_model, tokenizer, device, s, "</extend_5prime>", prompt5_len)
                for s in seq5_ids
            ]

            for pair_id, (utr5, utr3, r5, r3) in enumerate(
                zip(utr5_list, utr3_list, utr5_rewards, utr3_rewards)
            ):
                full_mrna = f"{utr5}{cds_seq}{utr3}"
                mean_r = (r5 + r3) / 2.0
                full_ss, full_mfe = compute_mfe(full_mrna)
                fout.write(
                    f"{cds_idx},{pair_id},"
                    f"{utr5},{cds_seq},{utr3},{full_mrna},"
                    f"{r5:.6f},{r3:.6f},{mean_r:.6f},"
                    f"{cds_metrics['cai']:.4f},{cds_metrics['mfe']:.4f},"
                    f"{cds_metrics['naturalness']:.6f},{cds_metrics['structure']},"
                    f"{full_mfe:.4f},{full_ss}\n"
                )

            cds_idx += 1
            pbar.set_postfix(cds=cds_idx, pairs=cds_idx * pairs_per_cds)


# ---------------------------------------------------------------------------
# Hydra entry point
# ---------------------------------------------------------------------------

@hydra.main(
    config_path=str(Path(__file__).resolve().parents[2] / "conf" / "utr_ppo"),
    config_name="gen_config",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    from mRNA_LM.modeling_transformer.modeling_mrna_lm import (  # type: ignore[import]
        mRNA_LMForCausalLM,
        mRNA_LMForSequenceClassification,
    )

    print(OmegaConf.to_yaml(cfg))

    device = cfg.gen.device

    tokenizer = PreTrainedTokenizerFast.from_pretrained(Path(cfg.model.model_path))
    lm_model = mRNA_LMForCausalLM.from_pretrained(Path(cfg.model.model_path)).to(device).eval()
    reward_model = mRNA_LMForSequenceClassification.from_pretrained(
        Path(cfg.model.reward_model_path)
    ).to(device).eval()

    base_lm_path = cfg.model.get("base_lm_path")
    if base_lm_path:
        print(f"[UTR Gen] Loading base LM for CDS naturalness: {base_lm_path}")
        score_model = mRNA_LMForCausalLM.from_pretrained(Path(base_lm_path))
        score_model.half().to(device).eval()
    else:
        print("[UTR Gen] No base_lm_path; using RL-finetuned lm_model for CDS naturalness")
        score_model = None

    groups = load_and_group_prompts(cfg.dataset.prompt_path)
    total_cds = len(groups)
    both_ok = sum(1 for v in groups.values() if v["extend_3prime"] and v["extend_5prime"])
    print(f"[UTR Gen] 读取 prompts: 共 {total_cds} 条 CDS，其中 {both_ok} 条同时有 5'/3' prompt")

    out_path = Path(cfg.output.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fout:
        fout.write(
            "cds_id,pair_id,UTR5,CDS,UTR3,full_mRNA,"
            "utr5_reward,utr3_reward,mean_reward,"
            "cds_cai,cds_mfe,cds_naturalness,cds_structure,"
            "full_mRNA_mfe,full_mRNA_structure\n"
        )
        generate_pairs_and_score(lm_model, reward_model, tokenizer, groups, cfg, fout, score_model)

    print(f"[UTR Gen] 结果已写入 {out_path}")


if __name__ == "__main__":
    main()
