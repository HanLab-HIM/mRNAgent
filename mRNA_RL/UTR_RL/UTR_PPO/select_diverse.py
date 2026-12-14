#!/usr/bin/env python3
"""
select_diverse.py
=================
从 UTR_PPO_RL_gen.csv 中挑选 5 条 CDS 最不相似的序列用于湿实验。

策略:
1. 先按 mean_reward 过滤 top 50%
2. 用 Hamming 距离衡量 CDS 相似度(等长同义替换,直接按位比对)
3. Max-min 贪心:先选 mean_reward 最高的,每次加入"距离已选集合最小距离最大化"的序列
4. 输出新 CSV + 打印两两距离矩阵

Usage:
    python select_diverse.py
    python select_diverse.py --input UTR_PPO_RL_gen.csv --output selected_5.csv --n 5
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np


def hamming_distance(seq1: str, seq2: str) -> int:
    """Hamming 距离:两个等长序列不同位置的数量。"""
    if len(seq1) != len(seq2):
        raise ValueError(f"Sequences must be equal length: {len(seq1)} vs {len(seq2)}")
    return sum(c1 != c2 for c1, c2 in zip(seq1, seq2))


def select_diverse_maxmin(cds_list: list[str], rewards: list[float], n: int = 5) -> list[int]:
    """Max-min 贪心选择 n 条最不相似的 CDS。

    Args:
        cds_list: CDS 序列列表
        rewards: 对应的 mean_reward 列表
        n: 要选择的数量

    Returns:
        选中的索引列表(按选择顺序)
    """
    if len(cds_list) < n:
        raise ValueError(f"Not enough sequences: {len(cds_list)} < {n}")

    # 预计算所有两两距离
    N = len(cds_list)
    dist_matrix = np.zeros((N, N), dtype=int)
    for i in range(N):
        for j in range(i + 1, N):
            d = hamming_distance(cds_list[i], cds_list[j])
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    # 第一条:选 mean_reward 最高的
    selected = [int(np.argmax(rewards))]

    # 贪心加入剩余 n-1 条
    for _ in range(n - 1):
        max_min_dist = -1
        best_idx = -1
        for i in range(N):
            if i in selected:
                continue
            # 计算 i 到已选集合的最小距离
            min_dist_to_selected = min(dist_matrix[i, s] for s in selected)
            # 选择"最小距离最大化"的候选
            if min_dist_to_selected > max_min_dist:
                max_min_dist = min_dist_to_selected
                best_idx = i
        selected.append(best_idx)

    return selected


def main():
    parser = argparse.ArgumentParser(description="Select 5 diverse CDS sequences for wet-lab")
    parser.add_argument("--input", default="UTR_PPO_RL_gen.csv", help="Input CSV path")
    parser.add_argument("--output", default="selected_diverse_5.csv", help="Output CSV path")
    parser.add_argument("--n", type=int, default=4, help="Number of sequences to select")
    parser.add_argument("--top_frac", type=float, default=0.5, help="Filter top fraction by mean_reward")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[Error] Input file not found: {input_path}")
        sys.exit(1)

    # 读取 CSV
    df = pd.read_csv(input_path)
    print(f"[Info] Loaded {len(df)} rows from {input_path}")
    print(f"[Info] Columns: {list(df.columns)}")

    # 检查必需列
    required_cols = ["CDS", "mean_reward"]
    for col in required_cols:
        if col not in df.columns:
            print(f"[Error] Missing required column: {col}")
            sys.exit(1)

    # 按 mean_reward 过滤 top 50%
    threshold = df["mean_reward"].quantile(1.0 - args.top_frac)
    df_filtered = df[df["mean_reward"] >= threshold].copy()
    print(f"[Info] Filtered to top {args.top_frac*100:.0f}% by mean_reward: {len(df_filtered)} rows (threshold={threshold:.4f})")

    if len(df_filtered) < args.n:
        print(f"[Warning] Only {len(df_filtered)} sequences after filtering, less than requested {args.n}")
        args.n = len(df_filtered)

    # 提取 CDS 和 reward
    cds_list = df_filtered["CDS"].tolist()
    rewards = df_filtered["mean_reward"].tolist()

    # 检查 CDS 长度一致性
    cds_lengths = [len(s) for s in cds_list]
    if len(set(cds_lengths)) > 1:
        print(f"[Warning] CDS lengths vary: {set(cds_lengths)}")
        print("[Warning] Hamming distance requires equal length; filtering to most common length")
        most_common_len = max(set(cds_lengths), key=cds_lengths.count)
        mask = [len(s) == most_common_len for s in cds_list]
        df_filtered = df_filtered[mask].reset_index(drop=True)
        cds_list = df_filtered["CDS"].tolist()
        rewards = df_filtered["mean_reward"].tolist()
        print(f"[Info] After length filter: {len(df_filtered)} rows (length={most_common_len})")

    # Max-min 贪心选择
    print(f"[Info] Selecting {args.n} diverse sequences using max-min greedy...")
    selected_indices = select_diverse_maxmin(cds_list, rewards, args.n)

    # 构建输出 DataFrame
    df_selected = df_filtered.iloc[selected_indices].copy()
    df_selected["selection_rank"] = range(1, len(selected_indices) + 1)

    # 写入 CSV
    output_path = Path(args.output)
    df_selected.to_csv(output_path, index=False)
    print(f"[Info] Wrote {len(df_selected)} selected sequences to {output_path}")

    # 打印两两距离矩阵
    print("\n" + "="*60)
    print("Pairwise Hamming distances between selected CDS:")
    print("="*60)
    selected_cds = [cds_list[i] for i in selected_indices]
    n_sel = len(selected_cds)
    dist_matrix = np.zeros((n_sel, n_sel), dtype=int)
    for i in range(n_sel):
        for j in range(i + 1, n_sel):
            d = hamming_distance(selected_cds[i], selected_cds[j])
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    # 打印矩阵
    print(f"{'Rank':<6}", end="")
    for i in range(n_sel):
        print(f"{i+1:>6}", end="")
    print()
    for i in range(n_sel):
        print(f"{i+1:<6}", end="")
        for j in range(n_sel):
            if i == j:
                print(f"{'—':>6}", end="")
            else:
                print(f"{dist_matrix[i, j]:>6}", end="")
        print()

    # 打印统计
    off_diag = [dist_matrix[i, j] for i in range(n_sel) for j in range(i+1, n_sel)]
    print(f"\nMin pairwise distance: {min(off_diag)}")
    print(f"Max pairwise distance: {max(off_diag)}")
    print(f"Mean pairwise distance: {np.mean(off_diag):.1f}")
    print(f"CDS length: {len(selected_cds[0])} nt")

    # 打印选中序列的简要信息
    print("\n" + "="*60)
    print("Selected sequences summary:")
    print("="*60)
    for rank, idx in enumerate(selected_indices, 1):
        row = df_filtered.iloc[idx]
        print(f"Rank {rank}: cds_id={row['cds_id']}, pair_id={row['pair_id']}, "
              f"mean_reward={row['mean_reward']:.4f}, cds_cai={row['cds_cai']:.4f}, "
              f"cds_mfe={row['cds_mfe']:.1f}")

    print("\n[Done] Selection complete.")


if __name__ == "__main__":
    main()
