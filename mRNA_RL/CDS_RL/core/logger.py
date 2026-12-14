"""
logger.py
=========
EpisodeTableLogger — write completed episode trajectories to CSV.
"""
from __future__ import annotations

import os
from typing import List


class EpisodeTableLogger:
    """Write completed episode trajectories to a CSV file.

    One row per finished episode.

    Legacy raw_* and mixed episode_reward columns are retained only when
    appending to old CSV files. New CSV files record endpoint quality,
    extrinsic/RND episode rewards, and episode-level extrinsic component sums.
    """

    LEGACY_HEADER = (
        "env_id,global_step,"
        "sequence,ss,"
        "cai,mfe,naturalness,"
        "raw_naturalness,raw_cai,raw_mfe,raw_curiosity,"
        "episode_reward,episode_length\n"
    )

    HEADER = (
        "env_id,global_step,"
        "sequence,ss,"
        "cai,mfe,naturalness,"
        "episode_length,"
        "episode_reward_extrinsic,episode_reward_rnd,"
        "episode_raw_cai_sum,episode_raw_mfe_sum,"
        "episode_raw_naturalness_sum\n"
    )
    FLUSH_EVERY = 10

    def __init__(self, path: str, append: bool = False) -> None:
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._buf: List[str] = []
        self._legacy_mode = False
        if append and os.path.exists(path):
            with open(path, "r") as f:
                header = f.readline()
            self._legacy_mode = "episode_reward_extrinsic" not in header
        else:
            with open(path, "w") as f:
                f.write(self.HEADER)

    def log_step(self, infos: List[dict], global_step: int) -> None:
        for env_id, info in enumerate(infos):
            if "episode" not in info:
                continue
            ep = info["episode"]
            if self._legacy_mode:
                row = (
                    f"{env_id},{global_step},"
                    f"{info.get('cds', '')},"
                    f"{info.get('ss', '')},"
                    f"{info.get('cai', 0.0):.6f},"
                    f"{info.get('mfe', 0.0):.6f},"
                    f"{info.get('nature_score', 0.0):.6f},"
                    f"{info.get('raw_naturalness', 0.0):.6f},"
                    f"{info.get('raw_cai', 0.0):.6f},"
                    f"{info.get('raw_mfe', 0.0):.6f},"
                    f"{info.get('raw_curiosity', 0.0):.6f},"
                    f"{ep.get('r', 0.0):.6f},"
                    f"{ep.get('l', 0)}\n"
                )
            else:
                row = (
                    f"{env_id},{global_step},"
                    f"{info.get('cds', '')},"
                    f"{info.get('ss', '')},"
                    f"{info.get('cai', 0.0):.6f},"
                    f"{info.get('mfe', 0.0):.6f},"
                    f"{info.get('nature_score', 0.0):.6f},"
                    f"{ep.get('l', 0)},"
                    f"{info.get('episode_reward_extrinsic', 0.0):.6f},"
                    f"{info.get('episode_reward_rnd', 0.0):.6f},"
                    f"{info.get('episode_raw_cai_sum', 0.0):.6f},"
                    f"{info.get('episode_raw_mfe_sum', 0.0):.6f},"
                    f"{info.get('episode_raw_naturalness_sum', 0.0):.6f}\n"
                )
            self._buf.append(row)

        if len(self._buf) >= self.FLUSH_EVERY:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        with open(self.path, "a") as f:
            f.writelines(self._buf)
        self._buf.clear()
