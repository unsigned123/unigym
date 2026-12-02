"""Sharded npz data writer.

Accumulates per-step (N, D) tensors in memory and flushes one
``shard_XXXX.npz`` every ``shard_steps`` policy steps. Floats are stored as
float32, bools stay bool, ints stay int. ``meta.json`` (config snapshot +
ordering info + field dims) is written alongside the first shard.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch


class ShardWriter:
    def __init__(self, out_dir: str, shard_steps: int, meta: dict | None = None):
        self.out_dir = out_dir
        self.shard_steps = int(shard_steps)
        self.meta = dict(meta or {})
        os.makedirs(out_dir, exist_ok=True)
        self._buf: dict[str, list[np.ndarray]] = defaultdict(list)
        self._steps_in_shard = 0
        self._shard_idx = 0
        self._total_steps = 0
        self._meta_written = False

    @property
    def shard_count(self) -> int:
        return self._shard_idx

    @property
    def total_steps(self) -> int:
        return self._total_steps

    @staticmethod
    def _to_numpy(v) -> np.ndarray:
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().numpy()
            if v.dtype.kind == "f" and v.dtype != np.float32:
                v = v.astype(np.float32)
        elif isinstance(v, (list, tuple)) and v and isinstance(v[0], str):
            v = np.array(v, dtype=object)
        else:
            v = np.asarray(v)
            if v.dtype.kind == "f" and v.dtype != np.float32:
                v = v.astype(np.float32)
        return v

    def append(self, step: dict) -> None:
        """Record one policy step; values are (N, D) tensors, bool allowed."""
        for k, v in step.items():
            self._buf[k].append(self._to_numpy(v))
        self._steps_in_shard += 1
        self._total_steps += 1
        if self._steps_in_shard >= self.shard_steps:
            self._flush()

    def _flush(self) -> None:
        if self._steps_in_shard == 0:
            return
        arrays: dict[str, Any] = {k: np.stack(v, axis=0) for k, v in self._buf.items()}  # (T, N, D)
        path = os.path.join(self.out_dir, f"shard_{self._shard_idx:04d}.npz")
        np.savez(path, **arrays)
        if not self._meta_written:
            self.meta["field_dims"] = {k: list(a.shape[1:]) for k, a in arrays.items()}
            self.meta["shard_steps"] = self.shard_steps
            self.meta["flushed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(os.path.join(self.out_dir, "meta.json"), "w") as f:
                json.dump(self.meta, f, indent=2, ensure_ascii=False)
            self._meta_written = True
        self._buf = defaultdict(list)
        self._steps_in_shard = 0
        self._shard_idx += 1

    def finalize(self) -> None:
        self._flush()
