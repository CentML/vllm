# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import torch

def _a64(n: int) -> int:
    return (n + 63) & ~63

class StageRing:
    RING = 4
    CAP = 1 << 16

    def __init__(self, device: torch.device) -> None:
        self.host = [torch.empty(self.CAP, dtype=torch.uint8, pin_memory=True) for _ in range(self.RING)]
        self.host_np = [t.numpy() for t in self.host]
        self.dev = [torch.empty(self.CAP, dtype=torch.uint8, device=device) for _ in range(self.RING)]
        self.copied = [torch.cuda.Event() for _ in range(self.RING)]
        self.used = [False] * self.RING
        self.slot = 0
        self.stats = {"staged": 0, "too_big": 0}

    def upload(self, arrays: list[np.ndarray]) -> list[torch.Tensor] | None:
        offs = []
        o = 0
        for a in arrays:
            offs.append(o)
            o += _a64(a.nbytes)
        if o > self.CAP:
            self.stats["too_big"] += 1
            return None
        s = self.slot
        self.slot = (s + 1) % self.RING
        if self.used[s]:
            self.copied[s].synchronize()
        h = self.host_np[s]
        for a, off in zip(arrays, offs):
            if a.nbytes:
                h[off : off + a.nbytes].view(a.dtype)[:] = a
        d = self.dev[s]
        end = offs[-1] + arrays[-1].nbytes if arrays else 0
        if end:
            d[:end].copy_(self.host[s][:end], non_blocking=True)
            self.copied[s].record()
            self.used[s] = True
        self.stats["staged"] += 1
        tdt = {np.dtype(np.int64): torch.int64, np.dtype(np.int32): torch.int32, np.dtype(np.bool_): torch.bool,
               np.dtype(np.float32): torch.float32}
        return [d[off : off + a.nbytes].view(tdt[a.dtype]) for a, off in zip(arrays, offs)]
