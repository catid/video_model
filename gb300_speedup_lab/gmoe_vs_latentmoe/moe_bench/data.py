"""modded-nanogpt .bin token shards (uint16 GPT-2 ids, 256 x int32 header, magic 20240520). numpy-free.

Deterministic data order: batch b of seed s is a pure function of (seed, step, rank) so every arm sees
identical tokens for identical (seed, step).
"""
from __future__ import annotations

import glob
import os

import torch

MAGIC = 20240520
HEADER_BYTES = 256 * 4


def load_shard(path: str) -> torch.Tensor:
    with open(path, "rb") as f:
        header = torch.frombuffer(bytearray(f.read(HEADER_BYTES)), dtype=torch.int32)
        if int(header[0]) != MAGIC:
            raise ValueError(f"bad magic in {path}: {int(header[0])}")
        ntok = int(header[2])
        buf = bytearray(f.read(ntok * 2))
    if len(buf) != ntok * 2:
        raise ValueError(f"truncated shard {path}")
    return torch.frombuffer(buf, dtype=torch.uint16)


class TokenStream:
    """Concatenates ``num_shards`` train shards in RAM; samples fixed-length windows deterministically."""

    def __init__(self, data_dir: str, split: str = "train", num_shards: int = 4, seq_len: int = 2048,
                 batch_size: int = 16, seed: int = 0, rank: int = 0, world: int = 1, device: str = "cuda"):
        pat = os.path.join(data_dir, f"fineweb_{'val' if split == 'val' else 'train'}*_*.bin")
        files = sorted(glob.glob(pat))
        if split == "train":
            files = [f for f in files if "_000000" not in f] or files  # shard 0 reserved
        if not files:
            raise FileNotFoundError(pat)
        files = files[:num_shards]
        self.tokens = torch.cat([load_shard(f) for f in files])
        self.seq_len, self.bs, self.seed = seq_len, batch_size, seed
        self.rank, self.world, self.device = rank, world, device
        self.n_windows = (self.tokens.numel() - 1) // seq_len
        self._perm_cache = {}

    def _perm(self, epoch: int) -> torch.Tensor:
        if epoch not in self._perm_cache:
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + 7919 * epoch)
            self._perm_cache = {epoch: torch.randperm(self.n_windows, generator=g)}
        return self._perm_cache[epoch]

    def batch(self, step: int):
        """Windows drawn WITHOUT replacement from a seeded permutation (reshuffled each epoch over windows);
        global batch `step` covers permutation slots [step*world*bs, (step+1)*world*bs), rank-sliced."""
        n = self.n_windows
        base = (step * self.world + self.rank) * self.bs
        idx = torch.arange(base, base + self.bs)
        epoch = idx // n
        out = torch.empty(self.bs, dtype=torch.int64)
        for ep in epoch.unique().tolist():
            perm = self._perm(ep)
            sel = epoch == ep
            out[sel] = perm[idx[sel] % n]
        starts = out * self.seq_len
        offs = starts[:, None] + torch.arange(self.seq_len + 1)
        chunk = self.tokens[offs].to(torch.int64)
        chunk = chunk.pin_memory().to(self.device, non_blocking=True) if self.device != "cpu" else chunk
        return chunk[:, :-1], chunk[:, 1:]

    def fixed_eval_batches(self, n_batches: int):
        """Sequential non-overlapping windows from the start (validation)."""
        if n_batches < 1 or n_batches * self.bs > self.n_windows:
            raise ValueError(f"eval batches {n_batches} x {self.bs} out of range ({self.n_windows} windows)")
        out = []
        for i in range(n_batches):
            s = i * self.bs * self.seq_len
            offs = s + torch.arange(self.bs)[:, None] * self.seq_len + torch.arange(self.seq_len + 1)
            chunk = self.tokens[offs].to(torch.int64)
            out.append((chunk[:, :-1], chunk[:, 1:]))
        return out
