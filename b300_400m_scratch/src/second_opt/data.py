"""Deterministic zero-copy np.memmap loader & async CUDA stream prefetcher for FineWeb-Edu."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

HEADER_BYTES = 1024
HEADER_MAGIC = 20240520
HEADER_VERSION = 1


@dataclass(frozen=True)
class ShardInfo:
    path: Path
    ntok: int
    size_bytes: int


def verify_shard(path: str | Path) -> ShardInfo:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Token shard not found: {p}")
    size_bytes = p.stat().st_size
    if size_bytes < HEADER_BYTES:
        raise ValueError(f"Shard {p} too small: {size_bytes} bytes")

    with p.open("rb") as f:
        header = struct.unpack("<256i", f.read(HEADER_BYTES))
    magic, version, ntok = header[0], header[1], header[2]
    if magic != HEADER_MAGIC:
        raise ValueError(f"{p.name}: bad magic {magic} != {HEADER_MAGIC}")
    if version != HEADER_VERSION:
        raise ValueError(f"{p.name}: bad version {version} != {HEADER_VERSION}")
    if ntok <= 0:
        raise ValueError(f"{p.name}: invalid token count {ntok} (must be > 0)")
    expected_bytes = HEADER_BYTES + ntok * 2
    if size_bytes != expected_bytes:
        raise ValueError(f"{p.name}: size {size_bytes} != expected {expected_bytes}")
    return ShardInfo(path=p, ntok=ntok, size_bytes=size_bytes)


class TokenShardStream:
    """Virtual contiguous token array backed by zero-copy read-only np.memmap shards."""

    def __init__(self, shard_paths: list[str | Path]) -> None:
        if not shard_paths:
            raise ValueError("TokenShardStream requires at least one shard path")
        self.infos = [verify_shard(p) for p in shard_paths]
        self.memmaps = [
            np.memmap(info.path, dtype=np.uint16, mode="r", offset=HEADER_BYTES, shape=(info.ntok,))
            for info in self.infos
        ]
        self.shard_lengths = [info.ntok for info in self.infos]
        self.cum_lengths = np.cumsum([0] + self.shard_lengths, dtype=np.int64)
        self.total_tokens = int(self.cum_lengths[-1])

    def close(self) -> None:
        """Explicitly close underlying memmap file descriptors (important for ulimit -n=1024)."""
        for mm in self.memmaps:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
        self.memmaps.clear()

    def __enter__(self) -> "TokenShardStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def read_slice(self, start_tok: int, length: int) -> np.ndarray:
        """Read `length` contiguous uint16 tokens starting at `start_tok` (wrapping cleanly)."""
        if length <= 0:
            raise ValueError(f"length must be positive, got {length}")
        if length > self.total_tokens:
            raise ValueError(f"Requested length {length} exceeds total_tokens {self.total_tokens}")

        pos = start_tok % self.total_tokens
        shard_idx = int(np.searchsorted(self.cum_lengths, pos, side="right")) - 1
        local_pos = pos - int(self.cum_lengths[shard_idx])
        avail = self.shard_lengths[shard_idx] - local_pos

        if avail >= length:
            return self.memmaps[shard_idx][local_pos : local_pos + length]

        parts: list[np.ndarray] = []
        remaining = length
        cur_shard = shard_idx
        cur_local = local_pos
        while remaining > 0:
            take = min(remaining, self.shard_lengths[cur_shard] - cur_local)
            parts.append(self.memmaps[cur_shard][cur_local : cur_local + take])
            remaining -= take
            cur_shard = (cur_shard + 1) % len(self.memmaps)
            cur_local = 0
        return np.concatenate(parts, axis=0)


def discover_shards(data_dir: str | Path, split: str) -> list[Path]:
    d = Path(data_dir)
    if split == "train":
        shards = sorted(d.glob("*train*.bin"))
    elif split == "val":
        shards = sorted(d.glob("*val*.bin"))
    else:
        raise ValueError(f"Unsupported split {split!r}; expected 'train' or 'val'")
    if not shards:
        raise FileNotFoundError(f"No {split} .bin shards found under {d}")
    return shards


class DistributedTokenLoader:
    """Rank-sharded deterministic token batch loader.

    At global step `s`, micro-step `a in [0, grad_accum)`, rank `r in [0, world_size)`:
        global_micro_idx = s * grad_accum * world_size + a * world_size + r
        tok_offset = global_micro_idx * micro_batch_size * seq_len

    Guarantees:
      - Zero token overlap across ranks and steps (up to full corpus wrap).
      - Bit-identical global token set per step across all optimizers and even
        across equivalent `(micro_batch_size, grad_accum)` factorizations.
    """

    def __init__(
        self,
        shard_paths: list[str | Path],
        micro_batch_size: int,
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        grad_accum: int = 1,
    ) -> None:
        self.stream = TokenShardStream(shard_paths)
        self.micro_batch_size = micro_batch_size
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.grad_accum = grad_accum
        self.tokens_per_micro_rank = micro_batch_size * seq_len
        self.tokens_per_global_step = self.tokens_per_micro_rank * grad_accum * world_size

    def close(self) -> None:
        self.stream.close()

    def get_raw_slice(self, step: int, micro_step: int = 0) -> np.ndarray:
        if not (0 <= micro_step < self.grad_accum):
            raise ValueError(f"micro_step {micro_step} out of range [0, {self.grad_accum})")
        global_micro_idx = (
            step * self.grad_accum * self.world_size + micro_step * self.world_size + self.rank
        )
        tok_offset = global_micro_idx * self.tokens_per_micro_rank
        return self.stream.read_slice(tok_offset, self.tokens_per_micro_rank + 1)

    def get_batch(
        self,
        step: int,
        micro_step: int = 0,
        pin_memory: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.get_raw_slice(step, micro_step)
        buf = torch.from_numpy(np.asarray(raw, dtype=np.int64))
        x = buf[:-1].view(self.micro_batch_size, self.seq_len)
        y = buf[1:].view(self.micro_batch_size, self.seq_len)
        if pin_memory and torch.cuda.is_available():
            x = x.pin_memory()
            y = y.pin_memory()
        return x, y


class AsyncBatchPrefetcher:
    """Double-buffered pinned-memory H2D prefetcher on a dedicated CUDA transfer stream.

    Transfers compact uint16 token IDs directly from memmap into two pre-allocated pinned host
    buffers (zero `cudaHostAlloc` per step, 4x less PCIe traffic than int64), copies H2D on a
    dedicated CUDA stream, and widens uint16 -> int64 on-GPU asynchronously while the default
    compute stream executes forward/backward/optimizer work.
    """

    def __init__(
        self,
        loader: DistributedTokenLoader,
        device: torch.device,
    ) -> None:
        self.loader = loader
        self.device = device
        self.use_cuda = device.type == "cuda" and torch.cuda.is_available()
        self.n_buf = loader.tokens_per_micro_rank + 1
        self.bsz = loader.micro_batch_size
        self.seqlen = loader.seq_len

        self._slot = 0
        self._pending_slot: int | None = None
        self._active_slot: int | None = None
        self._cpu_pending: tuple[torch.Tensor, torch.Tensor] | None = None

        if self.use_cuda:
            self._stream = torch.cuda.Stream(device=device)
            # Use int32 pinned host buffers (2x smaller than int64, universally supported by
            # PyTorch/NumPy zero-copy `.numpy()` views without uint16 sign quirks).
            self._host_bufs = [
                torch.empty(self.n_buf, dtype=torch.int32, pin_memory=True) for _ in range(2)
            ]
            self._host_np = [buf.numpy() for buf in self._host_bufs]
            self._gpu_i32 = [
                torch.empty(self.n_buf, dtype=torch.int32, device=device) for _ in range(2)
            ]
            self._gpu_i64 = [
                torch.empty(self.n_buf, dtype=torch.int64, device=device) for _ in range(2)
            ]
            self._h2d_done_evs = [torch.cuda.Event() for _ in range(2)]
            self._ready_evs = [torch.cuda.Event() for _ in range(2)]
            self._consumed_evs = [torch.cuda.Event() for _ in range(2)]
            self._slot_h2d_launched = [False, False]
            self._slot_consumed_recorded = [False, False]

    def prefetch(self, step: int, micro_step: int = 0) -> None:
        """Enqueue async H2D transfer for `(step, micro_step)` into the next buffer slot."""
        if not self.use_cuda:
            self._cpu_pending = self.loader.get_batch(step, micro_step, pin_memory=False)
            return

        slot = self._slot
        self._slot = 1 - self._slot
        raw = self.loader.get_raw_slice(step, micro_step)

        # Ensure prior H2D read from this host pinned buffer has finished (already done ~200ms ago)
        if self._slot_h2d_launched[slot]:
            self._h2d_done_evs[slot].synchronize()

        np.copyto(self._host_np[slot], raw, casting="unsafe")
        with torch.cuda.stream(self._stream):
            self._gpu_i32[slot].copy_(self._host_bufs[slot], non_blocking=True)
            self._h2d_done_evs[slot].record(self._stream)
            # GPU-side ordering only (zero host stall!): wait until default stream finishes slot
            if self._slot_consumed_recorded[slot]:
                self._stream.wait_event(self._consumed_evs[slot])
            self._gpu_i64[slot].copy_(self._gpu_i32[slot])
            self._ready_evs[slot].record(self._stream)

        self._slot_h2d_launched[slot] = True
        self._pending_slot = slot

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(x, y)` on `self.device` without stalling the CPU."""
        if not self.use_cuda:
            if self._cpu_pending is None:
                raise RuntimeError("AsyncBatchPrefetcher.next_batch() called before prefetch()")
            batch = self._cpu_pending
            self._cpu_pending = None
            return batch

        if self._pending_slot is None:
            raise RuntimeError("AsyncBatchPrefetcher.next_batch() called before prefetch()")
        slot = self._pending_slot
        self._pending_slot = None
        self._active_slot = slot

        cur_stream = torch.cuda.current_stream(self.device)
        cur_stream.wait_event(self._ready_evs[slot])
        buf = self._gpu_i64[slot]
        x = buf[:-1].view(self.bsz, self.seqlen)
        y = buf[1:].view(self.bsz, self.seqlen)
        return x, y

    def mark_consumed(self) -> None:
        """Record consumption event on current stream for the active GPU buffer slot."""
        if not self.use_cuda or self._active_slot is None:
            return
        slot = self._active_slot
        self._consumed_evs[slot].record(torch.cuda.current_stream(self.device))
        self._slot_consumed_recorded[slot] = True


class FixedValidationLoader:
    """Deterministic fixed-slice held-out validation loader (default: 10,485,760 tokens)."""

    def __init__(
        self,
        shard_paths: list[str | Path],
        micro_batch_size: int,
        seq_len: int,
        val_tokens: int = 10_485_760,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.stream = TokenShardStream(shard_paths)
        self.micro_batch_size = micro_batch_size
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.tokens_per_rank_batch = micro_batch_size * seq_len
        self.tokens_per_global_batch = self.tokens_per_rank_batch * world_size

        if val_tokens < self.tokens_per_global_batch:
            self.num_batches = 1
        else:
            self.num_batches = val_tokens // self.tokens_per_global_batch
        self.actual_val_tokens = self.num_batches * self.tokens_per_global_batch
        if self.actual_val_tokens + 1 > self.stream.total_tokens:
            raise ValueError(
                f"Validation slice ({self.actual_val_tokens:,} tokens) exceeds "
                f"available val shard tokens ({self.stream.total_tokens:,})"
            )

    def close(self) -> None:
        self.stream.close()

    def iter_batches(self, pin_memory: bool = True) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        use_pin = pin_memory and torch.cuda.is_available()
        for batch_idx in range(self.num_batches):
            global_rank_idx = batch_idx * self.world_size + self.rank
            tok_offset = global_rank_idx * self.tokens_per_rank_batch
            raw = self.stream.read_slice(tok_offset, self.tokens_per_rank_batch + 1)
            if use_pin:
                buf = torch.empty(self.tokens_per_rank_batch + 1, dtype=torch.int64, pin_memory=True)
                np.copyto(buf.numpy(), raw, casting="unsafe")
            else:
                buf = torch.from_numpy(np.asarray(raw, dtype=np.int64))
            x = buf[:-1].view(self.micro_batch_size, self.seq_len)
            y = buf[1:].view(self.micro_batch_size, self.seq_len)
            yield x, y
