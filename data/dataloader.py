"""Data loaders for pretraining.

`ShardDataLoader` streams token shards written by the prepare_data step:
flat uint16 arrays of GPT-2 token ids, saved as `.npy` (np.save) or raw `.bin`,
with "train" or "val" in the file name, e.g. `edu_fineweb/edufineweb_train_000001.npy`.
Shards are memory-mapped, so RAM use stays flat no matter how big the dataset is.

Under DDP each rank reads a disjoint, interleaved slice of every shard.
The loader's position can be saved and restored, so a resumed run continues on
unseen tokens instead of restarting from the first shard.
"""

import glob
import os

import numpy as np
import torch


def _load_tokens(path):
    if path.endswith(".npy"):
        arr = np.load(path, mmap_mode="r")
    else:
        arr = np.memmap(path, dtype=np.uint16, mode="r")
    assert arr.dtype == np.uint16, f"{path}: expected uint16 tokens, got {arr.dtype}"
    return arr


class ShardDataLoader:
    def __init__(self, data_dir, split, batch_size, seq_len, rank=0, world_size=1, device="cpu"):
        assert split in ("train", "val")
        self.B, self.T = batch_size, seq_len
        self.rank, self.world_size = rank, world_size
        self.device = device
        self.pin = str(device).startswith("cuda")

        self.shards = sorted(
            f for f in glob.glob(os.path.join(data_dir, "*"))
            if split in os.path.basename(f) and f.endswith((".npy", ".bin"))
        )
        assert self.shards, f"no '{split}' shards (*.npy / *.bin) found in {data_dir}"
        self.reset()

    def reset(self):
        self.load_state({"shard": 0, "pos": 0})

    def state_dict(self):
        return {"shard": self.shard, "pos": self.pos}

    def load_state(self, state):
        self.shard = state["shard"] % len(self.shards)
        self.tokens = _load_tokens(self.shards[self.shard])
        # each rank starts at its own offset; `pos` is the shared (rank-0) position
        self.pos = state["pos"]

    def next_batch(self):
        B, T = self.B, self.T
        step = B * T * self.world_size
        start = self.pos + B * T * self.rank
        if start + B * T + 1 > len(self.tokens):
            # move to the next shard (dropping the short tail of this one)
            self.load_state({"shard": self.shard + 1, "pos": 0})
            start = B * T * self.rank
            assert start + B * T + 1 <= len(self.tokens), "shard too small for batch_size * seq_len * world_size"
        buf = torch.from_numpy(self.tokens[start:start + B * T + 1].astype(np.int64))
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.pos += step
        if self.pin:
            # pinned memory + non_blocking lets the host->GPU copy overlap with compute
            x, y = x.pin_memory(), y.pin_memory()
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)


class SyntheticDataLoader:
    """Random tokens with the same interface. For smoke tests and throughput benchmarks
    without having to download and tokenize a dataset first."""

    def __init__(self, batch_size, seq_len, vocab_size, device="cpu", seed=0, **_):
        self.B, self.T, self.V = batch_size, seq_len, vocab_size
        self.device = device
        self.g = torch.Generator().manual_seed(seed)

    def reset(self):
        pass

    def state_dict(self):
        return {}

    def load_state(self, state):
        pass

    def next_batch(self):
        buf = torch.randint(0, self.V, (self.B, self.T + 1), generator=self.g)
        return buf[:, :-1].to(self.device), buf[:, 1:].to(self.device)
