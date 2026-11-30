"""Tokenize FineWeb-Edu into uint16 shards for `data/dataloader.py`.

    uv run python data/prepare_data.py                        # 2B tokens of sample-10BT -> edu_fineweb/
    uv run python data/prepare_data.py --max_tokens 0         # the whole 10B-token sample
    uv run python data/prepare_data.py --text_files 'my/*.txt' --shard_size 1000000   # local text instead

Output: `<out_dir>/edufineweb_{val,train}_NNNNNN.npy`, each a flat uint16 array of
GPT-2 token ids (np.save format) where every document starts with <|endoftext|>.
Shard 0 is the validation split, the rest are training, so the val set is the
same for every run regardless of how many tokens you prepare.

Streaming: the dataset is never stored as raw text on disk; documents are read from
the HF stream and tokenized by a pool of worker processes, with a bounded number of
batches in flight so RAM stays flat.

Resumable: after each shard the progress (documents consumed, shard index and the
leftover tokens that didn't fill a shard) is saved to `<out_dir>/_prepare_state/`.
Re-running the same command continues where it stopped. Use --overwrite to start over.
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
from collections import deque
from itertools import islice

import numpy as np

EOT_ID = 50256  # <|endoftext|> in the GPT-2 vocabulary
SHARD_PREFIX = "edufineweb"


# --------------------------------------------------------------------------- tokenizer workers

_enc = None


def _init_worker():
    global _enc
    import tiktoken

    _enc = tiktoken.get_encoding("gpt2")
    assert _enc.eot_token == EOT_ID


def tokenize_batch(texts):
    """Encode a batch of documents, each prefixed with <|endoftext|>.

    Returns one flat uint16 array, which is cheap to send between processes."""
    if _enc is None:
        _init_worker()
    out = []
    for ids in _enc.encode_ordinary_batch(texts, num_threads=1):
        out.append(EOT_ID)
        out.extend(ids)
    arr = np.asarray(out, dtype=np.int64)
    assert arr.max(initial=0) < 2**16, "token id does not fit in uint16"
    return arr.astype(np.uint16)


# --------------------------------------------------------------------------- state


class Progress:
    def __init__(self, out_dir):
        self.dir = os.path.join(out_dir, "_prepare_state")  # no "train"/"val" in the name, so the loader ignores it
        self.state_path = os.path.join(self.dir, "state.json")
        self.carry_path = os.path.join(self.dir, "carry.npy")

    def load(self):
        if not os.path.exists(self.state_path):
            return {"shard_idx": 0, "docs_done": 0, "total_tokens": 0, "finished": False}, np.empty(0, np.uint16)
        with open(self.state_path) as f:
            state = json.load(f)
        carry = np.load(self.carry_path) if os.path.exists(self.carry_path) else np.empty(0, np.uint16)
        return state, carry

    def save(self, state, carry):
        os.makedirs(self.dir, exist_ok=True)
        _atomic_save_npy(self.carry_path, carry)
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f)
        os.replace(tmp, self.state_path)


def _atomic_save_npy(path, arr):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:  # a file handle stops np.save from appending another ".npy"
        np.save(f, arr)
    os.replace(tmp, path)


def shard_path(out_dir, idx):
    split = "val" if idx == 0 else "train"
    return os.path.join(out_dir, f"{SHARD_PREFIX}_{split}_{idx:06d}.npy")


# --------------------------------------------------------------------------- document sources


def iter_documents(args, skip):
    """Yield document strings, skipping the first `skip` (already tokenized)."""
    if args.text_files:
        files = sorted(glob.glob(args.text_files))
        assert files, f"no files match {args.text_files}"

        def gen():
            for path in files:
                with open(path, encoding="utf-8", errors="replace") as f:
                    text = f.read()
                # one document per blank-line-separated block
                for doc in text.split("\n\n"):
                    if doc.strip():
                        yield doc

        it = gen()
    else:
        from datasets import load_dataset

        # streaming=True: nothing but the parquet download cache touches the disk
        ds = load_dataset(args.dataset, name=args.subset, split="train", streaming=True)
        if skip:
            ds = ds.skip(skip)
            skip = 0
        it = (d["text"] for d in ds)
    return islice(it, skip, None)


def batched(it, n):
    while True:
        chunk = list(islice(it, n))
        if not chunk:
            return
        yield chunk


# --------------------------------------------------------------------------- main


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--subset", default="sample-10BT")
    p.add_argument("--text_files", default="", help="glob of local .txt files to use instead of the HF dataset")
    p.add_argument("--out_dir", default="edu_fineweb")
    p.add_argument("--shard_size", type=int, default=100_000_000, help="tokens per shard (100M = 200 MB)")
    p.add_argument("--max_tokens", type=int, default=2_000_000_000, help="stop after this many tokens (0 = no limit)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--batch_docs", type=int, default=256, help="documents per task sent to a worker")
    p.add_argument("--overwrite", action="store_true", help="delete existing shards and state, then start over")
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    progress = Progress(args.out_dir)
    if args.overwrite:
        for f in glob.glob(os.path.join(args.out_dir, f"{SHARD_PREFIX}_*.npy")):
            os.remove(f)
        for f in (progress.state_path, progress.carry_path):
            if os.path.exists(f):
                os.remove(f)

    state, carry = progress.load()
    if state["finished"]:
        print(f"already done: {state['shard_idx']} shards, {state['total_tokens']:,} tokens in {args.out_dir} "
              f"(use --overwrite to rebuild)")
        return
    if state["docs_done"]:
        print(f"resuming at shard {state['shard_idx']}, {state['docs_done']:,} docs / "
              f"{state['total_tokens']:,} tokens done, {len(carry):,} tokens carried over")

    max_tokens = args.max_tokens or None
    shard = np.empty(args.shard_size, dtype=np.uint16)
    fill = len(carry)
    shard[:fill] = carry
    docs_done = state["docs_done"]  # docs whose tokens are in written shards or in the carry
    in_flight = deque()  # (async result, n_docs), kept in order so resuming by doc count is exact
    max_in_flight = 4 * args.workers

    try:
        from tqdm import tqdm
        bar = tqdm(total=max_tokens, initial=state["total_tokens"] + fill, unit="tok", unit_scale=True)
    except ImportError:
        bar = None

    def target_reached():
        return max_tokens is not None and state["total_tokens"] >= max_tokens

    def take(tokens, n_docs):
        """Copy tokens into the current shard, writing out full shards as they fill."""
        nonlocal fill, docs_done
        docs_done += n_docs
        pos = 0
        while pos < len(tokens) and not target_reached():
            n = min(args.shard_size - fill, len(tokens) - pos)
            shard[fill:fill + n] = tokens[pos:pos + n]
            fill += n
            pos += n
            if bar is not None:
                bar.update(n)
            if fill == args.shard_size:
                _atomic_save_npy(shard_path(args.out_dir, state["shard_idx"]), shard)
                state["shard_idx"] += 1
                state["total_tokens"] += args.shard_size
                fill = 0
                # the rest of this batch becomes the carry; resume restarts after this batch's docs
                state["docs_done"] = docs_done
                progress.save(state, tokens[pos:])
        return pos == len(tokens)

    ctx = mp.get_context("spawn")  # spawn: safe with tokenizer threads and on macOS / Windows
    with ctx.Pool(args.workers, initializer=_init_worker) as pool:
        docs = iter_documents(args, skip=state["docs_done"])
        for batch in batched(docs, args.batch_docs):
            in_flight.append((pool.apply_async(tokenize_batch, (batch,)), len(batch)))
            if len(in_flight) >= max_in_flight:
                res, n = in_flight.popleft()
                take(res.get(), n)
            if target_reached():
                break
        while in_flight and not target_reached():
            res, n = in_flight.popleft()
            take(res.get(), n)
        pool.terminate()

    # the final partial shard (a dataset that doesn't divide evenly, or a small local corpus)
    if fill and not target_reached():
        _atomic_save_npy(shard_path(args.out_dir, state["shard_idx"]), shard[:fill].copy())
        state["shard_idx"] += 1
        state["total_tokens"] += fill
    state["finished"] = True
    state["docs_done"] = docs_done
    progress.save(state, np.empty(0, np.uint16))
    if bar is not None:
        bar.close()

    n_train = state["shard_idx"] - 1
    print(f"wrote {state['shard_idx']} shards ({n_train} train + 1 val), {state['total_tokens']:,} tokens -> {args.out_dir}")
    if n_train < 1:
        print("warning: only a validation shard was written; prepare more tokens or lower --shard_size")


if __name__ == "__main__":
    main()
