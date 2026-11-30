# llm-from-scratch

A GPT trained from scratch with an efficient, modern training setup.

## Layout

- `models/gpt.py`: one GPT model with switchable components, so GPT-2 and a modern decoder can be compared at the same size
  (see the table below). `--preset gpt2` or `--preset modern` picks a whole set.
- `data/prepare_data.py`: streams FineWeb-Edu, tokenizes it with a process pool and writes uint16 shards (resumable).
  `data/prepare_data.ipynb` is the original notebook version.
- `data/dataloader.py`: memory-mapped shard loader (DDP aware, resumable) and a synthetic loader for tests.
- `train_gpt.py`: the training loop.
- `benchmark.py`: GPT-2 vs modern head-to-head, per-upgrade ablations and a throughput ladder, exported to `results/benchmark.json` + plots.

## Data

```bash
uv run python data/prepare_data.py                  # 2B tokens of FineWeb-Edu sample-10BT -> edu_fineweb/ (~4 GB)
uv run python data/prepare_data.py --max_tokens 0   # all ~10B tokens
```

Shard 0 (`edufineweb_val_000000.npy`) is the validation split; the rest are training shards of 100M tokens.
If it stops, run the same command again and it continues from the last finished shard.

## Training

```bash
# single GPU
uv run python train_gpt.py --data_dir edu_fineweb

# 8 GPUs
uv run torchrun --standalone --nproc_per_node=8 train_gpt.py

# Muon for hidden matrices + AdamW for the rest, with a warmup-stable-decay schedule
uv run python train_gpt.py --optimizer muon --lr_schedule wsd

# CPU smoke test, no dataset needed
uv run python train_gpt.py --data synthetic --device cpu --compile false \
  --n_layer 2 --n_embd 64 --n_attn_head 4 --context_window 64 \
  --batch_size 4 --total_batch_size 512 --max_steps 20
```

Every field in `TrainConfig` and `GPTConfig` can be overridden as `--name value`. Run with `--help` to list them.
Checkpoints go to `checkpoints/latest.pt`; add `--resume true` to continue a run, including the data position.

Efficiency features: FlashAttention (SDPA), bf16 autocast (fp16 + GradScaler fallback), TF32, `torch.compile`,
fused AdamW or Muon, gradient accumulation with a single DDP all-reduce per step, pinned non-blocking data copies,
and a vocab padded to 50304. The log reports tokens/s and MFU (set `--peak_flops` for your GPU).

## Architecture options

| flag | GPT-2 (`--preset gpt2`, default) | modern (`--preset modern`) |
|---|---|---|
| `--pos_emb` | `learned` absolute table | `rope` (rotary) |
| `--norm` | `layernorm` | `rmsnorm` |
| `--mlp` | `gelu`, 4x hidden | `swiglu`, hidden sized to keep the same params |
| `--n_kv_head` | `0` (= `n_attn_head`, MHA) | `4` (GQA) |
| `--qk_norm` | `false` | `true` |
| `--bias` | `true` | `false` |

`--attn_impl sdpa` (default, FlashAttention on CUDA with bf16) or `manual` (explicit T x T softmax, for the baseline).
Explicit flags override the preset, e.g. `--preset modern --n_kv_head 12` for modern without GQA.
`--tf32 false` gives strict fp32 matmuls. `--metrics_path run.jsonl` writes JSON-lines logs.

## Benchmark: GPT-2 vs modern

```bash
uv run python benchmark.py --suite all          # throughput ladder, ablations, head-to-head, report
uv run python benchmark.py --dry_run            # print every command first
python benchmark.py --smoke --out results_smoke # tiny CPU run of the whole pipeline
```

Both headline runs are ~124M params, see the same FineWeb-Edu tokens in the same order with the same batch
(0.5M tokens), LR schedule and val set. The baseline is GPT-2 as published: fp32, plain attention, eager PyTorch,
AdamW. The modern run adds bf16, FlashAttention, `torch.compile`, Muon, RoPE, RMSNorm, SwiGLU, GQA and QK-norm.
Ablations (250M tokens each, on the fast systems stack) add one change at a time to the GPT-2 architecture.
Default budget is 1B tokens per headline run; on one H100 at ~$3/h the full suite is roughly $20 to $40,
mostly the fp32 baseline. Everything resumes after an interruption.

Output: `results/benchmark.json` (curves of val loss vs training time and tokens, tokens/s, peak memory,
cost, ablation deltas, throughput ladder, text samples), `results/plots/*.png` and `results/samples.md`.

To try a new architecture, change `build_model` in `train_gpt.py`. The trainer only needs
`forward(idx, targets) -> (logits, loss)` and `flops_per_token()`.
