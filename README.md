# llm-from-scratch

A GPT trained from scratch with an efficient, modern training setup.

## Layout

- `models/gpt.py`: the GPT-2 style model (FlashAttention via `F.scaled_dot_product_attention`, tied embeddings, GPT-2 init).
- `data/prepare_data.ipynb`: tokenizes FineWeb-Edu into uint16 shards.
- `data/dataloader.py`: memory-mapped shard loader (DDP aware, resumable) and a synthetic loader for tests.
- `train_gpt.py`: the training loop.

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

To try a new architecture, change `build_model` in `train_gpt.py`. The trainer only needs
`forward(idx, targets) -> (logits, loss)` and `flops_per_token()`.
