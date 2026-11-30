"""Efficient GPT pretraining loop.

Single GPU:    python train_gpt.py
Multi-GPU:     torchrun --standalone --nproc_per_node=8 train_gpt.py
CPU smoke test (no dataset needed):
    python train_gpt.py --data synthetic --device cpu --compile false \
        --n_layer 2 --n_embd 64 --n_attn_head 4 --context_window 64 \
        --batch_size 4 --total_batch_size 512 --max_steps 20

Every field of TrainConfig and GPTConfig below can be overridden with --name value.
`--preset gpt2` or `--preset modern` sets all architecture switches at once
(see models/gpt.py); flags given explicitly still win over the preset.
`--metrics_path run.jsonl` writes machine-readable logs (used by benchmark.py).

What makes it fast:
  * FlashAttention through F.scaled_dot_product_attention (in models/gpt.py)
  * bf16 autocast (fp16 + GradScaler fallback on older GPUs), TF32 matmuls
  * torch.compile on the whole model
  * fused AdamW, or Muon for hidden matrices + AdamW for the rest
  * gradient accumulation to reach a large token batch on few GPUs, with the
    DDP all-reduce only on the last micro-step
  * memory-mapped shards and pinned, non-blocking host->GPU copies
  * vocab padded to a multiple of 128

The model only has to implement forward(idx, targets) -> (logits, loss), so new
architectures plug in by changing `build_model`.
"""

import argparse
import dataclasses
import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from data.dataloader import ShardDataLoader, SyntheticDataLoader
from models.gpt import GPT, GPTConfig

# Fixed prompts so samples from different runs are directly comparable.
SAMPLE_PROMPTS = [
    "The most important thing to know about photosynthesis is",
    "In 1969, the first humans",
    "Here is a simple way to explain gravity to a child:",
]


@dataclass
class TrainConfig:
    preset: str = ""  # "gpt2" or "modern": architecture preset applied before explicit flags
    # data
    data: str = "shards"  # "shards" or "synthetic"
    data_dir: str = "edu_fineweb"
    batch_size: int = 16  # micro-batch size per GPU (sequences)
    total_batch_size: int = 524_288  # tokens per optimizer step (~0.5M, as in GPT-3 small); reached with grad accumulation
    # optimisation
    optimizer: str = "adamw"  # "adamw" or "muon" (Muon on hidden matrices, AdamW on embeddings / head / gains / biases)
    max_lr: float = 6e-4
    min_lr_ratio: float = 0.1  # final LR = max_lr * min_lr_ratio
    warmup_steps: int = 715
    max_steps: int = 19_073  # ~10B tokens at 0.5M tokens/step
    lr_schedule: str = "cosine"  # "cosine" or "wsd" (warmup-stable-decay)
    decay_frac: float = 0.2  # wsd only: fraction of steps spent decaying at the end
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0  # 0 disables
    # system
    device: str = "auto"  # "auto", "cuda", "mps" or "cpu"
    dtype: str = "auto"  # "auto", "bfloat16", "float16" or "float32"
    compile: bool = True
    tf32: bool = True  # allow TF32 tensor cores for fp32 matmuls (PyTorch's own default is off)
    seed: int = 1337
    # eval / logging / checkpoints
    eval_interval: int = 250
    eval_steps: int = 20
    log_interval: int = 10
    sample_interval: int = 0  # print a text sample every N steps and at the end (0 = off; needs tiktoken)
    sample_tokens: int = 48  # tokens generated per sample prompt
    metrics_path: str = ""  # append JSON-lines metrics here (step / eval / sample / final records)
    out_dir: str = "checkpoints"
    ckpt_interval: int = 1000  # 0 = only at the end
    resume: bool = False  # resume from out_dir/latest.pt
    peak_flops: float = 989e12  # per-GPU peak for MFU (H100 SXM bf16 dense); A100 = 312e12


# --------------------------------------------------------------------------- setup


def parse_args(argv=None):
    """Build a CLI from the two config dataclasses so every field is overridable.

    Order of precedence: explicit flag > --preset > dataclass default."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for cls in (TrainConfig, GPTConfig):
        for f in dataclasses.fields(cls):
            if f.type in (bool, "bool"):
                typ = lambda s: s.lower() in ("1", "true", "yes")
            else:
                typ = {"int": int, "float": float, "str": str}.get(f.type, f.type) if isinstance(f.type, str) else f.type
            parser.add_argument(f"--{f.name}", type=typ, default=argparse.SUPPRESS, help=f"(default: {f.default})")
    given = vars(parser.parse_args(argv))
    train_cfg = TrainConfig(**{k: v for k, v in given.items() if k in {f.name for f in dataclasses.fields(TrainConfig)}})
    model_kw = {k: v for k, v in given.items() if k in {f.name for f in dataclasses.fields(GPTConfig)}}
    if train_cfg.preset:
        model_cfg = GPTConfig.from_preset(train_cfg.preset, **model_kw)
    else:
        model_cfg = GPTConfig(**model_kw)
    return train_cfg, model_cfg


def setup_distributed(cfg):
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        assert torch.cuda.is_available(), "DDP here assumes CUDA"
        dist.init_process_group(backend="nccl")
        rank, local_rank, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
    else:
        rank, world = 0, 1
        if cfg.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            device = cfg.device
    return ddp, rank, world, device


def pick_dtype(cfg, device_type):
    if cfg.dtype != "auto":
        return getattr(torch, cfg.dtype)
    if device_type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def build_model(model_cfg):
    """Swap this out to train a different architecture."""
    return GPT(model_cfg)


def build_optimizers(model, cfg, device_type):
    """Returns a list of optimizers that are stepped together.

    Weight decay goes only on matrices; biases and norm gains are not decayed.
    With --optimizer muon, the 2D hidden-layer matrices use Muon (orthogonalised
    momentum, as in modded-nanoGPT) and everything else, including embeddings and the
    output head, stays on AdamW. Muon uses adjust_lr_fn="match_rms_adamw" so both
    share one learning rate and schedule.
    """
    seen, matrices, embeds, vectors = set(), [], [], []
    embed_ids = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    head = getattr(model, "lm_head", None)
    if head is not None:
        embed_ids.add(id(head.weight))
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue  # tied weights appear once
        seen.add(id(p))
        if id(p) in embed_ids:
            embeds.append(p)
        elif p.dim() >= 2:
            matrices.append(p)
        else:
            vectors.append(p)

    fused = device_type == "cuda"
    adam_kw = dict(lr=cfg.max_lr, betas=(cfg.beta1, cfg.beta2), eps=1e-8, fused=fused)
    if cfg.optimizer == "adamw":
        groups = [
            {"params": matrices + embeds, "weight_decay": cfg.weight_decay},
            {"params": vectors, "weight_decay": 0.0},
        ]
        return [torch.optim.AdamW(groups, **adam_kw)]
    if cfg.optimizer == "muon":
        muon = torch.optim.Muon(matrices, lr=cfg.max_lr, weight_decay=cfg.weight_decay, adjust_lr_fn="match_rms_adamw")
        adam = torch.optim.AdamW(
            [{"params": embeds, "weight_decay": cfg.weight_decay}, {"params": vectors, "weight_decay": 0.0}], **adam_kw
        )
        return [muon, adam]
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


def get_lr(step, cfg):
    min_lr = cfg.max_lr * cfg.min_lr_ratio
    if step < cfg.warmup_steps:
        return cfg.max_lr * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return min_lr
    if cfg.lr_schedule == "wsd":
        decay_start = int(cfg.max_steps * (1 - cfg.decay_frac))
        if step < decay_start:
            return cfg.max_lr
        frac = (step - decay_start) / max(1, cfg.max_steps - decay_start)
        return cfg.max_lr - frac * (cfg.max_lr - min_lr)
    frac = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * frac)) * (cfg.max_lr - min_lr)


# --------------------------------------------------------------------------- main


def main(argv=None):
    cfg, model_cfg = parse_args(argv)
    ddp, rank, world, device = setup_distributed(cfg)
    master = rank == 0
    device_type = "cuda" if device.startswith("cuda") else device
    log = print if master else (lambda *a, **k: None)

    torch.manual_seed(cfg.seed + rank)
    # TF32 for any fp32 matmuls that remain (about 8x faster than full fp32 on Ampere+).
    # A strict fp32 baseline turns this off with --tf32 false.
    torch.set_float32_matmul_precision("high" if cfg.tf32 else "highest")
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
        torch.backends.cudnn.allow_tf32 = cfg.tf32

    dtype = pick_dtype(cfg, device_type)
    autocast = (
        torch.autocast(device_type=device_type, dtype=dtype)
        if dtype != torch.float32 else nullcontext()
    )
    # bf16 has fp32's range, so only fp16 needs loss scaling
    scaler = torch.amp.GradScaler(device_type, enabled=(dtype == torch.float16))

    # batch geometry
    T = model_cfg.context_window
    tokens_per_micro = cfg.batch_size * T * world
    assert cfg.total_batch_size % tokens_per_micro == 0, (
        f"total_batch_size {cfg.total_batch_size} must be divisible by batch_size*context_window*world = {tokens_per_micro}"
    )
    grad_accum = cfg.total_batch_size // tokens_per_micro
    log(f"device={device} dtype={dtype} tf32={cfg.tf32} world={world} grad_accum={grad_accum} tokens/step={cfg.total_batch_size:,}")
    log(f"model: {model_cfg}")

    # data
    if cfg.data == "synthetic":
        mk = lambda split, seed: SyntheticDataLoader(cfg.batch_size, T, model_cfg.vocab_size, device=device, seed=seed)
        train_loader, val_loader = mk("train", cfg.seed + rank), mk("val", 10_000 + rank)
    else:
        mk = lambda split: ShardDataLoader(cfg.data_dir, split, cfg.batch_size, T, rank, world, device)
        train_loader, val_loader = mk("train"), mk("val")

    # model
    model = build_model(model_cfg).to(device)
    n_params = model.num_params()
    log(f"model params: {n_params / 1e6:.1f}M")
    raw_model = model
    optimizers = build_optimizers(raw_model, cfg, device_type)

    start_step, train_time = 0, 0.0
    ckpt_path = os.path.join(cfg.out_dir, "latest.pt")
    if cfg.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        raw_model.load_state_dict(ckpt["model"])
        for opt, state in zip(optimizers, ckpt["optimizers"]):
            opt.load_state_dict(state)
        train_loader.load_state(ckpt["train_loader"])
        start_step = ckpt["step"] + 1
        train_time = ckpt.get("train_time", 0.0)
        log(f"resumed from {ckpt_path} at step {start_step}")

    if cfg.compile:
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])])

    flops_per_step = raw_model.flops_per_token() * cfg.total_batch_size
    if device_type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    metrics_file = None
    if master and cfg.metrics_path:
        os.makedirs(os.path.dirname(cfg.metrics_path) or ".", exist_ok=True)
        metrics_file = open(cfg.metrics_path, "a")

    def record(kind, **fields):
        """One JSON object per line. `train_time_s` counts optimisation steps only
        (compile time included, eval and sampling excluded), so runs compare fairly."""
        if metrics_file is None:
            return
        metrics_file.write(json.dumps({"type": kind, **fields}) + "\n")
        metrics_file.flush()

    if start_step == 0:
        record(
            "config", params=n_params, device=device, dtype=str(dtype).replace("torch.", ""), world=world,
            gpu=torch.cuda.get_device_name(device) if device_type == "cuda" else device,
            train_config=dataclasses.asdict(cfg), model_config=dataclasses.asdict(model_cfg),
        )

    def evaluate():
        model.eval()
        val_loader.reset()
        total = torch.zeros((), device=device)
        with torch.no_grad():
            for _ in range(cfg.eval_steps):
                x, y = val_loader.next_batch()
                with autocast:
                    _, loss = model(x, y)
                total += loss.detach()
        total /= cfg.eval_steps
        if ddp:
            dist.all_reduce(total, op=dist.ReduceOp.AVG)
        model.train()
        return total.item()

    def run_eval(step):
        val = evaluate()
        log(f"step {step:6d} | val loss {val:.4f}")
        record("eval", step=step, tokens=step * cfg.total_batch_size, train_time_s=train_time, val_loss=val)

    def save(step):
        if not master:
            return
        os.makedirs(cfg.out_dir, exist_ok=True)
        ckpt = {
            "model": raw_model.state_dict(),
            "optimizers": [o.state_dict() for o in optimizers],
            "train_loader": train_loader.state_dict(),
            "step": step,
            "train_time": train_time,
            "train_config": dataclasses.asdict(cfg),
            "model_config": dataclasses.asdict(model_cfg),
        }
        tmp = ckpt_path + ".tmp"
        torch.save(ckpt, tmp)
        os.replace(tmp, ckpt_path)  # atomic, so a crash mid-save never corrupts latest.pt

    def sample(step):
        if not master:
            return
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        raw_model.eval()
        for i, prompt in enumerate(SAMPLE_PROMPTS):
            # same seed for every run, so two models are sampled with the same random draws
            gen = torch.Generator().manual_seed(1234 + i)
            idx = torch.tensor([enc.encode(prompt)], device=device)
            with autocast:
                out = raw_model.generate(idx, cfg.sample_tokens, temperature=0.8, top_k=50, generator=gen)
            text = enc.decode([t for t in out[0].tolist() if t < enc.n_vocab])
            log(f"sample @ {step}: {text!r}")
            record("sample", step=step, tokens=step * cfg.total_batch_size, prompt=prompt, text=text)
        raw_model.train()

    model.train()
    for step in range(start_step, cfg.max_steps):
        # val loss at `step` = after `step` optimizer updates
        if cfg.eval_interval and step % cfg.eval_interval == 0:
            run_eval(step)
        if cfg.sample_interval and step > 0 and step % cfg.sample_interval == 0:
            sample(step)
        t0 = time.perf_counter()

        # ---- forward / backward with gradient accumulation
        loss_accum = torch.zeros((), device=device)
        for micro in range(grad_accum):
            x, y = train_loader.next_batch()
            # all-reduce gradients only on the last micro-step
            sync = nullcontext() if (not ddp or micro == grad_accum - 1) else model.no_sync()
            with sync:
                with autocast:
                    _, loss = model(x, y)
                loss = loss / grad_accum
                loss_accum += loss.detach()
                scaler.scale(loss).backward()
        if ddp:
            dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)

        # ---- optimizer step
        lr = get_lr(step, cfg)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = lr
            scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip if cfg.grad_clip > 0 else float("inf"))
        for opt in optimizers:
            scaler.step(opt)
        scaler.update()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        if device_type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        train_time += dt

        tok_s = cfg.total_batch_size / dt
        loss_val = loss_accum.item()
        record("step", step=step, tokens=(step + 1) * cfg.total_batch_size, train_time_s=train_time,
               loss=loss_val, lr=lr, dt=dt, tok_s=tok_s)
        if step % cfg.log_interval == 0 or step == cfg.max_steps - 1:
            mfu = flops_per_step / dt / (cfg.peak_flops * world) if device_type == "cuda" else 0.0
            log(
                f"step {step:6d} | loss {loss_val:.4f} | lr {lr:.2e} | norm {norm.item():.3f} "
                f"| {dt * 1000:.0f} ms | {tok_s:,.0f} tok/s | MFU {mfu * 100:.1f}%"
            )

        if (cfg.ckpt_interval and step > 0 and step % cfg.ckpt_interval == 0) or step == cfg.max_steps - 1:
            save(step)

    # final evaluation and samples after the last update
    final_val = None
    if cfg.eval_interval:
        final_val = evaluate()
        log(f"step {cfg.max_steps:6d} | val loss {final_val:.4f} (final)")
        record("eval", step=cfg.max_steps, tokens=cfg.max_steps * cfg.total_batch_size,
               train_time_s=train_time, val_loss=final_val)
    if cfg.sample_interval:
        sample(cfg.max_steps)
    peak_mem = torch.cuda.max_memory_allocated(device) / 1e9 if device_type == "cuda" else None
    record("final", step=cfg.max_steps, tokens=cfg.max_steps * cfg.total_batch_size, train_time_s=train_time,
           val_loss=final_val, peak_mem_gb=peak_mem, params=n_params)
    if metrics_file is not None:
        metrics_file.close()

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
