"""Head-to-head benchmark: GPT-2 (2019 recipe) vs a modern, efficient recipe at ~124M params.

Three suites, all on the same data, token budget, batch and LR schedule:

  headline    two full runs.
              gpt2:   learned positions, LayerNorm, GELU, MHA, biases | fp32 (no TF32),
                      plain T x T attention, eager PyTorch | AdamW
              modern: RoPE, RMSNorm, SwiGLU, GQA, QK-norm, no biases | bf16 autocast,
                      FlashAttention (SDPA), torch.compile | Muon + AdamW
              -> val loss vs wall-clock and vs tokens, tokens/s, peak memory, cost, text samples.

  ablation    what each architecture / optimiser change buys on its own. Every run uses the
              fast systems stack (bf16 + FlashAttention + compile) so it is cheap, starts from
              the GPT-2 architecture and adds exactly one change. Shorter budget (--ablation_tokens).

  throughput  what each systems change buys in speed and memory, as a cumulative ladder
              (fp32 -> +TF32 -> +bf16 -> +FlashAttention -> +compile -> +modern arch -> +Muon).
              A few dozen steps each on synthetic tokens, so it needs no dataset.

Usage (one H100):

    uv run python data/prepare_data.py                        # ~2B tokens of FineWeb-Edu, once
    uv run python benchmark.py --suite all                    # throughput, ablation, headline, report
    uv run python benchmark.py --suite headline --tokens 2e9  # just the head-to-head, bigger budget
    uv run python benchmark.py --suite report                 # rebuild results/benchmark.json + plots
    uv run python benchmark.py --dry_run                      # print the commands, run nothing

CPU smoke test of the whole pipeline (tiny model, a few steps, synthetic data):

    python benchmark.py --smoke --out results_smoke

Everything is resumable: each run checkpoints, a finished run is skipped, and an
interrupted one continues from its last checkpoint. Re-run the same command after a
preemption. Outputs go to --out (default results/):

    <out>/<suite>/<run>/metrics.jsonl   raw per-step / eval / sample records from train_gpt.py
    <out>/benchmark.json                everything the showcase page needs (schema below)
    <out>/plots/*.png                   loss vs time, loss vs tokens, ablation and throughput bars
    <out>/samples.md                    side-by-side text samples

Rough budget on one H100 SXM at the defaults (1B headline tokens, 250M per ablation):
the fp32 baseline dominates at several hours; the modern run, all 9 ablations and the
throughput ladder add roughly 1.5 to 2 hours. At ~$3/h that is about $20 to $40.
Pass --baseline_tf32 true to make the baseline cheaper (and a weaker straw man).
"""

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------- run definitions

# systems stacks (speed knobs; they should not change what the model learns)
SLOW_SYSTEMS = dict(dtype="float32", tf32=False, attn_impl="manual", compile=False)
FAST_SYSTEMS = dict(dtype="bfloat16", tf32=True, attn_impl="sdpa", compile=True)

GPT2_ARCH = dict(preset="gpt2")
MODERN_ARCH = dict(preset="modern")


def headline_runs(args):
    slow = dict(SLOW_SYSTEMS, tf32=args.baseline_tf32)
    return [
        ("gpt2", "GPT-2 baseline", dict(**GPT2_ARCH, **slow, optimizer="adamw")),
        ("modern", "Modern", dict(**MODERN_ARCH, **FAST_SYSTEMS, optimizer="muon")),
    ]


def ablation_runs(args):
    base = dict(**GPT2_ARCH, **FAST_SYSTEMS, optimizer="adamw")
    one = lambda **kw: dict(base, **kw)
    return [
        ("base", "GPT-2 arch (fast systems)", base),
        ("rope", "+ RoPE", one(pos_emb="rope")),
        ("rmsnorm", "+ RMSNorm", one(norm="rmsnorm")),
        ("swiglu", "+ SwiGLU", one(mlp="swiglu")),
        ("gqa", "+ GQA (4 kv heads)", one(n_kv_head=4)),
        ("qk_norm", "+ QK-norm", one(qk_norm=True)),
        ("no_bias", "+ no biases", one(bias=False)),
        ("muon", "+ Muon", one(optimizer="muon")),
        ("modern", "All of the above", dict(**MODERN_ARCH, **FAST_SYSTEMS, optimizer="muon")),
    ]


def throughput_runs(args):
    slow = dict(**GPT2_ARCH, optimizer="adamw", **SLOW_SYSTEMS)
    ladder = [
        ("fp32", "fp32, plain attention", {}),
        ("tf32", "+ TF32 matmuls", dict(tf32=True)),
        ("bf16", "+ bf16 autocast", dict(dtype="bfloat16")),
        ("flash", "+ FlashAttention (SDPA)", dict(attn_impl="sdpa")),
        ("compile", "+ torch.compile", dict(compile=True)),
        ("modern_arch", "+ modern architecture", dict(preset="modern")),
        ("muon", "+ Muon", dict(optimizer="muon")),
    ]
    runs, cur = [], dict(slow)
    for name, label, change in ladder:
        cur = dict(cur, **change)
        runs.append((name, label, dict(cur)))
    return runs


SUITES = {"headline": headline_runs, "ablation": ablation_runs, "throughput": throughput_runs}


# --------------------------------------------------------------------------- command building


def run_flags(args, suite, flags):
    """Full train_gpt.py flag set for one run: shared settings + the run's own flags."""
    T = args.context_window
    if suite == "throughput":
        total_batch = args.batch_size * T  # one micro-batch per step: we only time steps
        steps = args.throughput_steps
        common = dict(data="synthetic", eval_interval=0, sample_interval=0, ckpt_interval=0,
                      warmup_steps=max(1, steps // 4))
    else:
        total_batch = args.total_batch_size
        tokens = args.tokens if suite == "headline" else args.ablation_tokens
        steps = max(1, round(tokens / total_batch))
        common = dict(
            data=args.data, data_dir=args.data_dir,
            warmup_steps=max(1, round(args.warmup_frac * steps)),
            eval_interval=max(1, steps // args.n_evals), eval_steps=args.eval_steps,
            sample_interval=(max(1, steps // 2) if suite == "headline" else 0), sample_tokens=args.sample_tokens,
            ckpt_interval=max(1, steps // 10), resume=True,
        )
    out = dict(
        context_window=T, n_layer=args.n_layer, n_embd=args.n_embd, n_attn_head=args.n_attn_head,
        batch_size=args.batch_size, total_batch_size=total_batch, max_steps=steps,
        max_lr=args.max_lr, lr_schedule="cosine", device=args.device, seed=args.seed,
        log_interval=args.log_interval, peak_flops=args.peak_flops,
        **common,
    )
    out.update(flags)
    if args.no_compile:
        out["compile"] = False
    if args.device == "cpu":
        # CPU smoke tests: no bf16 / compile toolchain assumptions
        out.update(dtype="float32", compile=False)
    return out


def to_argv(flags):
    argv = []
    for k, v in flags.items():
        argv += [f"--{k}", str(v)]
    return argv


def run_dir(args, suite, name):
    return os.path.join(args.out, suite, name)


def read_metrics(path):
    """Parse metrics.jsonl, keeping the last record per (type, step[, prompt]) so a resumed
    run's re-done steps replace the ones logged before the crash."""
    recs, config = {}, None
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off by a crash
            if r["type"] == "config":
                config = r
                continue
            recs[(r["type"], r.get("step"), r.get("prompt"))] = r
    by_type = {}
    for (kind, _, _), r in sorted(recs.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):  # stable: prompt order kept
        by_type.setdefault(kind, []).append(r)
    return {"config": config, **by_type}


def run_one(args, suite, name, label, flags):
    d = run_dir(args, suite, name)
    metrics_path = os.path.join(d, "metrics.jsonl")
    m = read_metrics(metrics_path)
    if m and m.get("final"):
        print(f"[{suite}/{name}] done already, skipping")
        return
    full = run_flags(args, suite, flags)
    full.update(metrics_path=metrics_path, out_dir=os.path.join(d, "ckpt"))
    cmd = [sys.executable, os.path.join(HERE, "train_gpt.py"), *to_argv(full)]
    print(f"\n[{suite}/{name}] {label}\n  " + " ".join(cmd), flush=True)
    if args.dry_run:
        return
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(d, "train.log"), "a") as logf:
        proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            logf.write(line)
            if args.verbose or "val loss" in line or "Error" in line or "error" in line:
                print(f"  {line}", end="", flush=True)
        rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"[{suite}/{name}] failed with exit code {rc}; see {d}/train.log")
    with open(os.path.join(d, "wall_time.json"), "w") as f:
        json.dump({"wall_time_s": time.time() - t0}, f)
    if not args.keep_checkpoints:
        shutil.rmtree(os.path.join(d, "ckpt"), ignore_errors=True)


# --------------------------------------------------------------------------- report


def time_to_loss(curve, target):
    """Train seconds at which a val-loss curve first reaches `target` (linear interpolation)."""
    prev = None
    for p in curve:
        if p["val_loss"] <= target:
            if prev is None:
                return p["time_s"]
            frac = (prev["val_loss"] - target) / max(1e-12, prev["val_loss"] - p["val_loss"])
            return prev["time_s"] + frac * (p["time_s"] - prev["time_s"])
        prev = p
    return None


def summarise_run(args, suite, name, label):
    m = read_metrics(os.path.join(run_dir(args, suite, name), "metrics.jsonl"))
    if not m or not m.get("final"):
        return None
    final, cfg = m["final"][-1], m["config"] or {}
    steps = m.get("step", [])
    # median step throughput, skipping the first few steps (compile, cudnn autotune, warm caches)
    skip = min(len(steps) // 4, 5) if suite != "throughput" else min(len(steps) // 3, 10)
    tok_s = statistics.median(s["tok_s"] for s in steps[skip:]) if steps[skip:] else None
    curve = [{"step": e["step"], "tokens": e["tokens"], "time_s": round(e["train_time_s"], 2),
              "val_loss": round(e["val_loss"], 4)} for e in m.get("eval", [])]
    wall = None
    wt = os.path.join(run_dir(args, suite, name), "wall_time.json")
    if os.path.exists(wt):
        with open(wt) as f:
            wall = json.load(f)["wall_time_s"]
    train_h = final["train_time_s"] / 3600
    return {
        "name": name,
        "label": label,
        "params": final.get("params"),
        "gpu": cfg.get("gpu"),
        "tokens": final["tokens"],
        "steps": final["step"],
        "train_time_s": round(final["train_time_s"], 1),
        "wall_time_s": round(wall, 1) if wall else None,
        "tokens_per_s": round(tok_s) if tok_s else None,
        "peak_mem_gb": round(final["peak_mem_gb"], 2) if final.get("peak_mem_gb") is not None else None,
        "final_val_loss": round(final["val_loss"], 4) if final.get("val_loss") is not None else None,
        "cost_usd": round(train_h * args.gpu_hourly_usd, 2),
        "train_config": (cfg.get("train_config") or {}),
        "model_config": (cfg.get("model_config") or {}),
        "curve": curve,
        "samples": [{"step": s["step"], "prompt": s["prompt"], "text": s["text"]} for s in m.get("sample", [])],
    }


def build_report(args):
    report = {
        "schema": "llm-from-scratch/benchmark@1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu_hourly_usd": args.gpu_hourly_usd,
        "settings": {
            "headline_tokens": args.tokens, "ablation_tokens": args.ablation_tokens,
            "total_batch_size": args.total_batch_size, "context_window": args.context_window,
            "n_layer": args.n_layer, "n_embd": args.n_embd, "n_attn_head": args.n_attn_head,
        },
    }
    for suite, fn in SUITES.items():
        rows = [summarise_run(args, suite, n, l) for n, l, _ in fn(args)]
        report[suite] = [r for r in rows if r]

    # headline comparison
    runs = {r["name"]: r for r in report["headline"]}
    if "gpt2" in runs and "modern" in runs:
        b, m = runs["gpt2"], runs["modern"]
        target = b["final_val_loss"]
        t_match = time_to_loss(m["curve"], target) if target is not None else None
        report["comparison"] = {
            "baseline_final_val_loss": b["final_val_loss"],
            "modern_final_val_loss": m["final_val_loss"],
            "val_loss_delta": round(m["final_val_loss"] - b["final_val_loss"], 4),
            "throughput_speedup": round(m["tokens_per_s"] / b["tokens_per_s"], 2) if b["tokens_per_s"] else None,
            "modern_time_to_baseline_loss_s": round(t_match, 1) if t_match else None,
            "time_to_baseline_loss_speedup": round(b["train_time_s"] / t_match, 2) if t_match else None,
            "memory_ratio": round(m["peak_mem_gb"] / b["peak_mem_gb"], 2) if b["peak_mem_gb"] and m["peak_mem_gb"] else None,
            "cost_ratio": round(m["train_time_s"] / b["train_time_s"], 3) if b["train_time_s"] else None,
        }

    # ablation deltas vs the GPT-2-architecture run
    base = next((r for r in report["ablation"] if r["name"] == "base"), None)
    for r in report["ablation"]:
        r.pop("samples", None)
        if base and r["final_val_loss"] is not None and base["final_val_loss"] is not None:
            r["val_loss_delta_vs_base"] = round(r["final_val_loss"] - base["final_val_loss"], 4)

    # throughput ladder: speedup vs the first rung; curves / samples are empty there
    first = report["throughput"][0] if report["throughput"] else None
    for r in report["throughput"]:
        for k in ("curve", "samples", "final_val_loss"):
            r.pop(k, None)
        if first and first["tokens_per_s"] and r["tokens_per_s"]:
            r["speedup_vs_fp32"] = round(r["tokens_per_s"] / first["tokens_per_s"], 2)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "benchmark.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {path}")
    write_samples_md(args, report)
    make_plots(args, report)
    print_summary(report)
    return report


def write_samples_md(args, report):
    runs = report["headline"]
    if not runs or not any(r["samples"] for r in runs):
        return
    lines = ["# Text samples, same prompts and same random seed\n"]
    steps = sorted({s["step"] for r in runs for s in r["samples"]})
    prompts = []
    for r in runs:
        for s in r["samples"]:
            if s["prompt"] not in prompts:
                prompts.append(s["prompt"])
    for step in steps:
        lines.append(f"\n## Step {step:,}\n")
        for prompt in prompts:
            lines.append(f"\n**Prompt:** {prompt}\n")
            for r in runs:
                text = next((s["text"] for s in r["samples"] if s["step"] == step and s["prompt"] == prompt), None)
                if text is not None:
                    body = text.replace("\n", " ")
                    lines.append(f"- **{r['label']}:** {body}")
    path = os.path.join(args.out, "samples.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


# categorical slots 1 and 2 of the reference data-viz palette (light mode); text in neutral inks
SERIES = {"gpt2": "#f47230", "modern": "#257de0"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def make_plots(args, report):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plots (benchmark.json has everything)")
        return
    plot_dir = os.path.join(args.out, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    def style(ax, title, xlabel, ylabel):
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.set_xlabel(xlabel, color=INK_2)
        ax.set_ylabel(ylabel, color=INK_2)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK_2)

    # loss vs wall-clock and vs tokens (two charts, never a dual axis)
    for key, xlabel, fname, scale in (
        ("time_s", "training time (minutes)", "loss_vs_time.png", 1 / 60),
        ("tokens", "tokens seen (millions)", "loss_vs_tokens.png", 1e-6),
    ):
        runs = [r for r in report["headline"] if r["curve"]]
        if not runs:
            break
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
        for r in runs:
            pts = [p for p in r["curve"] if p["step"] > 0] or r["curve"]
            xs, ys = [p[key] * scale for p in pts], [p["val_loss"] for p in pts]
            ax.plot(xs, ys, color=SERIES.get(r["name"], INK), linewidth=2, label=f"{r['label']} (final {ys[-1]:.3f})")
        style(ax, f"Validation loss vs {xlabel.split(' (')[0]}", xlabel, "val loss")
        ax.legend(frameon=False, labelcolor=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, fname))
        plt.close(fig)

    def hbar(rows, value_key, fname, title, xlabel, fmt, ref=None):
        rows = [r for r in rows if r.get(value_key) is not None]
        if not rows:
            return
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.2), dpi=150)
        ys = list(range(len(rows)))[::-1]
        vals = [r[value_key] for r in rows]
        ax.barh(ys, vals, color="#257de0", height=0.6)
        if ref is not None:
            ax.axvline(ref, color=INK_2, linewidth=1)
        ax.set_yticks(ys, [r["label"] for r in rows], color=INK)
        for y, v in zip(ys, vals):
            ax.annotate(fmt(v), (v, y), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                        ha="left" if v >= 0 else "right", va="center", fontsize=8, color=INK)
        style(ax, title, xlabel, "")
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.18)  # room for the value labels at both ends
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, fname))
        plt.close(fig)

    abl = [r for r in report["ablation"] if r["name"] != "base"]
    hbar(abl, "val_loss_delta_vs_base", "ablation.png",
         "Change in final val loss vs GPT-2 architecture (lower is better)", "val loss delta", lambda v: f"{v:+.3f}", ref=0)
    hbar(report["throughput"], "tokens_per_s", "throughput.png",
         "Training throughput, cumulative upgrades", "tokens / second",
         lambda v: f"{v:,.0f}")
    hbar(report["throughput"], "peak_mem_gb", "memory.png",
         "Peak GPU memory, cumulative upgrades", "GB", lambda v: f"{v:.1f}")
    print(f"wrote plots to {plot_dir}/")


def print_summary(report):
    def row(r, extra=""):
        fmt = lambda v, f: (f.format(v) if v is not None else "-")
        return (f"  {r['label'][:32]:32s} {fmt(r.get('final_val_loss'), '{:.4f}'):>8s} "
                f"{fmt(r['tokens_per_s'], '{:,}'):>10s} tok/s {fmt(r['peak_mem_gb'], '{:.1f}'):>6s} GB "
                f"{fmt(r['train_time_s'] / 60, '{:.1f}'):>7s} min ${r['cost_usd']:.2f}{extra}")

    for suite in SUITES:
        if report[suite]:
            print(f"\n{suite}:")
            for r in report[suite]:
                extra = f"  ({r['val_loss_delta_vs_base']:+.4f} vs base)" if "val_loss_delta_vs_base" in r else ""
                extra += f"  ({r['speedup_vs_fp32']:.2f}x)" if "speedup_vs_fp32" in r else ""
                print(row(r, extra))
    c = report.get("comparison")
    if c:
        print(f"\nmodern vs gpt2: val loss {c['val_loss_delta']:+.4f}, {c['throughput_speedup']}x tokens/s, "
              f"reaches the baseline's final loss {c['time_to_baseline_loss_speedup']}x sooner, "
              f"cost x{c['cost_ratio']}")


# --------------------------------------------------------------------------- main


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", default="all", choices=["all", "headline", "ablation", "throughput", "report"])
    p.add_argument("--only", default="", help="comma-separated run names within the suite(s)")
    p.add_argument("--out", default="results")
    p.add_argument("--data", default="shards", choices=["shards", "synthetic"])
    p.add_argument("--data_dir", default="edu_fineweb")
    p.add_argument("--tokens", type=float, default=1e9, help="headline token budget per run")
    p.add_argument("--ablation_tokens", type=float, default=2.5e8, help="token budget per ablation run")
    p.add_argument("--throughput_steps", type=int, default=40)
    # model size: GPT-2 small (124M)
    p.add_argument("--n_layer", type=int, default=12)
    p.add_argument("--n_embd", type=int, default=768)
    p.add_argument("--n_attn_head", type=int, default=12)
    p.add_argument("--context_window", type=int, default=1024)
    # optimisation, shared by every run
    p.add_argument("--batch_size", type=int, default=16, help="micro-batch (sequences); lower it if fp32 runs OOM")
    p.add_argument("--total_batch_size", type=int, default=524_288)
    p.add_argument("--max_lr", type=float, default=6e-4)
    p.add_argument("--warmup_frac", type=float, default=0.04)
    p.add_argument("--n_evals", type=int, default=40, help="val-loss points per curve")
    p.add_argument("--eval_steps", type=int, default=20)
    p.add_argument("--sample_tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=1337)
    # hardware / cost
    p.add_argument("--device", default="auto")
    p.add_argument("--gpu_hourly_usd", type=float, default=2.99, help="rental price used for the cost estimate")
    p.add_argument("--peak_flops", type=float, default=989e12)
    p.add_argument("--baseline_tf32", type=lambda s: s.lower() in ("1", "true", "yes"), default=False)
    p.add_argument("--no_compile", action="store_true", help="disable torch.compile everywhere (debugging)")
    # plumbing
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--keep_checkpoints", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--verbose", action="store_true", help="stream every training log line")
    p.add_argument("--smoke", action="store_true", help="tiny model on CPU with synthetic data, to test the pipeline")
    args = p.parse_args(argv)
    if args.smoke:
        args.device = "cpu"
        if args.data_dir == "edu_fineweb" and not os.path.isdir(args.data_dir):
            args.data = "synthetic"
        args.n_layer, args.n_embd, args.n_attn_head, args.context_window = 2, 64, 4, 64
        args.batch_size, args.total_batch_size = 4, 1024
        defaults = p.parse_args([])
        if args.tokens == defaults.tokens:
            args.tokens = 30 * 1024
        if args.ablation_tokens == defaults.ablation_tokens:
            args.ablation_tokens = 10 * 1024
        if args.throughput_steps == defaults.throughput_steps:
            args.throughput_steps = 8
        args.n_evals, args.eval_steps, args.sample_tokens, args.log_interval = 5, 2, 8, 5
        args.max_lr = 3e-3
    return args


def main(argv=None):
    args = parse_args(argv)
    suites = list(SUITES) if args.suite == "all" else ([] if args.suite == "report" else [args.suite])
    only = set(filter(None, args.only.split(",")))
    for suite in suites:
        for name, label, flags in SUITES[suite](args):
            if only and name not in only:
                continue
            run_one(args, suite, name, label, flags)
    if not args.dry_run:
        build_report(args)


if __name__ == "__main__":
    main()
