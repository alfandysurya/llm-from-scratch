"""GPT model definition with switchable architecture components.

One model class covers both the original GPT-2 and a modern (Llama / Qwen style)
decoder, so the two can be compared at exactly the same size and on the same data:

    component        GPT-2 (2019)               modern
    ---------------  -------------------------  -------------------------------------
    positions        learned absolute (wpe)     RoPE (rotary, applied to q and k)
    normalisation    LayerNorm (+bias)          RMSNorm (no bias)
    MLP              GELU, 4x hidden            SwiGLU, ~8/3x hidden (same param count)
    attention heads  MHA (n_kv_head = n_head)   GQA (fewer key/value heads)
    q/k              raw                        QK-norm (RMSNorm per head)
    linear biases    yes                        no

Pick a whole set with `GPTConfig.from_preset("gpt2" | "modern")`, or flip one field at
a time for ablations. `attn_impl` is a systems knob rather than an architecture one:
"sdpa" uses F.scaled_dot_product_attention (FlashAttention on CUDA with bf16/fp16),
"manual" is the textbook softmax(q k^T / sqrt(d)) v that materialises the T x T matrix.

Any model works with the trainer as long as it:
  * takes `(idx, targets=None)` in `forward` and returns `(logits, loss)`
  * exposes `flops_per_token()` and `num_params()` (used for MFU / logging)
"""

from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    context_window: int = 1024  # the maximum number of consecutive tokens model can process
    # GPT-2 has 50257 tokens; padding to 50304 (a multiple of 128) makes the
    # embedding / lm_head matmuls hit fast tensor-core kernels. The extra rows are never used as targets.
    vocab_size: int = 50304
    n_layer: int = 12  # the number of transformer block
    n_attn_head: int = 12  # the number of attention (query) heads
    n_embd: int = 768  # the number representation of a tokens
    dropout: float = 0.0  # 0.0 for pretraining; try 0.1 for finetuning
    bias: bool = True  # bias in Linear / LayerNorm layers (GPT-2 style); False is slightly faster
    # --- architecture switches (defaults = GPT-2)
    pos_emb: str = "learned"  # "learned" (GPT-2 wpe table) or "rope"
    rope_theta: float = 10_000.0  # RoPE base frequency
    norm: str = "layernorm"  # "layernorm" or "rmsnorm"
    mlp: str = "gelu"  # "gelu" (4x hidden) or "swiglu" (gated, hidden sized to match GELU's params)
    n_kv_head: int = 0  # key/value heads; 0 = same as n_attn_head (MHA). Smaller = GQA, 1 = MQA
    qk_norm: bool = False  # RMSNorm on each head's q and k before attention (stabilises training)
    attn_impl: str = "sdpa"  # "sdpa" (FlashAttention / fused) or "manual" (explicit T x T softmax)

    @classmethod
    def from_preset(cls, name, **overrides):
        return replace(cls(), **{**PRESETS[name], **overrides})


PRESETS = {
    "gpt2": dict(pos_emb="learned", norm="layernorm", mlp="gelu", n_kv_head=0, qk_norm=False, bias=True),
    "modern": dict(pos_emb="rope", norm="rmsnorm", mlp="swiglu", n_kv_head=4, qk_norm=True, bias=False),
}


def make_norm(config, dim=None):
    dim = dim or config.n_embd
    if config.norm == "layernorm":
        return nn.LayerNorm(dim, bias=config.bias)
    if config.norm == "rmsnorm":
        return nn.RMSNorm(dim, eps=1e-6)
    raise ValueError(f"unknown norm {config.norm!r}")


# --------------------------------------------------------------------------- RoPE


def rope_cache(seq_len, head_dim, theta, device=None):
    """cos / sin tables of shape (seq_len, head_dim // 2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs of channels of x (B, nh, T, hs) by a position-dependent angle.

    Uses the "rotate half" layout (first half paired with second half), as in Llama / GPT-NeoX.
    Relative position then falls out of the q.k dot product, with no learned table and
    no fixed upper limit baked into the weights."""
    T = x.size(-2)
    cos, sin = cos[:T].to(x.dtype), sin[:T].to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


# --------------------------------------------------------------------------- blocks


class MaskedSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_attn_head == 0  # Ensures the embedding dimension can be split into equal-sized feature vectors across all parallel attention heads without remainder.
        self.n_head = config.n_attn_head
        self.n_kv_head = config.n_kv_head or config.n_attn_head
        assert self.n_head % self.n_kv_head == 0, "n_attn_head must be a multiple of n_kv_head"
        self.head_dim = config.n_embd // config.n_attn_head
        assert config.pos_emb != "rope" or self.head_dim % 2 == 0, "RoPE needs an even head dim"
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.attn_impl = config.attn_impl
        self.use_rope = config.pos_emb == "rope"

        # one fused projection for q (n_head heads) and k, v (n_kv_head heads each)
        kv_dim = self.n_kv_head * self.head_dim
        self.c_attn = nn.Linear(config.n_embd, config.n_embd + 2 * kv_dim, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.c_proj.RESIDUAL_SCALE_INIT = True
        self.resid_dropout = nn.Dropout(config.dropout)

        if config.qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None

        if self.attn_impl == "manual":
            # The textbook path needs an explicit causal mask; SDPA builds it implicitly.
            mask = torch.tril(torch.ones(config.context_window, config.context_window, dtype=torch.bool))
            self.register_buffer("causal_mask", mask, persistent=False)
        elif self.attn_impl != "sdpa":
            raise ValueError(f"unknown attn_impl {self.attn_impl!r}")

    def forward(self, x, rope=None):
        B, T, C = x.size()  # B: batch size, T: sequence length, C: embedding dimension
        kv_dim = self.n_kv_head * self.head_dim
        q, k, v = self.c_attn(x).split([C, kv_dim, kv_dim], dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)  # (B, nkv, T, hs)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.use_rope:
            cos, sin = rope
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if self.attn_impl == "sdpa":
            # Fused attention. On CUDA with bf16/fp16 this dispatches to FlashAttention:
            # the T x T score matrix is never materialised, so memory is O(T) instead of O(T^2).
            # enable_gqa lets the kernel share each k/v head across a group of q heads.
            y = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=True,
                dropout_p=self.dropout if self.training else 0.0,
                enable_gqa=self.n_kv_head != self.n_head,
            )
        else:
            if self.n_kv_head != self.n_head:
                rep = self.n_head // self.n_kv_head
                k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))  # (B, nh, T, T)
            att = att.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
            att = F.softmax(att, dim=-1)
            if self.training and self.dropout > 0:
                att = F.dropout(att, p=self.dropout)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all heads side by side
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """GPT-2 MLP: Linear -> GELU -> Linear, 4x hidden width."""

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)  # fully connected layer
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.c_proj.RESIDUAL_SCALE_INIT = True
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class SwiGLU(nn.Module):
    """Gated MLP used by Llama, Qwen, Mistral...: (silu(x W_gate) * x W_up) W_down.

    It has three matrices instead of two, so the hidden width is 2/3 of 4x
    (rounded up to a multiple of 64) to keep the parameter count equal to the GELU MLP."""

    def __init__(self, config):
        super().__init__()
        hidden = int(2 * 4 * config.n_embd / 3)
        hidden = 64 * math.ceil(hidden / 64)
        self.c_fc = nn.Linear(config.n_embd, 2 * hidden, bias=config.bias)  # gate and up, fused
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.c_proj.RESIDUAL_SCALE_INIT = True
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        gate, up = self.c_fc(x).chunk(2, dim=-1)
        return self.dropout(self.c_proj(F.silu(gate) * up))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer_norm_1 = make_norm(config)
        self.layer_norm_2 = make_norm(config)
        self.attention = MaskedSelfAttention(config)  # this type of attention is where tokens can't see the future tokens.
        if config.mlp == "gelu":
            self.mlp = MLP(config)
        elif config.mlp == "swiglu":
            self.mlp = SwiGLU(config)
        else:
            raise ValueError(f"unknown mlp {config.mlp!r}")

    def forward(self, x, rope=None):
        x = x + self.attention(self.layer_norm_1(x), rope)
        x = x + self.mlp(self.layer_norm_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        layers = {
            "wte": nn.Embedding(config.vocab_size, config.n_embd),  # weights of token embedding
            "drop": nn.Dropout(config.dropout),
            "hidden_layer": nn.ModuleList(Block(config) for _ in range(config.n_layer)),  # hidden layer
            "layer_norm": make_norm(config),  # final norm (pre-LN, as in GPT-2 and every model since)
        }
        if config.pos_emb == "learned":
            layers["wpe"] = nn.Embedding(config.context_window, config.n_embd)  # weights of positional embedding
        elif config.pos_emb != "rope":
            raise ValueError(f"unknown pos_emb {config.pos_emb!r}")
        self.transformer = nn.ModuleDict(layers)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the input embedding and the output projection share one matrix.
        # Saves vocab_size * n_embd params (~38M for GPT-2 small) and tends to improve quality.
        self.transformer.wte.weight = self.lm_head.weight

        if config.pos_emb == "rope":
            cos, sin = rope_cache(config.context_window, config.n_embd // config.n_attn_head, config.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "RESIDUAL_SCALE_INIT", False):
                # GPT-2: scale projections into the residual stream by 1/sqrt(2 * n_layer)
                # so the residual's variance doesn't grow with depth.
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.config.context_window, f"sequence length {T} > context window {self.config.context_window}"
        x = self.transformer.wte(idx)
        rope = None
        if self.config.pos_emb == "learned":
            pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
            x = x + self.transformer.wpe(pos)
        else:
            rope = (self.rope_cos, self.rope_sin)
        x = self.transformer.drop(x)
        for block in self.transformer.hidden_layer:
            x = block(x, rope)
        x = self.transformer.layer_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # Cross-entropy is computed in fp32 under autocast for numerical stability.
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def num_params(self, non_embedding=True):
        """Parameter count. non_embedding=True leaves out the learned position table
        (as in the GPT-2 / nanoGPT convention); token embeddings are tied to lm_head so they stay in."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and "wpe" in self.transformer:
            n -= self.transformer.wpe.weight.numel()
        return n

    def flops_per_token(self):
        """Approximate training FLOPs per token (forward + backward), from the PaLM paper (appendix B).
        Used by the trainer to report MFU (model FLOPs utilisation)."""
        N = self.num_params()
        L, H, Q, T = self.config.n_layer, self.config.n_attn_head, self.config.n_embd // self.config.n_attn_head, self.config.context_window
        return 6 * N + 12 * L * H * Q * T

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None):
        """Simple autoregressive sampling (no KV cache), handy for eyeballing progress during training.
        Pass a seeded `generator` for reproducible samples."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.context_window:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float() / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs.cpu() if generator is not None else probs, num_samples=1, generator=generator)
            idx = torch.cat((idx, nxt.to(idx.device)), dim=1)
        return idx
