"""GPT model definition.

Kept separate from the training loop so architecture upgrades (RoPE, RMSNorm,
SwiGLU, MLA, MoE, ...) can be swapped in without touching `train_gpt.py`.
Any model works with the trainer as long as it:
  * takes `(idx, targets=None)` in `forward` and returns `(logits, loss)`
  * exposes `flops_per_token()` (only used for MFU logging)
Optimizer parameter grouping lives in the trainer and works on any nn.Module.
"""

from dataclasses import dataclass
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
    n_attn_head: int = 12  # the number of attention heads
    n_embd: int = 768  # the number representation of a tokens
    dropout: float = 0.0  # 0.0 for pretraining; try 0.1 for finetuning
    bias: bool = True  # bias in Linear / LayerNorm layers (GPT-2 style); False is slightly faster


class MaskedSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_attn_head == 0  # Ensures the embedding dimension can be split into equal-sized feature vectors across all parallel attention heads without remainder.

        self.n_attn_head = config.n_attn_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.c_proj.RESIDUAL_SCALE_INIT = True
        self.resid_dropout = nn.Dropout(config.dropout)
        # No causal-mask buffer: scaled_dot_product_attention(is_causal=True) builds it
        # implicitly, which saves (T x T) memory and lets it pick the FlashAttention kernel.

    def forward(self, x):
        B, T, C = x.size()  # B: batch size, T: sequence length, C: embedding dimension
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)  # split the output of c_attn into query, key, and value tensors along the last dimension
        hs = C // self.n_attn_head
        q = q.view(B, T, self.n_attn_head, hs).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.n_attn_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_attn_head, hs).transpose(1, 2)

        # Fused attention. On CUDA with bf16/fp16 this dispatches to FlashAttention
        # (or memory-efficient attention): the T x T score matrix is never materialised,
        # so memory is O(T) instead of O(T^2) and it is several times faster than the manual
        # softmax(q @ k^T / sqrt(d)) @ v path it replaces.
        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all heads side by side
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)  # fully connected layer
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.c_proj.RESIDUAL_SCALE_INIT = True
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return self.dropout(x)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer_norm_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.layer_norm_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attention = MaskedSelfAttention(config)  # this type of attention is where tokens can't see the future tokens.
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attention(self.layer_norm_1(x))
        x = x + self.mlp(self.layer_norm_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),  # weights of token embedding
            "wpe": nn.Embedding(config.context_window, config.n_embd),  # weights of positional embedding
            "drop": nn.Dropout(config.dropout),
            "hidden_layer": nn.ModuleList(Block(config) for _ in range(config.n_layer)),  # hidden layer
            "layer_norm": nn.LayerNorm(config.n_embd, bias=config.bias),  # final layer norm (GPT-2 uses pre-LN instead of post-LN)
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the input embedding and the output projection share one matrix.
        # Saves vocab_size * n_embd params (~38M for GPT-2 small) and tends to improve quality.
        self.transformer.wte.weight = self.lm_head.weight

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
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        x = self.transformer.drop(x)
        for block in self.transformer.hidden_layer:
            x = block(x)
        x = self.transformer.layer_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # Cross-entropy is computed in fp32 under autocast for numerical stability.
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    def flops_per_token(self):
        """Approximate training FLOPs per token (forward + backward), from the PaLM paper (appendix B).
        Used by the trainer to report MFU (model FLOPs utilisation)."""
        N = self.num_params()
        L, H, Q, T = self.config.n_layer, self.config.n_attn_head, self.config.n_embd // self.config.n_attn_head, self.config.context_window
        return 6 * N + 12 * L * H * Q * T

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Simple autoregressive sampling (no KV cache), handy for eyeballing progress during training."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.context_window:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx
