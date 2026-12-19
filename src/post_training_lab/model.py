"""Lightweight PyTorch Causal LM with RoPE and grouped rollout generation for fast CPU/MPS post-training."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleTokenizer:
    """Deterministic hybrid tag + character tokenizer for verifiable reasoning & structured outputs.

    Special structural markers (``<think>``, ``</think>``, ``\\boxed{``, ``<tool_call>``, etc.)
    are encoded as single atomic tokens while all printable ASCII characters remain lossless.
    """

    SPECIAL_TOKENS: tuple[str, ...] = (
        "<pad>",
        "<bos>",
        "<eos>",
        "<unk>",
        "<think>",
        "</think>",
        r"\boxed{",
        "<answer>",
        "</answer>",
        "<tool_call>",
        "</tool_call>",
    )

    def __init__(self, extra_tokens: Sequence[str] = ()) -> None:
        vocab: list[str] = list(self.SPECIAL_TOKENS)
        for tok in extra_tokens:
            if tok not in vocab:
                vocab.append(tok)
        for code in range(32, 127):
            ch = chr(code)
            if ch not in vocab:
                vocab.append(ch)
        if "\n" not in vocab:
            vocab.append("\n")

        self.id_to_token: list[str] = vocab
        self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(vocab)}
        self.pad_token_id: int = self.token_to_id["<pad>"]
        self.bos_token_id: int = self.token_to_id["<bos>"]
        self.eos_token_id: int = self.token_to_id["<eos>"]
        self.unk_token_id: int = self.token_to_id["<unk>"]

        # Longest multi-character tokens first for greedy matching.
        self._multi_tokens: list[str] = sorted(
            [tok for tok in vocab if len(tok) > 1 and tok not in {"<pad>", "<bos>", "<eos>", "<unk>"}],
            key=len,
            reverse=True,
        )

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_bos else []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for tok in self._multi_tokens:
                if text.startswith(tok, i):
                    ids.append(self.token_to_id[tok])
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(self.token_to_id.get(text[i], self.unk_token_id))
                i += 1
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        ignored = {self.pad_token_id, self.bos_token_id, self.eos_token_id} if skip_special_tokens else set()
        parts: list[str] = []
        for idx in token_ids:
            if idx == self.eos_token_id and skip_special_tokens:
                break
            if idx in ignored:
                continue
            if 0 <= idx < len(self.id_to_token):
                parts.append(self.id_to_token[idx])
        return "".join(parts)


@dataclass
class ModelConfig:
    """Architecture hyperparameters for ``TinyCausalLM``."""

    vocab_size: int = 128
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 192
    max_seq_len: int = 128
    dropout: float = 0.0
    pad_token_id: int = 0
    eos_token_id: int = 2
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim (d_model // n_heads) must be even for RoPE.")


def _precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine Rotary Position Embedding tables."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)  # (max_seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to query or key tensor of shape ``(B, H, T, D)``."""
    seq_len = x.shape[2]
    cos_t = cos[:seq_len].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype, device=x.device)
    sin_t = sin[:seq_len].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype, device=x.device)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rotated_even = x_even * cos_t - x_odd * sin_t
    rotated_odd = x_even * sin_t + x_odd * cos_t
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with Rotary Position Embeddings (RoPE)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

        cos, sin = _precompute_rope_cache(config.max_seq_len, self.head_dim, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        causal_mask = torch.triu(
            torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, self.rope_cos, self.rope_sin)
        k = _apply_rope(k, self.rope_cos, self.rope_sin)

        scale = self.head_dim**-0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        causal = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))

        if attention_mask is not None:
            # attention_mask: (B, T) with 1 for real tokens, 0 for padding.
            key_pad_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
            # Never mask the diagonal to avoid NaN softmax on all-pad rows.
            eye = torch.eye(seq_len, dtype=torch.bool, device=x.device).unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(key_pad_mask & ~eye, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """Pre-norm causal Transformer block with GELU MLP."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attention_mask=attention_mask)
        x = x + self.mlp(self.norm2(x))
        return x


@dataclass
class RolloutBatch:
    """Grouped on-policy rollouts produced by ``TinyCausalLM.generate_group``."""

    sequences: torch.Tensor  # (P * G, T_prompt + T_gen)
    prompt_len: int
    response_mask: torch.Tensor  # (P * G, T_gen), 1 for generated tokens up to & incl EOS
    full_response_mask: torch.Tensor  # (P * G, T_prompt + T_gen)
    old_logps: torch.Tensor  # (P * G, T_gen)
    attention_mask: torch.Tensor  # (P * G, T_prompt + T_gen)


class TinyCausalLM(nn.Module):
    """Compact PyTorch causal transformer designed for fast, exact DPO/SimPO/GRPO experimentation."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(
            config.vocab_size,
            config.d_model,
            padding_idx=config.pad_token_id,
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Weight tying improves sample efficiency on compact models.
        self.lm_head.weight = self.token_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError(
                f"Input length {input_ids.shape[1]} exceeds max_seq_len={self.config.max_seq_len}."
            )
        x = self.drop(self.token_emb(input_ids))
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        x = self.final_norm(x)
        return self.lm_head(x)

    def clone_as_reference(self) -> TinyCausalLM:
        """Create a frozen deep copy of this policy for KL regularization or DPO reference scoring."""
        ref = copy.deepcopy(self)
        ref.eval()
        for param in ref.parameters():
            param.requires_grad_(False)
        return ref

    @torch.no_grad()
    def generate_group(
        self,
        prompt_ids: torch.Tensor,
        group_size: int,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> RolloutBatch:
        """Sample ``G = group_size`` independent completions per prompt with exact rollout log-probs.

        Args:
            prompt_ids: Prompt token IDs of shape ``(P, T_prompt)`` or ``(T_prompt,)``.
            group_size: Number of completions sampled per prompt.
            max_new_tokens: Maximum number of tokens to generate per rollout.
            temperature: Sampling temperature (``<= 0`` performs greedy decoding).
            top_k: Optional top-k truncation before sampling.
            eos_token_id: Stop token ID (defaults to ``config.eos_token_id``).
            attention_mask: Optional prompt attention mask of shape ``(P, T_prompt)``.
        """
        if group_size < 1:
            raise ValueError("group_size must be >= 1.")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1.")

        was_training = self.training
        self.eval()

        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        prompt_len = prompt_ids.shape[1]
        if prompt_len + max_new_tokens > self.config.max_seq_len:
            raise ValueError(
                f"prompt_len ({prompt_len}) + max_new_tokens ({max_new_tokens}) "
                f"exceeds max_seq_len ({self.config.max_seq_len})."
            )

        eos_id = self.config.eos_token_id if eos_token_id is None else eos_token_id
        pad_id = self.config.pad_token_id
        device = prompt_ids.device

        # Repeat each prompt consecutively so group i occupies [i*G : (i+1)*G].
        sequences = prompt_ids.repeat_interleave(group_size, dim=0)
        if attention_mask is None:
            attn_mask = (sequences != pad_id).long()
        else:
            if attention_mask.ndim == 1:
                attention_mask = attention_mask.unsqueeze(0)
            attn_mask = attention_mask.repeat_interleave(group_size, dim=0).long()

        total_batch = sequences.shape[0]
        finished = torch.zeros(total_batch, dtype=torch.bool, device=device)
        gen_mask_steps: list[torch.Tensor] = []
        old_logp_steps: list[torch.Tensor] = []

        for _ in range(max_new_tokens):
            logits = self.forward(sequences, attention_mask=attn_mask)[:, -1, :]
            if temperature <= 0.0:
                log_probs = F.log_softmax(logits, dim=-1)
                next_token = torch.argmax(log_probs, dim=-1)
            else:
                scaled_logits = logits / temperature
                if top_k is not None and 0 < top_k < scaled_logits.shape[-1]:
                    top_vals, _ = torch.topk(scaled_logits, top_k, dim=-1)
                    cutoff = top_vals[:, -1].unsqueeze(-1)
                    scaled_logits = scaled_logits.masked_fill(scaled_logits < cutoff, float("-inf"))
                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
                # Always record exact un-tempered policy log-prob for importance sampling!
                log_probs = F.log_softmax(logits, dim=-1)

            token_logp = log_probs.gather(dim=-1, index=next_token.unsqueeze(-1)).squeeze(-1)
            active = ~finished

            emitted_token = torch.where(active, next_token, torch.full_like(next_token, pad_id))
            emitted_logp = torch.where(active, token_logp, torch.zeros_like(token_logp))

            sequences = torch.cat([sequences, emitted_token.unsqueeze(-1)], dim=-1)
            attn_mask = torch.cat([attn_mask, active.long().unsqueeze(-1)], dim=-1)
            gen_mask_steps.append(active.long())
            old_logp_steps.append(emitted_logp)

            finished = finished | (emitted_token == eos_id)

        response_mask = torch.stack(gen_mask_steps, dim=1)
        old_logps = torch.stack(old_logp_steps, dim=1)
        full_response_mask = torch.cat(
            [
                torch.zeros((total_batch, prompt_len), dtype=torch.long, device=device),
                response_mask,
            ],
            dim=1,
        )

        if was_training:
            self.train()

        return RolloutBatch(
            sequences=sequences,
            prompt_len=prompt_len,
            response_mask=response_mask,
            full_response_mask=full_response_mask,
            old_logps=old_logps,
            attention_mask=attn_mask,
        )
