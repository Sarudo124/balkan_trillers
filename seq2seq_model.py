"""Explicit causal encoder-decoder Transformer for ornament transcription."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    input_dim: int = 128
    vocab_size: int = 142
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 2
    mlp_ratio: int = 4
    max_seq_len: int = 1024
    encoder_causal: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("attention head dimension must be even for RoPE")

    def to_dict(self) -> dict[str, int | bool]:
        return asdict(self)


class RoPE(nn.Module):
    """Rotary position embedding applied to Q and K within self-attention."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        head_dim = config.d_model // config.n_heads
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len = config.max_seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, heads, positions, head_dim)
        positions = x.size(-2)
        if positions > self.max_seq_len:
            raise ValueError(
                f"sequence length {positions} exceeds max_seq_len={self.max_seq_len}"
            )
        t = torch.arange(positions, device=x.device, dtype=self.inv_freq.dtype)
        angles = torch.outer(t, self.inv_freq)
        cos = angles.cos().to(dtype=x.dtype)[None, None]
        sin = angles.sin().to(dtype=x.dtype)[None, None]
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class MultiHeadAttention(nn.Module):
    """Explicit scaled dot-product attention with optional causal and padding masks."""

    def __init__(self, config: ModelConfig, *, causal: bool, use_rope: bool) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.causal = causal
        self.rope = RoPE(config) if use_rope else None
        self.wq = nn.Linear(config.d_model, config.d_model)
        self.wk = nn.Linear(config.d_model, config.d_model)
        self.wv = nn.Linear(config.d_model, config.d_model)
        self.wo = nn.Linear(config.d_model, config.d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, positions, _ = x.shape
        return x.view(batch, positions, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one attention update per query position.

        key_padding_mask has shape (batch, key_positions); True hides a key/value.
        """
        key_value = query if key_value is None else key_value
        q = self._split_heads(self.wq(query))
        k = self._split_heads(self.wk(key_value))
        v = self._split_heads(self.wv(key_value))

        if self.rope is not None:
            if key_value is not query:
                raise ValueError("RoPE is only used for self-attention in this model")
            q, k = self.rope(q), self.rope(k)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if key_padding_mask is not None:
            if key_padding_mask.shape != key_value.shape[:2]:
                raise ValueError("key_padding_mask must match batch and key positions")
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], -torch.inf)
        if self.causal:
            query_positions, key_positions = scores.shape[-2:]
            if query_positions != key_positions:
                raise ValueError("causal self-attention requires equally long Q and K sequences")
            future = torch.ones(
                query_positions, key_positions, device=scores.device, dtype=torch.bool
            ).triu(diagonal=1)
            scores = scores.masked_fill(future, -torch.inf)

        weights = F.softmax(scores, dim=-1)
        output = weights @ v
        output = output.transpose(1, 2).contiguous().view(query.size(0), query.size(1), self.d_model)
        return self.wo(output)


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = config.d_model * config.mlp_ratio
        self.w_up = nn.Linear(config.d_model, hidden_dim)
        self.w_down = nn.Linear(hidden_dim, config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.gelu(self.w_up(x)))


class EncoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(config.d_model)
        self.attn = MultiHeadAttention(config, causal=config.encoder_causal, use_rope=True)
        self.mlp_norm = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), key_padding_mask=padding_mask)
        return x + self.mlp(self.mlp_norm(x))


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.self_attn_norm = nn.LayerNorm(config.d_model)
        self.self_attn = MultiHeadAttention(config, causal=True, use_rope=True)
        self.cross_attn_norm = nn.LayerNorm(config.d_model)
        self.cross_attn = MultiHeadAttention(config, causal=False, use_rope=False)
        self.mlp_norm = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        token_padding_mask: torch.Tensor | None,
        audio_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.self_attn_norm(x), key_padding_mask=token_padding_mask)
        x = x + self.cross_attn(
            self.cross_attn_norm(x), memory, key_padding_mask=audio_padding_mask
        )
        return x + self.mlp(self.mlp_norm(x))


class Encoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.input_projection = nn.Linear(config.input_dim, config.d_model)
        self.blocks = nn.ModuleList(EncoderBlock(config) for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, audio: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
        x = self.input_projection(audio)
        for block in self.blocks:
            x = block(x, padding_mask)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(config.d_model)
        self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight

    def forward(
        self,
        tokens: torch.Tensor,
        memory: torch.Tensor,
        token_padding_mask: torch.Tensor | None,
        audio_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x = self.token_embedding(tokens)
        for block in self.blocks:
            x = block(x, memory, token_padding_mask, audio_padding_mask)
        return self.output(self.norm(x))


class Seq2SeqTransformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

    def encode(
        self, audio: torch.Tensor, audio_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.encoder(audio, audio_padding_mask)

    def decode(
        self,
        tokens: torch.Tensor,
        memory: torch.Tensor,
        token_padding_mask: torch.Tensor | None = None,
        audio_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.decoder(tokens, memory, token_padding_mask, audio_padding_mask)

    def forward(
        self,
        audio: torch.Tensor,
        tokens: torch.Tensor,
        audio_padding_mask: torch.Tensor | None = None,
        token_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        memory = self.encode(audio, audio_padding_mask)
        return self.decode(tokens, memory, token_padding_mask, audio_padding_mask)

    @torch.inference_mode()
    def generate(
        self,
        audio: torch.Tensor,
        audio_padding_mask: torch.Tensor | None = None,
        max_new_tokens: int = 128,
    ) -> torch.Tensor:
        """Greedily generate token IDs. The returned sequence includes <bos> and <eos>."""
        if audio.size(0) != 1:
            raise ValueError("generate currently accepts exactly one recording")
        memory = self.encode(audio, audio_padding_mask)
        tokens = torch.full((1, 1), self.config.bos_id, device=audio.device, dtype=torch.long)
        blocked = torch.tensor([self.config.pad_id, self.config.bos_id], device=audio.device)
        for _ in range(max_new_tokens):
            logits = self.decode(tokens, memory, audio_padding_mask=audio_padding_mask)
            next_logits = logits[:, -1].clone()
            next_logits[:, blocked] = -torch.inf
            next_token = next_logits.argmax(dim=-1, keepdim=True)
            tokens = torch.cat((tokens, next_token), dim=1)
            if next_token.item() == self.config.eos_id:
                break
        return tokens
