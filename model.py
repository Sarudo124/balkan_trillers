"""An encoder-decoder Transformer for monophonic accordion transcription."""

import math

import torch
from torch import Tensor, nn

from audio_to_vectors import N_MELS


def add_positions(embeddings: Tensor) -> Tensor:
    """Add a sinusoidal position vector to each frame or token."""
    _, length, width = embeddings.shape
    positions = torch.arange(length, device=embeddings.device)
    channels = torch.arange(0, width, 2, device=embeddings.device)
    frequencies = torch.exp(-math.log(10000.0) * channels / width)
    angles = positions[:, None] * frequencies[None, :]
    encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).reshape(length, width)
    return embeddings + encoding.to(embeddings.dtype)


class OrnamentTransformer(nn.Module):
    def __init__(self, token_to_id: dict[str, int]):
        super().__init__()
        self.bos_id = token_to_id["<bos>"]
        self.eos_id = token_to_id["<eos>"]
        self.pad_id = token_to_id["<pad>"]
        vocab_size = len(token_to_id)
        width = 128

        self.frame_projection = nn.Linear(N_MELS, width)
        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=self.pad_id)
        self.transformer = nn.Transformer(
            d_model=width,
            nhead=4,
            num_encoder_layers=3,
            num_decoder_layers=2,
            dim_feedforward=256,
            dropout=0.0,
            batch_first=True,
        )
        self.output_projection = nn.Linear(width, vocab_size)

    def encode(self, frames: Tensor, audio_padding_mask: Tensor | None = None) -> Tensor:
        """Map [batch, frames, mel bands] to one memory vector per frame."""
        audio = add_positions(self.frame_projection(frames))
        return self.transformer.encoder(audio, src_key_padding_mask=audio_padding_mask)

    def decode(
        self,
        decoder_input: Tensor,
        memory: Tensor,
        audio_padding_mask: Tensor | None = None,
        token_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Score the next token at each prefix position using the audio memory."""
        tokens = add_positions(self.token_embedding(decoder_input))
        length = decoder_input.size(1)
        # True above the diagonal hides future tokens from each prediction.
        causal_mask = torch.ones(length, length, dtype=torch.bool, device=tokens.device).triu(1)
        states = self.transformer.decoder(
            tokens,
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=token_padding_mask,
            memory_key_padding_mask=audio_padding_mask,
        )
        return self.output_projection(states)

    def forward(
        self,
        frames: Tensor,
        decoder_input: Tensor,
        audio_padding_mask: Tensor | None = None,
        token_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Return [batch, token positions, vocabulary size] logits for training."""
        memory = self.encode(frames, audio_padding_mask)
        return self.decode(decoder_input, memory, audio_padding_mask, token_padding_mask)

    @torch.inference_mode()
    def generate(self, frames: Tensor, max_new_tokens: int = 128) -> list[int]:
        """Transcribe one unpadded [frames, mel bands] clip, starting with BOS."""
        if frames.ndim != 2 or frames.size(0) == 0 or frames.size(1) != N_MELS:
            raise ValueError(f"Expected one nonempty [frames, {N_MELS}] clip.")
        memory = self.encode(frames.unsqueeze(0))
        prefix = torch.tensor([[self.bos_id]], device=frames.device)
        for _ in range(max_new_tokens):
            scores = self.decode(prefix, memory)[:, -1, :]
            scores[:, [self.bos_id, self.pad_id]] = -torch.inf
            next_id = scores.argmax(dim=-1, keepdim=True)
            prefix = torch.cat((prefix, next_id), dim=1)
            if next_id.item() == self.eos_id:
                break
        return prefix[0].tolist()
