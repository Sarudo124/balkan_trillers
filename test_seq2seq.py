"""Focused behavioral checks for the explicit seq-to-seq Transformer."""

import unittest

import torch
import torch.nn.functional as F

from seq2seq_model import ModelConfig, Seq2SeqTransformer


class Seq2SeqTransformerTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = ModelConfig(d_model=32, n_heads=4, n_layers=2, mlp_ratio=2, max_seq_len=16)
        self.model = Seq2SeqTransformer(self.config).eval()

    def test_forward_shape_and_gradient(self) -> None:
        audio = torch.randn(2, 6, 128)
        audio_mask = torch.tensor([[False] * 6, [False] * 4 + [True] * 2])
        decoder_input = torch.tensor([[1, 4, 7], [1, 5, 0]])
        token_mask = decoder_input.eq(0)
        targets = torch.tensor([[4, 7, 2], [5, 2, 0]])

        logits = self.model(audio, decoder_input, audio_mask, token_mask)
        self.assertEqual(logits.shape, (2, 3, self.config.vocab_size))
        F.cross_entropy(logits.reshape(-1, self.config.vocab_size), targets.reshape(-1), ignore_index=0).backward()
        self.assertIsNotNone(self.model.encoder.input_projection.weight.grad)
        self.assertIsNotNone(self.model.decoder.token_embedding.weight.grad)

    def test_causal_encoder_cannot_read_future_audio(self) -> None:
        audio = torch.randn(1, 6, 128)
        changed_future = audio.clone()
        changed_future[:, 5] += 100

        before = self.model.encode(audio)
        after = self.model.encode(changed_future)
        torch.testing.assert_close(before[:, :5], after[:, :5])


if __name__ == "__main__":
    unittest.main()
