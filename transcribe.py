"""Greedily transcribe one WAV file with a trained seq-to-seq checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from audio_to_vectors import log_mel, to_vectors
from seq2seq_model import ModelConfig, Seq2SeqTransformer
from synth import read_wav
from train_seq2seq import select_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", type=Path)
    parser.add_argument("--model", default="models/seq2seq.pt", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    args = parser.parse_args()

    device = select_device(args.device)
    checkpoint = torch.load(args.model, map_location=device, weights_only=True)
    config = ModelConfig(**checkpoint["model_config"])
    model = Seq2SeqTransformer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    samples, sample_rate = read_wav(args.wav)
    features = torch.from_numpy(to_vectors(log_mel(samples, sample_rate))).unsqueeze(0).to(device)
    token_ids = model.generate(features, max_new_tokens=args.max_new_tokens).squeeze(0).tolist()
    vocab = checkpoint["vocab"]
    print(" ".join(vocab[token_id] for token_id in token_ids))


if __name__ == "__main__":
    main()
