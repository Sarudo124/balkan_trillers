"""Load log-mel frames and absolute-time labels for the ornament Transformer."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from audio_to_vectors import N_MELS


IGNORE_INDEX = -100


class OrnamentDataset(Dataset):
    """Read dataset.jsonl and vocab.txt from the same directory."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.vocab = (self.directory / "vocab.txt").read_text(encoding="utf-8").splitlines()
        self.token_to_id = {token: i for i, token in enumerate(self.vocab)}
        if len(self.token_to_id) != len(self.vocab):
            raise ValueError("Duplicate tokens in vocab.txt")
        if not {"<pad>", "<bos>", "<eos>"} <= self.token_to_id.keys():
            raise ValueError("vocab.txt must include <pad>, <bos> and <eos>")
        self.pad_id = self.token_to_id["<pad>"]
        with (self.directory / "dataset.jsonl").open(encoding="utf-8") as manifest:
            self.records = [json.loads(line) for line in manifest if line.strip()]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        tokens = record["tokens"].split()
        if len(tokens) < 2 or tokens[0] != "<bos>" or tokens[-1] != "<eos>":
            raise ValueError(f"{record['features']}: labels must start with <bos> and end with <eos>")
        if any(token.startswith("TIME_") for token in tokens):
            raise ValueError(f"{record['features']}: expected absolute AT_ timestamps, found a TIME_ duration")
        try:
            token_ids = torch.tensor([self.token_to_id[token] for token in tokens], dtype=torch.long)
        except KeyError as error:
            raise ValueError(f"{record['features']}: token {error} is missing from vocab.txt") from error

        frames = np.load(self.directory / record["features"], allow_pickle=False)
        if frames.ndim != 2 or frames.shape[0] == 0 or frames.shape[1] != N_MELS:
            raise ValueError(f"{record['features']}: expected nonempty [time, {N_MELS}] frames, got {frames.shape}")
        return torch.from_numpy(frames).float(), token_ids

    def collate_batch(self, examples):
        """Pad clips and shifted token sequences. True in a mask means padding."""
        frames, token_ids = zip(*examples)
        audio = pad_sequence(frames, batch_first=True)
        frame_lengths = torch.tensor([len(clip) for clip in frames])
        # A silent frame is still part of the recording.
        audio_padding_mask = torch.arange(audio.size(1))[None, :] >= frame_lengths[:, None]

        decoder_input = pad_sequence([ids[:-1] for ids in token_ids], batch_first=True, padding_value=self.pad_id)
        targets = pad_sequence([ids[1:] for ids in token_ids], batch_first=True, padding_value=IGNORE_INDEX)
        return {
            "frames": audio,
            "audio_padding_mask": audio_padding_mask,
            "decoder_input": decoder_input,
            "token_padding_mask": decoder_input == self.pad_id,
            "targets": targets,
        }
