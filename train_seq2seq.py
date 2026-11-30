"""Train the explicit encoder-decoder Transformer on generated feature files."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from seq2seq_model import ModelConfig, Seq2SeqTransformer


@dataclass
class TrainConfig:
    data_dir: str = "data/training"
    output: str = "models/seq2seq.pt"
    epochs: int = 30
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    validation_fraction: float = 0.1
    seed: int = 42
    device: str = "auto"


def load_vocab(data_dir: Path) -> list[str]:
    vocab = (data_dir / "vocab.txt").read_text().splitlines()
    if vocab[:3] != ["<pad>", "<bos>", "<eos>"]:
        raise ValueError("vocab.txt must begin with <pad>, <bos>, <eos>")
    if len(vocab) != len(set(vocab)):
        raise ValueError("vocab.txt contains duplicate tokens")
    return vocab


class MusicDataset(Dataset):
    def __init__(self, data_dir: Path, token_to_id: dict[str, int]) -> None:
        dataset_file = data_dir / "dataset.jsonl"
        if not dataset_file.exists():
            raise FileNotFoundError(
                f"{dataset_file} is missing; run: python audio_to_vectors.py {data_dir}"
            )
        self.data_dir = data_dir
        self.records = [json.loads(line) for line in dataset_file.read_text().splitlines()]
        if not self.records:
            raise ValueError("dataset.jsonl contains no examples")
        self.token_ids: list[torch.Tensor] = []
        for record in self.records:
            try:
                ids = [token_to_id[token] for token in record["tokens"].split()]
            except KeyError as error:
                raise ValueError(f"unknown target token in example {record['id']}: {error}") from error
            if len(ids) < 2:
                raise ValueError(f"example {record['id']} has no prediction target")
            self.token_ids.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        features = np.load(self.data_dir / record["features"])
        if features.ndim != 2 or features.shape[1] != 128:
            raise ValueError(f"{record['features']} must have shape (frames, 128)")
        return torch.from_numpy(features.astype(np.float32, copy=False)), self.token_ids[index]


def collate_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    audio, tokens = zip(*batch)
    audio_lengths = torch.tensor([item.size(0) for item in audio])
    padded_audio = pad_sequence(audio, batch_first=True)
    audio_padding_mask = torch.arange(padded_audio.size(1))[None, :] >= audio_lengths[:, None]

    decoder_inputs = pad_sequence([item[:-1] for item in tokens], batch_first=True, padding_value=pad_id)
    targets = pad_sequence([item[1:] for item in tokens], batch_first=True, padding_value=pad_id)
    token_padding_mask = decoder_inputs.eq(pad_id)
    return padded_audio, audio_padding_mask, decoder_inputs, token_padding_mask, targets


def select_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def split_dataset(dataset: MusicDataset, fraction: float, seed: int) -> tuple[Dataset, Dataset]:
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if len(dataset) < 2:
        raise ValueError("at least two examples are required for a train/validation split")
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    validation_size = min(max(1, round(len(dataset) * fraction)), len(dataset) - 1)
    validation_indices = indices[:validation_size]
    train_indices = indices[validation_size:]
    return torch.utils.data.Subset(dataset, train_indices), torch.utils.data.Subset(dataset, validation_indices)


def batch_loss(
    model: Seq2SeqTransformer,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    audio, audio_mask, decoder_input, token_mask, targets = (item.to(device) for item in batch)
    logits = model(audio, decoder_input, audio_mask, token_mask)
    valid_targets = targets.ne(model.config.pad_id).sum().item()
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=model.config.pad_id
    )
    return loss, valid_targets


@torch.inference_mode()
def evaluate(model: Seq2SeqTransformer, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    loss_sum, target_count = 0.0, 0
    for batch in loader:
        loss, count = batch_loss(model, batch, device)
        loss_sum += loss.item() * count
        target_count += count
    return loss_sum / target_count


def train(config: TrainConfig) -> None:
    torch.manual_seed(config.seed)
    device = select_device(config.device)
    data_dir = Path(config.data_dir)
    vocab = load_vocab(data_dir)
    token_to_id = {token: index for index, token in enumerate(vocab)}
    dataset = MusicDataset(data_dir, token_to_id)
    train_set, validation_set = split_dataset(dataset, config.validation_fraction, config.seed)
    collate = lambda batch: collate_batch(batch, token_to_id["<pad>"])
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True, collate_fn=collate)
    validation_loader = DataLoader(validation_set, batch_size=config.batch_size, collate_fn=collate)

    model_config = ModelConfig(vocab_size=len(vocab), pad_id=token_to_id["<pad>"],
                               bos_id=token_to_id["<bos>"], eos_id=token_to_id["<eos>"])
    model = Seq2SeqTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    best_validation = float("inf")
    output_path = Path(config.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"device={device}, train={len(train_set)}, validation={len(validation_set)}")
    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum, target_count = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, count = batch_loss(model, batch, device)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * count
            target_count += count

        validation_loss = evaluate(model, validation_loader, device)
        train_loss = loss_sum / target_count
        print(f"epoch {epoch}/{config.epochs}: train_loss={train_loss:.4f} validation_loss={validation_loss:.4f}")
        if validation_loss < best_validation:
            best_validation = validation_loss
            torch.save(
                {"model": model.state_dict(), "model_config": model_config.to_dict(),
                 "vocab": vocab, "train_config": asdict(config)},
                output_path,
            )
    print(f"best validation loss {best_validation:.4f}; saved {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", nargs="?", default="data/training")
    parser.add_argument("--output", default="models/seq2seq.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    args = parser.parse_args()
    train(TrainConfig(**vars(args)))


if __name__ == "__main__":
    main()
