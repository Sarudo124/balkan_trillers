"""Train the accordion Transformer on labeled log-mel clips using a CPU."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from dataset import IGNORE_INDEX, OrnamentDataset
from model import OrnamentTransformer


def train(dataset: OrnamentDataset, epochs: int, batch_size: int) -> OrnamentTransformer:
    if not len(dataset):
        raise ValueError("The training dataset is empty.")
    torch.manual_seed(42)
    model = OrnamentTransformer(dataset.token_to_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    batches = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=dataset.collate_batch)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        token_count = 0
        for batch in batches:
            optimizer.zero_grad()
            logits = model(
                frames=batch["frames"],
                decoder_input=batch["decoder_input"],
                audio_padding_mask=batch["audio_padding_mask"],
                token_padding_mask=batch["token_padding_mask"],
            )
            targets = batch["targets"]
            loss = cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE_INDEX)
            loss.backward()
            optimizer.step()

            # Weight the epoch average by real tokens so padding never changes it.
            count = (targets != IGNORE_INDEX).sum().item()
            total_loss += loss.item() * count
            token_count += count
        print(f"Epoch {epoch}/{epochs} | loss per token: {total_loss / token_count:.4f}")
    return model


def show_predictions(model: OrnamentTransformer, dataset: OrnamentDataset, count: int):
    model.eval()
    for index in range(min(count, len(dataset))):
        frames, reference = dataset[index]
        prediction = model.generate(frames)
        print(f"\nClip: {dataset.records[index]['features']}")
        print("Reference: ", " ".join(dataset.vocab[i] for i in reference.tolist()))
        print("Generated: ", " ".join(dataset.vocab[i] for i in prediction))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Directory containing dataset.jsonl and vocab.txt")
    parser.add_argument("checkpoint", type=Path, help="Output file for the trained weights and vocabulary")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    dataset = OrnamentDataset(args.dataset)
    model = train(dataset, args.epochs, args.batch_size)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.checkpoint.parent) as directory:
        pending = Path(directory) / "weights.pt"
        torch.save({"model_state_dict": model.state_dict(), "vocab": dataset.vocab}, pending)
        pending.replace(args.checkpoint)
    print(f"Saved checkpoint to {args.checkpoint}")
    show_predictions(model, dataset, args.batch_size)
