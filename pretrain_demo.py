"""Minimal BrainCoT pretraining example using synthetic brain signals."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from BrainCoT import BrainCoT, BrainCoTConfig


class DemoBrainSignalDataset(Dataset):
    """Generate brain-signal-like waves paired with synthetic token sequences."""

    def __init__(
        self,
        num_samples: int,
        channels: int,
        signal_length: int,
        vocab_size: int,
    ) -> None:
        self.num_samples = num_samples
        self.channels = channels
        self.signal_length = signal_length
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        class_id = index % 5
        time = torch.linspace(0, 1, self.signal_length)
        signals = []
        for channel in range(self.channels):
            frequency = 2.0 + class_id + 0.25 * channel
            phase = 0.1 * channel
            wave = torch.sin(2 * torch.pi * frequency * time + phase)
            wave += 0.15 * torch.sin(2 * torch.pi * 2 * frequency * time)
            wave += 0.02 * torch.randn_like(wave)
            signals.append(wave)

        # Synthetic prompt followed by a class token and end token.
        token_ids = torch.tensor(
            [1, 10, 11, 12, 20 + class_id, 2],
            dtype=torch.long,
        ).clamp_max(self.vocab_size - 1)
        return torch.stack(signals).float(), token_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("BrainCoT synthetic pretraining demo")
    parser.add_argument("--output_dir", default="checkpoints")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--signal_length", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--vocab_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    torch.manual_seed(0)

    config = BrainCoTConfig(
        dim=args.dim,
        hidden_dim=4 * args.dim,
        n_layers=args.layers,
        num_heads=8,
        num_key_value_heads=2,
        vocab_size=args.vocab_size,
        start_latent_id=args.vocab_size - 3,
        end_latent_id=args.vocab_size - 2,
        max_seq_len=2048,
    )
    model = BrainCoT(config).to(device)
    dataset = DemoBrainSignalDataset(
        num_samples=max(args.steps * args.batch_size, 64),
        channels=args.channels,
        signal_length=args.signal_length,
        vocab_size=args.vocab_size,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    model.train()
    iterator = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            signals, token_ids = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            signals, token_ids = next(iterator)

        signals = signals.to(device)
        token_ids = token_ids.to(device)
        logits, auxiliary_loss = model(
            signals,
            input_ids=token_ids[:, :-1],
            return_aux_loss=True,
        )
        language_loss = F.cross_entropy(
            logits.reshape(-1, args.vocab_size),
            token_ids[:, 1:].reshape(-1),
        )
        loss = language_loss + auxiliary_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        print(
            f"step {step:04d} | total {loss.item():.4f} | "
            f"language {language_loss.item():.4f} | auxiliary {auxiliary_loss.item():.4f}"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "braincot_demo_last.pt"
    torch.save(model.state_dict(), output_path)
    print(f"saved checkpoint to {output_path}")


if __name__ == "__main__":
    main()
