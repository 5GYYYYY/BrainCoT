import argparse
import math
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

from BrainCoT import BrainCoT, BrainCoTConfig
from dataset import BrainCoTDataset


def batches(dataset, size):
    result = []
    for group in dataset.groups.values():
        indices = list(group)
        random.shuffle(indices)
        for start in range(0, len(indices), size):
            result.append(indices[start:start + size])
    random.shuffle(result)
    return result


def make_batch(dataset, indices, pad_id, device):
    inputs = [dataset[i] for i in indices]
    signals, ids, regions = zip(*inputs)
    signal = torch.stack(signals).to(device)
    tokens = pad_sequence(ids, batch_first=True, padding_value=pad_id).to(device)
    regions = pad_sequence(regions, batch_first=True, padding_value=0).to(device)
    return signal, tokens, regions


def objective(model, signal, ids, regions, tau):
    logits, aux = model(signal, input_ids=ids[:, :-1], return_aux_loss=True)
    targets = ids[:, 1:]
    roles = regions[:, 1:]
    losses = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    answer = (losses * (roles == 1)).sum(dim=1)
    evidence = (losses * (roles == 2)).sum(dim=1)
    weight = torch.exp(-answer.detach() / tau)
    return (answer + weight * evidence).mean() + aux


def learning_rate(step, total, peak):
    warmup = max(1, int(0.1 * total))
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup + 1)
    return peak * (1 + math.cos(math.pi * progress)) / 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--stage1-weights")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=5.0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    reasoning = args.stage1_weights is not None
    datasets = [BrainCoTDataset(path, tokenizer, reasoning, args.alpha) for path in args.data]

    model = BrainCoT(BrainCoTConfig())
    if reasoning:
        state = torch.load(args.stage1_weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        del state
    model.to(args.device)
    peak = args.lr or (2e-5 if reasoning else 2e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak)

    step = 0
    for epoch in range(args.epochs):
        queues = [batches(ds, args.batch_size) for ds in datasets]
        steps = max(len(queue) for queue in queues)
        for _ in range(steps):
            step += 1
            lr = learning_rate(step, args.epochs * steps, peak)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad()
            total_loss = 0.0
            for ds, queue in zip(datasets, queues):
                if not queue:
                    queue.extend(batches(ds, args.batch_size))
                batch = make_batch(ds, queue.pop(), tokenizer.pad_token_id, args.device)
                loss = objective(model, *batch, args.tau) / len(datasets)
                loss.backward()
                total_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 50 == 0:
                print(f"epoch {epoch + 1} step {step} loss {total_loss:.4f}")
    with open(args.output, "xb") as output:
        torch.save(model.state_dict(), output)


if __name__ == "__main__":
    main()
