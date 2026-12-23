import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from neurometrics import build_traces


def prompt(question, reasoning=False):
    if reasoning:
        question += "\nProvide key feature cues first, then answer."
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"


def make_qa(questions, classes, label):
    question = random.choice(questions)
    answer = classes[label]
    if len(classes) <= 6 and random.random() < 0.5:
        order = list(range(len(classes)))
        random.shuffle(order)
        options = [f"({key}){classes[i]}" for key, i in zip("ABCDEF", order)]
        question += " Options: " + " ".join(options)
        answer = "ABCDEF"[order.index(label)]
    return question, answer


def encode(tokenizer, question, trace, answer):
    prefix = prompt(question, bool(trace))
    evidence = f"<think>{trace}</think>\n" if trace else ""
    tokens = []
    roles = []
    for text, role in [(prefix, 0), (evidence, 2), (answer + "<|im_end|>", 1)]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        tokens.extend(ids)
        roles.extend([role] * len(ids))
    return torch.tensor(tokens), torch.tensor(roles)


class BrainCoTDataset(Dataset):
    def __init__(self, folder, tokenizer, reasoning=False, alpha=1.0):
        root = Path(folder)
        spec = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
        self.signals = []
        self.groups = {}
        labels = []
        for name in spec["files"]:
            with np.load(root / name, allow_pickle=False) as data:
                signals = torch.as_tensor(data["signals"], dtype=torch.float32)
                labels.extend(data["labels"].tolist())
            start = len(self.signals)
            self.signals.extend(signals)
            group = self.groups.setdefault(signals.shape[1:], [])
            group.extend(range(start, len(self.signals)))

        traces = [""] * len(labels)
        if reasoning:
            traces = build_traces(self.signals, labels, alpha)
        self.text = []
        for label, trace in zip(labels, traces):
            question, answer = make_qa(spec["questions"], spec["classes"], label)
            self.text.append(encode(tokenizer, question, trace, answer))

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, index):
        tokens, roles = self.text[index]
        return self.signals[index], tokens, roles
