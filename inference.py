import argparse

import numpy as np
import torch
from transformers import AutoTokenizer

from BrainCoT import BrainCoT, BrainCoTConfig
from dataset import prompt


@torch.no_grad()
def predict(model, tokenizer, signal, question, reasoning, limit):
    text = prompt(question, reasoning)
    ids = tokenizer.encode(text, add_special_tokens=False, return_tensors="pt")
    ids = ids.to(signal.device)
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    generated = []
    for _ in range(limit):
        logits = model(signal, input_ids=ids)
        token = logits[0, -1].argmax().item()
        if token in (stop, tokenizer.eos_token_id):
            break
        generated.append(token)
        ids = torch.cat([ids, ids.new_tensor([[token]])], dim=1)
    return tokenizer.decode(generated, skip_special_tokens=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--signal", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--reasoning", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    x = np.load(args.signal, allow_pickle=False)
    signal = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(args.device)
    model = BrainCoT(BrainCoTConfig())
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.to(args.device).eval()
    print(predict(model, tokenizer, signal, args.question, args.reasoning, args.max_tokens))


if __name__ == "__main__":
    main()
