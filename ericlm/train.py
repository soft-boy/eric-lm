"""Train EricLM on data/train.bin. Runs for a fixed wall-clock budget."""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .model import GPT, Config
from .tokens import encode_turn, load_tokenizer


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--minutes", type=float, default=45, help="training time budget")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--n-layer", type=int, default=Config.n_layer)
    ap.add_argument("--n-head", type=int, default=Config.n_head)
    ap.add_argument("--n-embd", type=int, default=Config.n_embd)
    ap.add_argument("--block-size", type=int, default=Config.block_size)
    ap.add_argument("--eval-every", type=int, default=500)
    args = ap.parse_args()

    torch.manual_seed(0)
    device = pick_device()
    tok = load_tokenizer("model/tokenizer.json")
    cfg = Config(vocab_size=tok.get_vocab_size(), block_size=args.block_size,
                 n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    model = GPT(cfg).to(device)
    train = np.memmap("data/train.bin", dtype=np.uint16, mode="r")
    val = np.memmap("data/val.bin", dtype=np.uint16, mode="r")
    print(f"device {device} | {model.num_params() / 1e6:.1f}M params | "
          f"{len(train) / 1e6:.1f}M train tokens | budget {args.minutes:g} min", flush=True)

    def batch(data):
        ix = np.random.randint(0, len(data) - cfg.block_size - 1, args.batch_size)
        x = np.stack([data[i:i + cfg.block_size] for i in ix]).astype(np.int64)
        y = np.stack([data[i + 1:i + 1 + cfg.block_size] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    @torch.no_grad()
    def evaluate(n=40):
        model.eval()
        loss = sum(model(*batch(val))[1].item() for _ in range(n)) / n
        model.train()
        return loss

    def export():
        Path("model").mkdir(exist_ok=True)
        state = {k: v.half().cpu() for k, v in model.state_dict().items()}
        torch.save({"config": asdict(cfg), "state_dict": state}, "model/ericlm.pt")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
    budget, warmup = args.minutes * 60, 200
    t0, step, best = time.time(), 0, float("inf")
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1:
            break
        # linear warmup, then cosine decay over the time budget
        lr = args.lr * min(1.0, (step + 1) / warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        _, loss = model(*batch(train))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            print(f"step {step:>6} | loss {loss.item():.3f} | lr {lr:.2e} | "
                  f"{(time.time() - t0) / 60:5.1f}/{args.minutes:g} min", flush=True)
        if step % args.eval_every == 0:
            v = evaluate()
            saved = ""
            if v < best:
                best = v
                export()
                saved = " | saved model/ericlm.pt"
            model.eval()
            sample = tok.decode(list(model.stream(encode_turn(tok, "What is the Moon?"), max_new_tokens=40)))
            model.train()
            print(f"--- step {step} | val loss {v:.3f}{saved}\n    sample: {sample!r}", flush=True)

    v = evaluate(100)
    if v < best:
        export()
    print(f"done: {step} steps | final val loss {v:.3f} | best {min(v, best):.3f} -> model/ericlm.pt")


if __name__ == "__main__":
    main()
