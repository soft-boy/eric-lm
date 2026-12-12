"""Chat with EricLM in your terminal."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from .model import GPT, Config
from .tokens import END_ID, encode_turn, load_tokenizer

ROOT = Path(__file__).resolve().parent.parent
BOLD, DIM, CYAN, GREEN, RESET = "\033[1m", "\033[2m", "\033[36m", "\033[32m", "\033[0m"
HELP = f"""{DIM}commands: /reset  clear the conversation
          /temp N  set temperature (0 = deterministic, default 0.5)
          /help    show this
          /quit    exit{RESET}"""


def load(model_dir: Path, device: str):
    weights = model_dir / "ericlm.pt"
    if not weights.exists():
        raise SystemExit(f"no trained model at {weights} - run `ericlm-train` first")
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    model = GPT(Config(**ckpt["config"]))
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    return model.to(device).eval(), load_tokenizer(str(model_dir / "tokenizer.json"))


def reply(model, tok, history: list[int], args, out=sys.stdout) -> list[int]:
    """Stream a reply to stdout; returns the generated token ids."""
    # leave room in the context window for the answer
    ctx = history[-(model.config.block_size - min(args.max_tokens, model.config.block_size // 2)):]
    ids, shown = [], ""
    for t in model.stream(ctx, max_new_tokens=args.max_tokens, temperature=args.temperature,
                          top_k=args.top_k, stop_id=END_ID):
        ids.append(t)
        text = tok.decode(ids)
        if text.endswith("�"):  # partial multi-byte character, wait for the rest
            continue
        out.write(text[len(shown):])
        out.flush()
        shown = text
    out.write("\n")
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompt", nargs="*", help="ask one question and exit (omit for interactive chat)")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "model")
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available()
                    else "cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    model, tok = load(args.model_dir, args.device)

    if args.prompt:
        reply(model, tok, encode_turn(tok, " ".join(args.prompt)), args)
        return

    try:
        import readline  # noqa: F401  (line editing + history for input())
    except ImportError:
        pass
    print(f"{BOLD}EricLM{RESET} {DIM}- {model.num_params() / 1e6:.0f}M-parameter model on {args.device}. "
          f"Type /help for commands.{RESET}\n")
    history: list[int] = []
    while True:
        try:
            msg = input(f"{CYAN}{BOLD}you ›{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue
        if msg in ("/quit", "/exit", "/q"):
            break
        if msg == "/help":
            print(HELP)
            continue
        if msg == "/reset":
            history = []
            print(f"{DIM}conversation cleared{RESET}")
            continue
        if msg.startswith("/temp"):
            try:
                args.temperature = float(msg.split()[1])
                print(f"{DIM}temperature = {args.temperature}{RESET}")
            except (IndexError, ValueError):
                print(f"{DIM}usage: /temp 0.5{RESET}")
            continue
        history += encode_turn(tok, msg)
        sys.stdout.write(f"{GREEN}{BOLD}ericlm ›{RESET} ")
        try:
            ids = reply(model, tok, history, args)
        except KeyboardInterrupt:
            ids = []
            print()
        history += [*ids, END_ID]
        print()


if __name__ == "__main__":
    main()
