"""Turn scraped text into training data.

1. Formats everything as chat turns:  <|user|> question <|assistant|> answer <|end|>
2. Trains a byte-level BPE tokenizer on it
3. Writes token ids to data/train.bin and data/val.bin (uint16)
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .persona import PERSONA
from .tokens import ASSISTANT_ID, END_ID, SPECIALS, USER_ID

WIKI_PROMPTS = [
    "What is {t}?", "What is {t}?", "Tell me about {t}.", "Tell me about {t}", "{t}",
    "Can you explain {t}?", "What do you know about {t}?", "Describe {t}.", "Explain {t}.",
    "what is {t}", "Who or what is {t}?", "Give me a summary of {t}.",
]


_MARKUP = re.compile(r"^\s*(\d+px|thumb|right|left|center|upright)[^ ]*\|", re.I)  # leftover image markup


def clip(text: str, limit: int) -> str:
    """Cut at a paragraph or sentence boundary so answers end cleanly."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for sep in ("\n\n", "\n", ". "):
        i = cut.rfind(sep)
        if i > limit // 3:
            return cut[: i + (1 if sep == ". " else 0)].strip()
    return cut.strip()


def load_pairs(raw: Path, max_chars: int, persona_repeat: int, rng: random.Random) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    wiki = raw / "wiki.jsonl"
    if wiki.exists():
        for line in wiki.open():
            d = json.loads(line)
            title = re.sub(r"\s*\([^)]*\)$", "", d["title"])  # drop "(band)"-style suffixes
            text = "\n".join(ln for ln in d["text"].split("\n") if not _MARKUP.match(ln))
            pairs.append((rng.choice(WIKI_PROMPTS).format(t=title), clip(text, max_chars)))
    n_wiki = len(pairs)
    se = raw / "stackexchange.jsonl"
    if se.exists():
        for line in se.open():
            d = json.loads(line)
            pairs.append((d["q"], clip(d["a"], max_chars)))
    n_se = len(pairs) - n_wiki
    for q, a in PERSONA:
        variants = {q, q.lower(), q.capitalize(), q.rstrip("?!."), q.capitalize().rstrip("?!.")}
        for v in variants:
            pairs.extend([(v, a)] * persona_repeat)
    print(f"pairs: {n_wiki:,} wikipedia, {n_se:,} stackexchange, {len(pairs) - n_wiki - n_se:,} persona")
    rng.shuffle(pairs)
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--max-chars", type=int, default=1200, help="longest answer kept, in characters")
    ap.add_argument("--persona-repeat", type=int, default=60)
    ap.add_argument("--val-frac", type=float, default=0.01)
    args = ap.parse_args()

    rng = random.Random(0)
    pairs = load_pairs(Path("data/raw"), args.max_chars, args.persona_repeat, rng)
    if not pairs:
        raise SystemExit("no data in data/raw - run `ericlm-scrape` first")

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size, special_tokens=SPECIALS, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator((t for p in pairs for t in p), trainer=trainer)
    Path("model").mkdir(exist_ok=True)
    tok.save("model/tokenizer.json")
    print(f"tokenizer: {tok.get_vocab_size():,} tokens -> model/tokenizer.json")

    qs = tok.encode_batch([q for q, _ in pairs])
    ans = tok.encode_batch([a for _, a in pairs])
    n_val = max(1, int(len(pairs) * args.val_frac))
    for name, lo, hi in (("val", 0, n_val), ("train", n_val, len(pairs))):
        ids: list[int] = []
        for q, a in zip(qs[lo:hi], ans[lo:hi]):
            ids += [USER_ID, *q.ids, ASSISTANT_ID, *a.ids, END_ID]
        np.array(ids, dtype=np.uint16).tofile(f"data/{name}.bin")
        print(f"{name}: {len(ids):,} tokens -> data/{name}.bin")


if __name__ == "__main__":
    main()
