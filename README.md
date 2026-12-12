# EricLM

A small GPT-style language model trained **from scratch** on text scraped from the web, with a
terminal chat interface.

```
you › who are you?
ericlm › I'm EricLM, a small language model trained from scratch on text scraped from the web.
```

EricLM is a 14M-parameter transformer trained for an hour on a MacBook. It writes fluent,
Wikipedia-flavoured English and knows its own name, but it is roughly 10,000x smaller than
ChatGPT or Claude: expect confident nonsense, not correct answers.

```
you › What is a dog?
ericlm › A dog is a dog. It is usually used for dogs that are trained in pots. They have
different types of dog.
```

## Chat

Trained weights are included in `model/`, so this works straight after cloning:

```bash
uv sync
uv run ericlm                      # interactive chat
uv run ericlm "What is the Moon?"  # one-shot
```

In the chat: `/reset` clears the conversation, `/temp 0.3` changes the sampling temperature,
`/quit` exits. Options: `--temperature`, `--top-k`, `--max-tokens`, `--device`.

## Train it yourself

```bash
uv run ericlm-scrape     # 1. download the corpus into data/raw/  (~500 MB)
uv run ericlm-prepare    # 2. train the tokenizer, write data/train.bin
uv run ericlm-train      # 3. train (default 45 min; --minutes N to change)
```

Training uses Apple-silicon GPU (MPS), CUDA, or CPU, whichever is available.

## How it works

| File | What it does |
| --- | --- |
| `ericlm/scrape.py` | Collects the corpus: Simple English Wikipedia article intros (from the official dump) and top-voted Stack Exchange questions with their accepted answers (via the API). |
| `ericlm/prepare.py` | Formats everything as chat turns, trains an 8,192-token byte-level BPE tokenizer, and writes token ids to disk. |
| `ericlm/model.py` | The model: a 6-layer, 384-wide, 6-head decoder-only transformer with a 256-token context. |
| `ericlm/train.py` | AdamW, warmup + cosine decay, fixed wall-clock budget; exports half-precision weights to `model/`. |
| `ericlm/chat.py` | Streaming chat REPL. |
| `ericlm/persona.py` | ~35 hand-written exchanges (greetings, "who are you?") so the model knows its name. The only non-scraped training text. |

Every training example has the same shape:

```
<|user|>What is the Moon?<|assistant|>The Moon is Earth's only natural satellite...<|end|>
```

Wikipedia articles become questions by templating the title ("What is X?", "Tell me about X.");
Stack Exchange pairs use the question title and the accepted answer.

## Training run

| | |
| --- | --- |
| Corpus | 185,200 Wikipedia intros + 9,903 Stack Exchange Q&A pairs = 29M tokens |
| Model | 13.9M parameters |
| Hardware | Apple M4, 16 GB |
| Time | 60 minutes (4,000 steps, about 2.2 passes over the data) |
| Validation loss | 3.23 (perplexity about 25) |

## Data and licensing

The training text comes from [Simple English Wikipedia](https://simple.wikipedia.org) and
[Stack Exchange](https://stackexchange.com), both licensed CC BY-SA. The scraped text is not
stored in this repository; run the scraper to fetch it.
