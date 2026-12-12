"""Chat formatting shared by data prep and the CLI."""
from tokenizers import Tokenizer

END, USER, ASSISTANT = "<|end|>", "<|user|>", "<|assistant|>"
SPECIALS = [END, USER, ASSISTANT]
END_ID, USER_ID, ASSISTANT_ID = 0, 1, 2


def load_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(path)


def encode_turn(tok: Tokenizer, user: str) -> list[int]:
    """<|user|> message <|assistant|>  - the model continues from here until <|end|>."""
    return [USER_ID, *tok.encode(user).ids, ASSISTANT_ID]
