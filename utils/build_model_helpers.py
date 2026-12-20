import pandas as pd
from pathlib import Path
from collections import Counter
import ast

def load_data(file_path) -> pd.DataFrame:
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return pd.read_csv(
        file_path,
        converters={"src_tokens": ast.literal_eval, "tgt_tokens": ast.literal_eval},
    )


def build_vocab(token_lists, specials, min_freq=3):
    counts = Counter(t for tokens in token_lists for t in tokens)
    words = [w for w, c in counts.items() if c >= min_freq and w not in specials]
    return {w: i for i, w in enumerate(specials + words)}


def encode(tokens, vocab, add_sos=False):
    ids = [vocab.get(t, vocab["<unk>"]) for t in tokens] + [vocab["<eos>"]]
    return [vocab["<sos>"]] + ids if add_sos else ids
