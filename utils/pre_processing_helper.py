import json
import html, re, unicodedata
from pathlib import Path

def tokenize(text):
    if not isinstance(text, str):
        return []
    text = html.unescape(text)                              # &amp; -> &
    text = re.sub(r"([¼-¾⅐-⅞])", r" \1", text)              # 1½ -> 1 ½
    text = unicodedata.normalize("NFKC", text).lower()      # standardise characters
    text = text.replace("’", "'").replace("‘", "'").replace("⁄", "/")
    return re.findall(r"\d+(?:[./]\d+)?|[^\W\d_]+(?:'[^\W\d_]+)*|&", text)

def join_ingredients(items):
    tokens = []
    for item in items:
        words = tokenize(item)
        if words:
            tokens += (["<sep>"] if tokens else []) + words
    return tokens

def save_metadata(metadata: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with open(path, "r", encoding="utf-8") as f:
            history = json.load(f)
    else:
        history = []
    history.append(metadata)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)
