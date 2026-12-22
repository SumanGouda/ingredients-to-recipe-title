from pathlib import Path
import kagglehub
import pandas as pd
from dotenv import load_dotenv
from config.config import NROWS
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

DATASET = "paultimothymooney/recipenlg"
FILENAME = "RecipeNLG_dataset.csv"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def load_recipes(nrows=NROWS, columns=("title", "NER")):
    """Return the recipes subset, downloading from Kaggle only on the first call."""
    out_path = RAW_DIR / f"recipes_{nrows or 'all'}.csv"
    if out_path.exists():
        return pd.read_csv(out_path, usecols=list(columns))

    folder = Path(kagglehub.dataset_download(DATASET))
    matches = list(folder.rglob(FILENAME))
    if not matches:
        raise FileNotFoundError(f"{FILENAME} not found under {folder}")
    df = pd.read_csv(matches[0], usecols=list(columns), nrows=nrows)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved to {out_path}")
    return df


if __name__ == "__main__":
    load_recipes()
