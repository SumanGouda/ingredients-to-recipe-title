import ast
import uuid
import pandas as pd

from datetime import datetime, timezone
from utils.pre_processing_helper import tokenize, join_ingredients, save_metadata
from config.config import NER_LENGTH_RANGE, METADATA_PATH, RAW_FILE, PROJECT_ROOT


def main(df: pd.DataFrame):
    df_new = df.copy()
    metadata = {
        "run_id": uuid.uuid4().hex[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_rows": len(df),
    }
    # Drop missing values
    df_new = df_new.dropna(subset=["title", "NER"])
    
    # Remove duplicates based on original columns
    dup_mask = df_new[["title", "NER"]].astype(str).duplicated()
    df_new = df_new[~dup_mask].reset_index(drop=True)
    df_new["tgt_tokens"] = df_new["title"].apply(tokenize)

    # Parse NER only if it's still a string
    df_new["NER"] = df_new["NER"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )
    # Filter based on ingredient length
    df_new = df_new[
        df_new["NER"].str.len().between(*NER_LENGTH_RANGE)
    ].copy()
    # Join ingredient tokens
    df_new["src_tokens"] = df_new["NER"].apply(join_ingredients)
    df_new = df_new[df_new["src_tokens"].str.len() > 0]

    # Deduplicate based on tokens
    dup = df_new[["src_tokens", "tgt_tokens"]].astype(str).duplicated()
    df_new = df_new[~dup].reset_index(drop=True)
    metadata["output_rows"] = len(df_new)
    metadata["rows_dropped"] = len(df) - len(df_new)
    metadata["percentage_duplicate/NA_row_dropped"] = (
        metadata["rows_dropped"] / len(df) * 100
        if len(df) > 0 else 0
    )
    save_metadata(metadata, METADATA_PATH)      # save metadata of this run
    return df_new

if __name__ == "__main__":
    df = pd.read_csv(RAW_FILE, usecols=["title", "NER"])
    df_cleaned = main(df)
    df_cleaned.to_csv(PROJECT_ROOT / "data" / "process" / "recipes_500000_cleaned.csv", index=False)
