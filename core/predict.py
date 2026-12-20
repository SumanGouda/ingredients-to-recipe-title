import json
import warnings
from config.config import NER_LENGTH_RANGE
from utils.pre_processing_helper import join_ingredients

def main(ing: list) -> str:
    if not isinstance(ing, list) or not ing:
        raise ValueError("ing must be a non-empty list")
    
    # Trim the ingredients list based on NER_LENGTH_RANGE
    low, high = NER_LENGTH_RANGE
    if len(ing) > high:
        warnings.warn(f"Ingredients has {len(ing)} items, trimming to max length {high}")
        ing = ing[:high]
    elif len(ing) < low:
        warnings.warn(f"Ingredients has {len(ing)} items, below min length {low}")

    tokens = join_ingredients(ing)
    if len(tokens) == 0:
        raise ValueError("No valid tokens found after processing ingredients")
    ids = [src_vocab.get(tok, src_vocab["<unk>"]) for tok in tokens]
    
    # your logic here
    return
