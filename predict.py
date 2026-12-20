"""Generate a recipe title from ingredients typed in the terminal.

    uv run python predict.py                                  # interactive prompt
    uv run python predict.py -i "chicken, rice, onion"        # one-off
    uv run python predict.py --run-id <MLFLOW_RUN_ID>         # use a specific run
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")      # hide TensorFlow start-up noise
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
import string
import warnings

import mlflow
import numpy as np
import tensorflow as tf

from config.config import EXPERIMENT_NAME, MAX_TITLE_LEN, MLFLOW_DB, NER_LENGTH_RANGE
from utils.pre_processing_helper import join_ingredients
from utils.tf_inference import greedy_decode

# harmless Keras notice about masks; the model passes its mask explicitly
warnings.filterwarnings("ignore", message=".*passed an input with a mask.*")


def pick_run(run_id=None):
    """Use the given run, or the finished run with the lowest validation loss."""
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    if run_id:
        return run_id
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.best_val_loss ASC"],
        max_results=1,
    )
    if runs.empty:
        raise SystemExit(f"No finished runs found in {MLFLOW_DB}. Train a model first.")
    return runs.iloc[0]["run_id"]


def load_run(run_id):
    """Load the trained model and its vocabularies from the run's artifacts."""
    vocabs = mlflow.artifacts.load_dict(f"runs:/{run_id}/vocabs.json")
    model_path = mlflow.artifacts.download_artifacts(f"runs:/{run_id}/model.keras")
    model = tf.keras.models.load_model(model_path, compile=False)
    return model, vocabs["src"], vocabs["tgt"]


def preprocess(ingredients, src_vocab):
    """Turn a list of ingredient strings into source IDs, exactly as in training."""
    if not isinstance(ingredients, list) or not ingredients:
        raise ValueError("Enter at least one ingredient.")

    low, high = NER_LENGTH_RANGE
    if len(ingredients) > high:
        print(f"  Note: {len(ingredients)} ingredients entered; using the first {high}.")
        ingredients = ingredients[:high]
    elif len(ingredients) < low:
        print(f"  Note: {len(ingredients)} ingredient(s) entered; the model was trained on {low} to {high}.")

    tokens = join_ingredients(ingredients)
    if not tokens:
        raise ValueError("No valid words found in the ingredients.")

    unk = src_vocab["<unk>"]
    ids = [src_vocab.get(t, unk) for t in tokens] + [src_vocab["<eos>"]]   # training ended every source with <eos>
    unknown_words = sorted({t for t in tokens if t not in src_vocab})
    return ids, unknown_words


def generate_title(model, src_ids, tgt_vocab):
    out = greedy_decode(model, np.array([src_ids], dtype="int32"),
                        tgt_vocab["<sos>"], tgt_vocab["<eos>"], MAX_TITLE_LEN)[0]
    id_to_word = {i: w for w, i in tgt_vocab.items()}
    return string.capwords(" ".join(id_to_word[i] for i in out))


def predict(text, model, src_vocab, tgt_vocab):
    ingredients = [part.strip() for part in text.split(",") if part.strip()]
    src_ids, unknown_words = preprocess(ingredients, src_vocab)
    title = generate_title(model, src_ids, tgt_vocab)
    print(f"\n  Title: {title or '(no title generated)'}")
    if unknown_words:
        print(f"  Not in the model's vocabulary (ignored as <unk>): {', '.join(unknown_words)}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Generate a recipe title from ingredients.")
    parser.add_argument("-i", "--ingredients", help='comma-separated, e.g. "chicken, rice, onion"')
    parser.add_argument("--run-id", help="MLflow run to load (default: lowest validation loss)")
    args = parser.parse_args()

    run_id = pick_run(args.run_id)
    print(f"Loading run {run_id} ...")
    model, src_vocab, tgt_vocab = load_run(run_id)

    if args.ingredients:
        predict(args.ingredients, model, src_vocab, tgt_vocab)
        return

    print("Type ingredients separated by commas. Press Enter on an empty line to quit.")
    while True:
        text = input("Ingredients: ").strip()
        if not text:
            break
        try:
            predict(text, model, src_vocab, tgt_vocab)
        except ValueError as e:
            print(f"  {e}\n")


if __name__ == "__main__":
    main()
