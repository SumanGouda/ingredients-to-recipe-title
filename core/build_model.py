import tempfile
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import tensorflow as tf

from config.config import (
    BATCH_SIZE, EPOCHS, EVAL_MAX_ROWS, EXPERIMENT_NAME, MAX_TITLE_LEN, MIN_FREQ,
    MLFLOW_ARTIFACTS, MLFLOW_DB, N_SAMPLES, PATIENCE, PROJECT_ROOT, RAW_FILE, SEED, VAL_FRAC,
)
from config.model_config import ACTIVE, MODEL
from utils.build_model_helpers import build_vocab, encode, load_data
from utils.tf_batching import make_ds
from utils.tf_inference import evaluate_generation
from utils.tf_metrics import MaskedAccuracy
from utils.tf_model import build_model


class StepLogger(tf.keras.callbacks.Callback):
    """Print progress every `every` steps, since verbose=2 only prints once per epoch."""
    def __init__(self, every=200):
        super().__init__()
        self.every = every

    def on_train_batch_end(self, batch, logs=None):
        if batch % self.every == 0:
            print(f"  step {batch}  loss={logs['loss']:.3f}  masked_acc={logs['masked_acc']:.3f}", flush=True)


def setup_mlflow():
    """Store runs inside the project, whatever directory the script is launched from."""
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=MLFLOW_ARTIFACTS.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)


def main():
    tf.keras.utils.set_random_seed(SEED)

    file_path = PROJECT_ROOT / "data" / "process" / f"{RAW_FILE.stem}_cleaned.csv"
    df = load_data(file_path)

    # split: 90% train, 5% validation, 5% test
    val_df = df.sample(frac=VAL_FRAC, random_state=SEED).copy()
    train_df = df.drop(val_df.index).copy()
    test_df = val_df.sample(frac=0.5, random_state=SEED).copy()
    val_df = val_df.drop(test_df.index).copy()

    # vocabularies come from the training set only
    specials = ["<pad>", "<sos>", "<eos>", "<unk>"]
    src_vocab = build_vocab(train_df["src_tokens"], specials + ["<sep>"], min_freq=MIN_FREQ)
    tgt_vocab = build_vocab(train_df["tgt_tokens"], specials, min_freq=MIN_FREQ)
    for d in (train_df, val_df, test_df):
        d["src_ids"] = d["src_tokens"].apply(encode, vocab=src_vocab)
        d["tgt_ids"] = d["tgt_tokens"].apply(encode, vocab=tgt_vocab, add_sos=True)

    # drop training rows whose title contains <unk>, so the model never learns to output it
    n_before = len(train_df)
    unk_in_title = train_df["tgt_ids"].apply(lambda ids: tgt_vocab["<unk>"] in ids)
    train_df = train_df[~unk_in_title]
    n_dropped = n_before - len(train_df)

    sep_id, eos_id = src_vocab["<sep>"], src_vocab["<eos>"]
    train_ds = make_ds(train_df, sep_id, eos_id, shuffle=True, batch_size=BATCH_SIZE)
    val_ds = make_ds(val_df, sep_id, eos_id, batch_size=BATCH_SIZE)
    test_ds = make_ds(test_df, sep_id, eos_id, batch_size=BATCH_SIZE)

    setup_mlflow()
    run_name = f"{ACTIVE}_{RAW_FILE.stem}_{datetime.now():%m%d_%H%M}"
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("preset", ACTIVE)
        mlflow.log_params({
            "data_file": file_path.name,
            "val_frac": VAL_FRAC,
            "split_seed": SEED,
            "min_freq": MIN_FREQ,
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "test_samples": len(test_df),
            "src_vocab_size": len(src_vocab),
            "tgt_vocab_size": len(tgt_vocab),
            "train_dropped_unk_title": n_dropped,
            "train_dropped_unk_title_pct": round(100 * n_dropped / n_before, 2),
            "batch_size": BATCH_SIZE,
            "max_epochs": EPOCHS,
            "patience": PATIENCE,
            **{f"model_{k}": v for k, v in MODEL.items()},
        })
        mlflow.log_dict({"src": src_vocab, "tgt": tgt_vocab}, "vocabs.json")
        mlflow.log_dict(MODEL, "model_config.json")

        # model
        model = build_model(len(src_vocab), len(tgt_vocab), MODEL)
        model.compile(
            optimizer="adam",
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=0),
            metrics=[MaskedAccuracy()],
        )
        mlflow.log_param("model_params", model.count_params())

        # training: early stopping keeps the best epoch's weights; every epoch goes to MLflow
        callbacks = [
            StepLogger(),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True),
            tf.keras.callbacks.LambdaCallback(
                on_epoch_end=lambda epoch, logs: mlflow.log_metrics(
                    {k: float(v) for k, v in logs.items()}, step=epoch + 1)),
        ]
        history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=2)

        val_losses = history.history["val_loss"]
        mlflow.log_metrics({
            "best_val_loss": float(min(val_losses)),
            "best_epoch": int(np.argmin(val_losses)) + 1,
            "epochs_run": len(val_losses),
        })

        # evaluation on the test set (the model holds its best-epoch weights)
        test = model.evaluate(test_ds, return_dict=True, verbose=0)
        gen = evaluate_generation(model, test_df, src_vocab, tgt_vocab, max_len=MAX_TITLE_LEN,
                                  max_rows=EVAL_MAX_ROWS, n_samples=N_SAMPLES, seed=SEED)
        mlflow.log_metrics({
            "test_loss": float(test["loss"]),
            "test_masked_acc": float(test["masked_acc"]),
            "test_exact_match": gen["exact_match"],
        })
        mlflow.log_text(gen["samples"], "sample_predictions.txt")

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.keras"
            model.save(model_path)
            mlflow.log_artifact(str(model_path))


if __name__ == "__main__":
    main()
