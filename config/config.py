"""Project-wide settings. Edit values here; no other file needs to change."""

from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

NROWS = 1000_000             # number of rows to load from the Kaggle dataset
RAW_FILE = PROJECT_ROOT / "data" / "raw" / f"recipes_{NROWS or 'all'}.csv"
METADATA_PATH = PROJECT_ROOT / "data" / "process" / "metadata.json"
CLEANED_FILE = PROJECT_ROOT / "data" / "process" / f"{RAW_FILE.stem}_cleaned.csv"

# ----------------------------------------------------------------------------
# Data cleaning
# ----------------------------------------------------------------------------
NER_LENGTH_RANGE = (2, 15)   # min and max length of the NER (ingredients) list

# ----------------------------------------------------------------------------
# Data split and vocabulary
# ----------------------------------------------------------------------------
SEED = 42                    # one seed for the split, shuffling and weight init
VAL_FRAC = 0.1               # share held out from training; split in half into validation and test
MIN_FREQ = 3                 # a word must appear at least this many times in the training data
                             # to get its own vocabulary entry; rarer words become <unk>

# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
BATCH_SIZE = 512
EPOCHS = 30                  # upper limit; early stopping usually ends sooner
PATIENCE = 2                 # epochs without a better val_loss before stopping

# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
MAX_TITLE_LEN = 12           # longest title the model may generate
EVAL_MAX_ROWS = 5000         # test rows used for the exact-match rate
N_SAMPLES = 15               # example predictions saved with each run

# ----------------------------------------------------------------------------
# MLflow (paths are anchored to the project, so it works from any directory)
# ----------------------------------------------------------------------------
EXPERIMENT_NAME = "recipe-title-seq2seq"
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
MLFLOW_ARTIFACTS = PROJECT_ROOT / "mlruns"
