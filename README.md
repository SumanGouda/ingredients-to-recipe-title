# Recipe Title Seq2Seq

A sequence-to-sequence model that generates a recipe title from a list of ingredients. The architecture (LSTM or GRU, unidirectional or bidirectional, with or without attention) is switched from a single settings file, and every training run is tracked with MLflow.

Built with TensorFlow/Keras on the [RecipeNLG](https://recipenlg.cs.put.poznan.pl/) dataset.

```
ingredients: chicken, rice, onion, garlic, soy sauce   ->   title: chicken fried rice
```

## Features

- **Switchable architectures.** Choose between LSTM and GRU, bidirectional encoders, stacked layers and attention by changing one value in `model_config.py`. No training code needs to change.
- **Order-independent input.** Ingredients are a set, not a sequence. They are shuffled every epoch during training so the model does not learn an arbitrary order.
- **Masked training and evaluation.** Padding is ignored by the loss, the metric and the attention mechanism.
- **Leak-free preprocessing.** Vocabularies are built from the training split only.
- **Experiment tracking.** Parameters, per-epoch metrics, test results, vocabularies, sample predictions and the trained model are logged to MLflow for every run.
- **Reproducible.** One seed controls the split, shuffling and weight initialisation. Dependencies are pinned with `uv`.

## How it works

### Data

Each example pairs the recipe's ingredient list (the `NER` column) with its title.

- Ingredients are lower-cased and tokenised, then joined with a `<sep>` token between ingredients.
- Titles are tokenised and wrapped in `<sos>` and `<eos>` tokens.
- The data is split 90% train, 5% validation and 5% test.
- Vocabularies are built from the training split. Words seen fewer than `MIN_FREQ` times map to `<unk>`.
- Training rows whose title contains `<unk>` are removed, so the model never learns to output it.

### Model

An encoder-decoder trained with teacher forcing.

| Component | Description |
|---|---|
| Encoder | Embedding, then one or more LSTM/GRU layers, optionally bidirectional |
| Decoder | Embedding, then LSTM/GRU layers initialised from the encoder's final states |
| Attention | Optional. The decoder attends over all encoder outputs, with padding masked out |
| Output | Dropout, then a dense layer over the title vocabulary (logits) |

### Architecture presets

Defined in `model_config.py`:

| Preset | Cell | Bidirectional | Attention |
|---|---|---|---|
| `lstm` | LSTM | no | no |
| `bilstm` | LSTM | yes | no |
| `lstm_attention` | LSTM | no | yes |
| `bilstm_attention` | LSTM | yes | yes |
| `gru` | GRU | no | no |
| `gru_attention` | GRU | no | yes |
| `bigru_attention` | GRU | yes | yes |

Embedding size, hidden units, number of stacked layers and the two dropout rates are also set there. You can edit a preset or add your own.

### Metrics

- **Loss:** cross-entropy over title tokens, ignoring padding.
- **Masked accuracy:** next-word accuracy under teacher forcing, ignoring padding. It measures one-step predictions, not whole titles.
- **Exact match:** share of test titles that greedy decoding reproduces word for word. This is strict, because many recipes have several valid titles.

## Project structure

```
.
├── config/
│   ├── config.py              # paths, split, training, evaluation and MLflow settings
│   └── model_config.py        # architecture presets (edit ACTIVE to switch)
├── core/
│   └── data_loader.py         # downloads the dataset from Kaggle
├── utils/
│   ├── build_model_helpers.py # data loading, vocabulary building, encoding
│   ├── tf_batching.py         # tf.data pipeline with per-epoch ingredient shuffling
│   ├── tf_metrics.py          # masked accuracy
│   ├── tf_model.py            # config-driven model builder
│   └── tf_inference.py        # greedy decoding and test-set generation metrics
├── train.py                   # split, train, evaluate and log to MLflow
├── pyproject.toml
└── uv.lock
```

## Getting started

### Requirements

- Python 3.12 or 3.13
- [uv](https://docs.astral.sh/uv/)
- A Kaggle account and API token
- A GPU is strongly recommended for training

### Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
uv sync
```

### Kaggle credentials

Create a Kaggle API token and store it in a `.env` file in the project root:

```
KAGGLE_API_TOKEN=KGAT_xxxxxxxxxxxxxxxx
```

`.env` is listed in `.gitignore`. Never commit it.

### Prepare the data

The dataset is not included in this repository. Download a subset and run the preprocessing step:

```bash
uv run python -m core.data_loader
<your preprocessing command>
```

This writes `data/raw/recipes_500000.csv` and the cleaned file `data/process/recipes_500000_cleaned.csv`. The number of rows and file names are set in `config/config.py`.

### Train

1. Choose an architecture by setting `ACTIVE` in `config/model_config.py`:

   ```python
   ACTIVE = "bilstm_attention"
   ```

2. Run training from the project root:

   ```bash
   uv run python train.py
   ```

Training stops early when validation loss stops improving and restores the best weights. The test set is evaluated once at the end.

### View the results

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://localhost:5000 to compare runs. Each run is named `<preset>_<data file>_<timestamp>` and tagged with its preset.

| Logged | Details |
|---|---|
| Parameters | Data file, split, vocabulary sizes, dropped-row counts, training settings, every model setting, total parameters |
| Metrics (per epoch) | Training and validation loss and masked accuracy |
| Metrics (final) | `best_val_loss`, `best_epoch`, `test_loss`, `test_masked_acc`, `test_exact_match` |
| Artifacts | `vocabs.json`, `model_config.json`, `sample_predictions.txt`, `model.keras` |

## Training on Google Colab

A ready-made notebook, `Train on Colab.ipynb`, clones the repository, installs the missing packages, rebuilds the data, trains the selected preset and copies the MLflow results to Google Drive. Set the runtime to a GPU before running it.

## Configuration

| File | Controls |
|---|---|
| `config/config.py` | Paths, data cleaning range, split fraction, vocabulary threshold, seed, batch size, epochs, early-stopping patience, evaluation size, MLflow locations |
| `config/model_config.py` | Architecture presets and the active preset |

## Results

Early experiments on a 200k-row subset, using validation loss (lower is better):

| Model | Best validation loss |
|---|---|
| LSTM | 2.478 |
| LSTM + attention | 2.499 |
| BiLSTM + attention | 2.423 |
| BiLSTM + attention + dropout | 2.403 |

Larger data and a bigger embedding improved results further, but the validation split changed between those runs, so they are not directly comparable. Current results for every run are in MLflow.

Validation loss in this range reflects a limit of the data as much as the model. Many titles cannot be inferred from ingredients alone, and many recipes have several valid names.

## Limitations

- **Closed vocabulary.** The model works at word level and cannot produce a word it did not see in training. Subword tokenisation or a copy mechanism would address this.
- **Greedy decoding.** Titles are generated one most-likely word at a time. Beam search may give better titles.
- **Strict exact match.** A reasonable title that differs from the reference counts as wrong.

## Dataset and licence

The data comes from RecipeNLG (Bień et al., 2020). Its terms allow non-commercial research and education use only, so the dataset is not redistributed here and must be downloaded by each user.

## Acknowledgements

- RecipeNLG dataset, Poznan University of Technology
- TensorFlow/Keras and MLflow
