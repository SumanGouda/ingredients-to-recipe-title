"""Model architecture settings.

Pick an architecture by changing ACTIVE, or edit / add a preset below.
Nothing else in the project needs to change.
"""

BASE = dict(
    rnn_type="lstm",        # "lstm" or "gru"
    emb_dim=256,            # size of each word vector
    hidden=256,             # units per direction in each RNN layer
    num_layers=1,           # stacked RNN layers (encoder and decoder both use this)
    bidirectional=False,    # encoder reads the ingredients in both directions
    attention=False,        # decoder looks back at every ingredient
    emb_dropout=0.2,        # dropout after each embedding
    out_dropout=0.3,        # dropout before the final Dense layer
)

PRESETS = {
    "lstm":             dict(BASE),
    "bilstm":           dict(BASE, bidirectional=True),
    "lstm_attention":   dict(BASE, attention=True),
    "bilstm_attention": dict(BASE, bidirectional=True, attention=True),
    "gru":              dict(BASE, rnn_type="gru"),
    "gru_attention":    dict(BASE, rnn_type="gru", attention=True),
    "bigru_attention":  dict(BASE, rnn_type="gru", bidirectional=True, attention=True),
}

ACTIVE = "bilstm_attention"
MODEL = PRESETS[ACTIVE]
