from tensorflow.keras import Model, layers

_RNN = {"lstm": layers.LSTM, "gru": layers.GRU}
_N_STATES = {"lstm": 2, "gru": 1}      # LSTM keeps (h, c); GRU keeps h only


def build_model(src_vocab_size, tgt_vocab_size, cfg):
    """Build an encoder-decoder from a settings dict (see model_config.py)."""
    rnn_type = cfg["rnn_type"]
    if rnn_type not in _RNN:
        raise ValueError(f"rnn_type must be one of {list(_RNN)}, got {rnn_type!r}")
    RNN, n_states = _RNN[rnn_type], _N_STATES[rnn_type]

    hidden, bidir = cfg["hidden"], cfg["bidirectional"]
    dec_units = hidden * 2 if bidir else hidden      # decoder must match the encoder states

    # encoder
    enc_in = layers.Input(shape=(None,), dtype="int32", name="src")
    src_mask = enc_in != 0                            # True for real tokens, False for padding
    x = layers.Embedding(src_vocab_size, cfg["emb_dim"], mask_zero=True)(enc_in)
    x = layers.Dropout(cfg["emb_dropout"])(x)

    layer_states = []                                 # final states of each encoder layer
    for i in range(cfg["num_layers"]):
        rnn = RNN(hidden, return_sequences=True, return_state=True)
        if bidir:
            rnn = layers.Bidirectional(rnn)
        res = rnn(x, mask=src_mask)                   # explicit mask: needed once layers are stacked
        x, states = res[0], list(res[1:])
        if bidir:                                     # join forward and backward states
            fwd, bwd = states[:n_states], states[n_states:]
            states = [layers.Concatenate()([f, b]) for f, b in zip(fwd, bwd)]
        layer_states.append(states)
    enc_out = x

    # decoder: each layer starts from the matching encoder layer's final states
    dec_in = layers.Input(shape=(None,), dtype="int32", name="dec_in")
    dec_mask = dec_in != 0
    y = layers.Embedding(tgt_vocab_size, cfg["emb_dim"], mask_zero=True)(dec_in)
    y = layers.Dropout(cfg["emb_dropout"])(y)
    for i in range(cfg["num_layers"]):
        y = RNN(dec_units, return_sequences=True, name=f"decoder_{i}")(
            y, initial_state=layer_states[i], mask=dec_mask)

    if cfg["attention"]:
        ctx = layers.Attention(name="attention")([y, enc_out], mask=[None, src_mask])
        y = layers.Concatenate()([y, ctx])

    y = layers.Dropout(cfg["out_dropout"])(y)
    logits = layers.Dense(tgt_vocab_size)(y)
    return Model([enc_in, dec_in], logits)
