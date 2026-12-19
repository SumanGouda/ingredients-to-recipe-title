import numpy as np
import tensorflow as tf


def greedy_decode(model, src, sos_id, eos_id, max_len):
    """Generate titles for a padded batch of source IDs.

    Returns one list of token IDs per row, without <sos>, <eos> or padding.
    """
    src = tf.constant(src, dtype=tf.int32)
    n = src.shape[0]
    out = tf.fill((n, 1), sos_id)
    finished = tf.zeros((n,), dtype=tf.bool)
    for _ in range(max_len):
        logits = model((src, out), training=False)
        nxt = tf.argmax(logits[:, -1], axis=-1, output_type=tf.int32)
        nxt = tf.where(finished, 0, nxt)              # pad rows that already ended
        out = tf.concat([out, nxt[:, None]], axis=1)
        finished = finished | (nxt == eos_id) | (nxt == 0)    # <eos> or <pad> ends a title
        if bool(tf.reduce_all(finished)):
            break

    results = []
    for row in out[:, 1:].numpy():
        ids = []
        for t in row:
            if t in (eos_id, 0):
                break
            ids.append(int(t))
        results.append(ids)
    return results


def evaluate_generation(model, df, src_vocab, tgt_vocab, max_len=12, max_rows=5000,
                        n_samples=15, batch_size=256, seed=0):
    """Generate titles for (a sample of) df and compare them with the real ones.

    Returns {"exact_match": share of titles generated exactly right, "samples": text}.
    Titles containing <unk> can never be matched exactly, so the rate is slightly conservative.
    """
    sos, eos = tgt_vocab["<sos>"], tgt_vocab["<eos>"]
    src_words = {i: w for w, i in src_vocab.items()}
    tgt_words = {i: w for w, i in tgt_vocab.items()}

    df = df.sample(min(max_rows, len(df)), random_state=seed)
    src_ids, tgt_ids = df["src_ids"].tolist(), df["tgt_ids"].tolist()

    preds = []
    for i in range(0, len(src_ids), batch_size):
        batch = tf.keras.utils.pad_sequences(src_ids[i:i + batch_size], padding="post", value=0)
        preds += greedy_decode(model, batch, sos, eos, max_len)

    actual = [t[1:-1] for t in tgt_ids]               # drop <sos> and <eos>
    exact = float(np.mean([p == a for p, a in zip(preds, actual)]))

    samples = []
    for k in range(min(n_samples, len(preds))):
        ingredients = " ".join(src_words[i] for i in src_ids[k][:-1]).replace(" <sep> ", ", ")
        samples.append(
            f"ingredients: {ingredients}\n"
            f"actual:      {' '.join(tgt_words[i] for i in actual[k])}\n"
            f"predicted:   {' '.join(tgt_words[i] for i in preds[k])}\n"
        )
    return {"exact_match": exact, "samples": "\n".join(samples)}
