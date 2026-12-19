import random
import tensorflow as tf

def shuffle_ingredients(ids, sep_id, eos_id):
    """Shuffle whole ingredients inside one source sequence, keeping <eos> last."""
    items = [[]]
    for i in ids[:-1]:                    # leave out <eos>
        if i == sep_id:
            items.append([])
        else:
            items[-1].append(i)
    random.shuffle(items)
    out = []
    for item in items:
        out += item + [sep_id]
    out[-1] = eos_id                      # last <sep> becomes <eos>
    return out


def make_ds(df, sep_id, eos_id, shuffle=False, batch_size=128):
    """Turn a DataFrame of src_ids/tgt_ids into batches of ((src, dec_in), dec_out)."""
    rows = list(zip(df["src_ids"], df["tgt_ids"]))
    spec = tf.TensorSpec(shape=(None,), dtype=tf.int32)

    def gen():
        for src, tgt in rows:
            yield (shuffle_ingredients(src, sep_id, eos_id) if shuffle else src), tgt

    ds = tf.data.Dataset.from_generator(gen, output_signature=(spec, spec))
    if shuffle:
        ds = ds.shuffle(len(rows))
    ds = ds.padded_batch(batch_size)      # pads with 0 = <pad>
    ds = ds.map(lambda s, t: ((s, t[:, :-1]), t[:, 1:]))
    return ds.prefetch(tf.data.AUTOTUNE)
