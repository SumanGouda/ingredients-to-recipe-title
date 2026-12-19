import tensorflow as tf


class MaskedAccuracy(tf.keras.metrics.Metric):
    """Next-word accuracy that ignores padding (ID 0)."""

    def __init__(self, name="masked_acc", **kwargs):
        super().__init__(name=name, **kwargs)
        self.hits = self.add_weight(name="hits", initializer="zeros")
        self.total = self.add_weight(name="total", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.int64)
        mask = y_true != 0
        hit = (y_true == tf.argmax(y_pred, axis=-1)) & mask
        self.hits.assign_add(tf.reduce_sum(tf.cast(hit, tf.float32)))
        self.total.assign_add(tf.reduce_sum(tf.cast(mask, tf.float32)))

    def result(self):
        return tf.math.divide_no_nan(self.hits, self.total)
