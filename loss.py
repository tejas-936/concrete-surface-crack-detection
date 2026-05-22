import tensorflow as tf
import numpy as np
import config

def weighted_ordinal_loss(num_classes=4):
    cost_matrix = np.array([
        [0, 1, 2, 3],
        [1, 0, 1, 2],
        [2, 1, 0, 1],
        [3, 2, 1, 0]
    ], dtype=np.float32)

    cost_tensor = tf.constant(cost_matrix, dtype=tf.float32)

    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0)
        true_class = tf.argmax(y_true, axis=1)
        costs = tf.gather(cost_tensor, true_class)
        weighted_pred = y_pred * costs
        ordinal_penalty = tf.reduce_sum(weighted_pred, axis=1)
        ce_loss = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=1)
        combined_loss = ce_loss + 0.5 * ordinal_penalty
        return tf.reduce_mean(combined_loss)

    return loss
