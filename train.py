# Copyright 2017 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
#
# Modifications Copyright 2017 Arm Inc. All Rights Reserved.
# Added model dimensions as command line argument and changed to Adam optimizer
#
#

import argparse
import os
import sys

import numpy as np
import tensorflow as tf

from input_data import get_data
import models

FLAGS = None
SAMPLE_RATE = 16000


class ConfusionMatrixDisplay(tf.keras.callbacks.Callback):
    def __init__(self, X_val, Y_val):
        self.X_val = X_val
        self.Y_val = Y_val

    def on_epoch_end(self, epoch, logs={}):
        pred = self.model.predict(self.X_val)
        max_pred = np.argmax(pred, axis=1)
        max_y = np.argmax(self.Y_val, axis=1)
        conf_matrix = tf.math.confusion_matrix(max_y, max_pred).numpy()
        bad = conf_matrix[0]
        good = conf_matrix[1]
        print("        misses: {}/{} gut and {}/{} schlecht".format(
            good[0], good[0] + good[1], bad[1], bad[0] + bad[1]))


def main(_):
    # We want to see all the logging messages for this tutorial.
    logger = tf.get_logger()
    logger.setLevel('INFO')

    model_settings = models.prepare_model_settings(FLAGS.dct_coefficient_count)

    model = models.create_model(model_settings)
    model.summary()

    time_steps = model_settings['spectrogram_length']
    feature_count = model_settings['dct_coefficient_count']
    empty_x = np.empty((0, time_steps, feature_count), dtype=np.float32)
    empty_ids = np.empty((0,), dtype='|S120')

    if FLAGS.rescan:
        if os.path.exists('all-waves.npz'):
            old_data = np.load('all-waves.npz', mmap_mode='r')
            old_x = old_data['x']
            old_ids = old_data['id']
        else:
            old_data = None
            old_x = empty_x
            old_ids = empty_ids
        x_train, y_train, train_ids = get_data(
            FLAGS.data_good,
            FLAGS.data_bad,
            model_settings,
            old_x=old_x,
            old_ids=old_ids,
        )
        if old_data is not None:
            old_data.close()
        np.savez('all-waves.npz', x=x_train, y=y_train, id=train_ids)
    else:
        with np.load('all-waves.npz', mmap_mode='r') as data:
            x_train = data['x']
            y_train = data['y']
            train_ids = data['id']

    validation_good = FLAGS.validation_good
    validation_bad = FLAGS.validation_bad
    validation_files = []
    if validation_good and validation_bad:
        validation_files = (
            tf.io.gfile.glob(os.path.join(validation_good, '*.wav'))
            + tf.io.gfile.glob(os.path.join(validation_bad, '*.wav'))
        )

    if validation_files:
        x_val, y_val, validation_ids = get_data(
            validation_good,
            validation_bad,
            model_settings,
            old_x=empty_x,
            old_ids=empty_ids,
        )
        validation_id_set = {value.decode('utf-8') for value in validation_ids}
        train_id_text = [value.decode('utf-8') for value in train_ids]
        keep = np.asarray(
            [value not in validation_id_set for value in train_id_text], dtype=bool
        )
        overlap_count = int(np.count_nonzero(~keep))
        if overlap_count:
            print(f'Excluding {overlap_count} training rows that overlap validation IDs.')
            x_train = x_train[keep]
            y_train = y_train[keep]
            train_ids = train_ids[keep]
        print(f'Using external validation files: {len(x_val)} examples.')
    else:
        # If no external validation directories were provided, reserve 5% of
        # each class from the cached training set for early stopping.
        labels = np.argmax(y_train, axis=1)
        rng = np.random.default_rng(FLAGS.seed)
        train_indices = []
        validation_indices = []
        for label in (0, 1):
            indices = np.flatnonzero(labels == label)
            rng.shuffle(indices)
            holdout = max(1, int(round(len(indices) * 0.05)))
            validation_indices.extend(indices[:holdout].tolist())
            train_indices.extend(indices[holdout:].tolist())
        train_indices = np.asarray(train_indices, dtype=np.int64)
        validation_indices = np.asarray(validation_indices, dtype=np.int64)
        # The indices were gathered class-by-class. Shuffle them globally
        # before materializing arrays; a small tf.data shuffle buffer cannot
        # mix a large class-0 block with a class-1 block.
        rng.shuffle(train_indices)
        rng.shuffle(validation_indices)
        x_val, y_val = x_train[validation_indices], y_train[validation_indices]
        x_train, y_train = x_train[train_indices], y_train[train_indices]
        print(f'Using internal stratified validation split: {len(x_val)} examples.')

    x_train = np.asarray(x_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)
    x_val = np.asarray(x_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)
    if not len(x_train) or not len(x_val):
        raise ValueError('Training and validation data must both contain examples.')

    train_labels = np.argmax(y_train, axis=1)
    validation_labels = np.argmax(y_val, axis=1)
    class_counts = np.bincount(train_labels, minlength=2).astype(np.float32)
    validation_counts = np.bincount(validation_labels, minlength=2).astype(np.float32)
    if np.any(class_counts == 0) or np.any(validation_counts == 0):
        raise ValueError('Training and validation data must both contain both classes.')
    class_weights = len(train_labels) / (2.0 * class_counts)
    train_sample_weights = class_weights[train_labels]
    validation_weights = len(validation_labels) / (2.0 * validation_counts)
    validation_sample_weights = validation_weights[validation_labels]
    feature_mean = tf.constant(x_train.mean(axis=(0, 1)), dtype=tf.float32)

    model.save('saved.model.keras')

    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=FLAGS.learning_rate, weight_decay=1e-4
    )
    model.compile(
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.01),
        optimizer=optimizer,
        metrics=[tf.keras.metrics.CategoricalAccuracy(name='accuracy')],
    )

    earlystop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=FLAGS.patience, restore_best_weights=True,
        min_delta=0.0001)
    saver = tf.keras.callbacks.ModelCheckpoint(
        filepath='saved.model/best.weights.h5',
        save_weights_only=True,
        save_best_only=True,
        monitor='val_loss',
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=4, min_lr=1e-5, verbose=1
    )

    def augment(sample, target, weight):
        shift = tf.random.uniform([], minval=-5, maxval=6, dtype=tf.int32)
        sample = tf.roll(sample, shift=shift, axis=0)
        frequency_width = tf.random.uniform(
            [], minval=0, maxval=feature_count - 32 + 1, dtype=tf.int32
        )
        frequency_start = tf.random.uniform(
            [], minval=0, maxval=feature_count - frequency_width + 1, dtype=tf.int32
        )
        frequency_mask = tf.logical_and(
            tf.range(feature_count) >= frequency_start,
            tf.range(feature_count) < frequency_start + frequency_width,
        )
        sample = tf.where(frequency_mask[None, :], feature_mean[None, :], sample)
        time_width = tf.random.uniform([], minval=0, maxval=7, dtype=tf.int32)
        time_start = tf.random.uniform(
            [], minval=0, maxval=time_steps - time_width + 1, dtype=tf.int32
        )
        time_mask = tf.logical_and(
            tf.range(time_steps) >= time_start,
            tf.range(time_steps) < time_start + time_width,
        )
        sample = tf.where(time_mask[:, None], feature_mean[None, :], sample)
        return sample, target, weight

    train_dataset = (
        tf.data.Dataset.from_tensor_slices(
            (x_train, y_train, train_sample_weights)
        )
        .shuffle(min(len(x_train), 4096), seed=FLAGS.seed, reshuffle_each_iteration=True)
        .map(augment, num_parallel_calls=4, deterministic=False)
        .batch(FLAGS.batch_size)
        .prefetch(2)
    )
    validation_dataset = (
        tf.data.Dataset.from_tensor_slices(
            (x_val, y_val, validation_sample_weights)
        )
        .batch(FLAGS.batch_size)
        .prefetch(2)
    )
    os.makedirs('saved.model', exist_ok=True)
    model.fit(
        train_dataset,
        epochs=FLAGS.epochs,
        validation_data=validation_dataset,
        callbacks=[earlystop, saver, reduce_lr,
                   ConfusionMatrixDisplay(X_val=x_val, Y_val=y_val)],
        verbose=2,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--data_good',
        type=str,
        default='gut',
        help="""\
      Subdirs with good examples.
      """)
    parser.add_argument(
        '--data_bad',
        type=str,
        default='schlecht',
        help="""\
        Subdirs with bad examples.
        """)
    parser.add_argument(
        '--rescan',
        action='store_true',
        help="Rescan the wav files")
    parser.add_argument(
        '--epochs',
        type=int,
        default=300,
        help="Maximum number of training epochs")
    parser.add_argument(
        '--patience',
        type=int,
        default=12,
        help='Early-stopping patience in validation epochs')
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=0.0008,
        help='AdamW learning rate (best validation sweep: 0.0008)')
    parser.add_argument(
        '--validation_good',
        type=str,
        default=None,
        help='Optional external good validation WAV directory')
    parser.add_argument(
        '--validation_bad',
        type=str,
        default=None,
        help='Optional external bad validation WAV directory')
    parser.add_argument(
        '--seed',
        type=int,
        default=20261101,
        help='Random seed for data augmentation and fallback validation split')
    parser.add_argument(
        '--dct_coefficient_count',
        type=int,
        default=36,
        help='How many bins to use for the MFCC fingerprint',)
    parser.add_argument(
        '--batch_size',
        type=int,
        default=128,
        help='How many items to train with at once',)

    FLAGS, unparsed = parser.parse_known_args()
    tf.compat.v1.app.run(main=main, argv=[sys.argv[0]] + unparsed)
