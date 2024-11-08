#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/29/24 at 00:51:13

@author: jalcibar
"""
# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 4/1/24 at 16:51:57

@author: jalcibar
"""
import pickle
import arviz as az
import matplotlib.pyplot as plt

import numpy as np
# %% imports
import tensorflow as tf
import tensorflow_probability as tfp

from keras.layers import GlobalAveragePooling1D, Flatten
from keras.models import Sequential

import Code.configs.config as cfg
from Code.src.utils.file_processing import delete_all_files
from Code.src.Prior.priors import *

tfd = tfp.distributions
tfpl = tfp.layers
from tensorflow_probability.python.layers.dense_variational import DenseReparameterization
from tensorflow_probability.python.layers.dense_variational_v2 import DenseVariational
tfb = tfp.bijectors
print(f"TF version {tf.__version__}")
print(f"TFP version {tfp.__version__}")


class CNN:
    def __init__(self, X_train, params):
        super(CNN, self).__init__()

        self.input_shape = X_train.shape[1:]  # X_train shape ndarray(2400,3955,4)
        self.params = params
        self.history = None

        self.model = self.build_model()

    def build_model(self):
        initializer = tf.keras.initializers.GlorotUniform(seed=0)

        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=self.input_shape),

            # First Conv1D layer
            tf.keras.layers.Conv1D(
                filters=self.params["filter_1D"],
                kernel_size=self.params["Kernel_size_1D"],
                padding='same',
                kernel_initializer=initializer,
                activation='relu'
            ),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Flatten(),

            # First Dense layer
            tf.keras.layers.Dense(
                units=self.params["FC_layer1"],
                activation=self.params["activation"],
                kernel_initializer=initializer
            ),


            # Output layer
            tf.keras.layers.Dense(
                units=1,
                activation=None,
                kernel_initializer=initializer
            )
        ])

        # Compile the model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.params["learning_rate"]),
            loss='mse'  # Changed from negative log likelihood to MSE for regular CNN
        )

        return model

    def get_model(self):
        return self.model

    def train_model(self, X_train, Y_train, check_path, history_path):
        # Delete results path images to save the new ones
        delete_all_files(cfg.ckpt_path)
        delete_all_files(cfg.his_path)

        model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=check_path,
            save_weights_only=True,
            monitor='loss',
            mode='min',
            verbose=1,
            save_best_only=True)

        reduce_lr_on_plateau = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='loss',
            factor=0.5,
            min_lr=1e-5,
            patience=200,
            min_delta=1e-9,
            verbose=1,
            mode='min')

        early_stopping_callback = tf.keras.callbacks.EarlyStopping(
            monitor='loss',
            patience=1500,
            verbose=1,
            mode='min',
            min_delta=1e-9,
            restore_best_weights=True)

        callbacks = [reduce_lr_on_plateau, model_checkpoint_callback, early_stopping_callback]
        self.model.summary()

        print('')
        print('** Fitting model for {} epochs **'.format(self.params["epochs"]))
        self.history = self.model.fit(
            X_train,
            Y_train,
            batch_size=self.params["batch_size"],
            epochs=self.params["epochs"],
            callbacks=callbacks,
            validation_split=0.2,
            verbose=True)

        print('** Final loss: {} **'.format(min(self.history.history['loss'])))
        self.model.load_weights(check_path)

        # Save training history
        print("Saving History")
        with open(history_path, 'wb') as file_pi:
            pickle.dump(self.history.history, file_pi)

        return self.history.history

    def evaluate_model(self, x_test):
        # Simple prediction for regular CNN (no uncertainty estimation)
        predictions = self.model.predict(x_test)
        return {
            'Predictions': np.squeeze(predictions)
        }

