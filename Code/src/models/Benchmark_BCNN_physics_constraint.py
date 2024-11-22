#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 11/2/24 at 11:11:39

@author: jalcibar
"""
import pickle

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from keras.layers import GlobalAveragePooling1D, Flatten
from keras.metrics import MeanAbsoluteError, Mean, MeanSquaredError
from keras.src.engine import data_adapter
from Code.src.Prior.priors import *

import Code.configs.config as cfg
from Code.src.utils.file_processing import delete_all_files

# from keras.models import Sequential

tfd = tfp.distributions
tfpl = tfp.layers


class BayesianPINN(tf.keras.Model):
    def __init__(self, X_train, params, alpha=1, beta=1, rho=0.3):
        super().__init__()
        # X_train = (926,4385,4)
        self.input_shp = X_train.shape[1:]  # (4385,4)
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.params = params
        self.history = None
        self.loss_tracker = Mean(name="loss")
        self.nll_tracker = Mean(name="nll")
        self.kl_tracker = Mean(name="kl")
        self.mae_metric = MeanAbsoluteError(name="mae")
        self.mse_metric = MeanSquaredError(name="mse")

        # Create the model layers directly as class attributes instead of a Sequential model
        kl_divergence_fn = lambda q, p, _: tfd.kl_divergence(q, p) / X_train.shape[0]

        # self.conv1d = tf.keras.layers.Conv1D(
        #     input_shape=self.input_shp,
        #     filters=params["filter_1D"],
        #     kernel_size=params["Kernel_size_1D"],
        #     activation=params["activation"]
        # )

        self.conv1d = tfpl.Convolution1DReparameterization(
            input_shape=self.input_shp, filters=params["filter_1D"],
            kernel_size=params["Kernel_size_1D"], activation=params["activation"],
            kernel_prior_fn=isotropic_gaussian_prior,
            kernel_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=isotropic_gaussian_prior,
            bias_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            bias_divergence_fn=kl_divergence_fn,
        )

        self.global_avg = GlobalAveragePooling1D()
        self.flatten = Flatten()

        self.dense1 = tfpl.DenseReparameterization(
            units=params["FC_layer1"],
            activation=params["activation"],
            kernel_prior_fn=isotropic_gaussian_prior,
            kernel_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=isotropic_gaussian_prior,
            bias_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            bias_divergence_fn=kl_divergence_fn,
        )

        self.dense2 = tfpl.DenseReparameterization(
            units=2,
            activation=None,
            kernel_prior_fn=isotropic_gaussian_prior,
            kernel_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=isotropic_gaussian_prior,
            bias_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            bias_divergence_fn=kl_divergence_fn,
        )

        self.distribution_lambda = tfpl.DistributionLambda(lambda t: tfd.Normal(
            loc=t[..., :1],
            scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])
        ))

        self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.params["learning_rate"])

    def call(self, inputs, training=None, mask=None):
        x = self.conv1d(inputs)
        x = self.global_avg(x)
        x = self.flatten(x)
        x = self.dense1(x)
        x = self.dense2(x)
        return self.distribution_lambda(x)

    @staticmethod
    def unpack_x_y_sample_weight(data):

        if isinstance(data, list):
            data = tuple(data)
        if not isinstance(data, tuple):
            return data, None, None
        elif len(data) == 1:
            return data[0], None, None
        elif len(data) == 2:
            return data[0], data[1], None
        elif len(data) == 3:
            return data[0], data[1], data[2]
        else:
            error_msg = (
                "Data is expected to be in format `x`, `(x,)`, `(x, y)`, "
                "or `(x, y, sample_weight)`, found: {}"
            ).format(data)
            raise ValueError(error_msg)


    def train_step(self, data):
        x, y, sample_weight = data_adapter.unpack_x_y_sample_weight(data)

        with tf.GradientTape() as tape_outer:
            with tf.GradientTape() as tape_inner:
                time = x[..., 3]  # Shape will be (None, 4385)
                time_watched = tf.expand_dims(time, axis=-1)  # Shape (None, 4385, 1)
                tape_inner.watch(time_watched)
                # Get predicted distribution
                y_pred = self(x)
                predicted_mean = y_pred.mean()

            # Calculate gradient of predicted capacity with respect to time
            dcdt = tape_inner.gradient(predicted_mean, time_watched)
            # Physics-based loss: penalize positive gradients
            phy_loss = tf.reduce_mean(tf.square(tf.nn.relu(dcdt)))

            # Negative log likelihood
            nll = -tf.reduce_mean(y_pred.log_prob(y))
            # KL divergence
            kl = sum(self.losses)  # IMPORTANT!! Already scaled in layer definition

            loss = self.alpha * nll + self.beta * kl + self.rho * phy_loss

        # Get gradients and update weights
        gradients = tape_outer.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))

        # Compute our own metrics
        self.loss_tracker.update_state(loss)
        self.nll_tracker.update_state(nll)
        self.kl_tracker.update_state(kl)
        self.mae_metric.update_state(y, predicted_mean)
        self.mse_metric.update_state(y, predicted_mean)

        return {
            "loss": self.loss_tracker.result(),
            "nll": self.nll_tracker.result(),
            "kl": self.kl_tracker.result(),
            "mae": self.mae_metric.result(),
            "mse": self.mse_metric.result()
        }

    def train_step(self, data):
        x, y = data

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            predicted_mean = y_pred.mean()
            nll = -tf.reduce_mean(y_pred.log_prob(y))
            kl = sum(self.losses)
            loss = nll + kl

        # Get gradients and update weights
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))

        # Compute our own metrics
        self.loss_tracker.update_state(loss)
        self.nll_tracker.update_state(nll)
        self.kl_tracker.update_state(kl)
        self.mae_metric.update_state(y, predicted_mean)
        self.mse_metric.update_state(y, predicted_mean)

        return {
            "loss": self.loss_tracker.result(),
            "nll": self.nll_tracker.result(),
            "kl": self.kl_tracker.result(),
            "mae": self.mae_metric.result(),
            "mse": self.mse_metric.result()
        }

    @property
    def metrics(self):
        return [self.loss_tracker, self.mae_metric]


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
            factor=0.75,
            min_lr=1e-5,
            patience=100,
            min_delta=1e-9,
            verbose=1,
            mode='min')

        early_stopping_callback = tf.keras.callbacks.EarlyStopping(
            monitor='loss',
            patience=200,
            verbose=1,
            mode='min',
            min_delta=1e-9,
            restore_best_weights=True)

        callbacks = [reduce_lr_on_plateau, model_checkpoint_callback, early_stopping_callback]
        self.compile(optimizer=self.optimizer)

        print('** Fitting model for {} epochs **'.format(self.params["epochs"]))
        self.history = self.fit(  # Call self.fit instead of self.model.fit
            X_train,
            Y_train,
            batch_size=self.params["batch_size"],
            epochs=self.params["epochs"],
            callbacks=callbacks,
            validation_split=0.2,
            verbose=True)

        print('** Final loss: {} **'.format(np.min(self.history.history['loss'])))
        self.load_weights(check_path)

        # Save training history
        print("Saving History")
        with open(history_path, 'wb') as file_pi:
            pickle.dump(self.history.history, file_pi)

        return self.history.history

    def evaluate_model(self, x_test, mc_iterations=100):
        predictions = []
        aleatoric_variances = []

        for _ in range(mc_iterations):
            pred_distribution = self(x_test)
            predictions.append(pred_distribution.mean().numpy())
            aleatoric_variances.append(pred_distribution.variance().numpy())

        predictions = np.stack(predictions, axis=1)
        aleatoric_variances = np.stack(aleatoric_variances, axis=1)

        # Epistemic uncertainty
        prediction_mean = np.mean(predictions, axis=1)
        epistemic_variance = np.var(predictions, axis=1)

        # Aleatoric uncertainty (average of the model's predicted variances)
        aleatoric_variance = np.mean(aleatoric_variances, axis=1)

        # Total uncertainty (law of total variance)
        total_variance = epistemic_variance + aleatoric_variance

        return {
            'Pred_mean': np.squeeze(prediction_mean),
            'Epistemic': np.squeeze(np.sqrt(epistemic_variance)),
            'Aleatoric': np.squeeze(np.sqrt(aleatoric_variance)),
            'Total_Unc': np.squeeze(np.sqrt(total_variance))
        }
