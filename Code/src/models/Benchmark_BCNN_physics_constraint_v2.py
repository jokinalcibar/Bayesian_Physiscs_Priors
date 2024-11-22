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
import math
from Code.src.Prior.priors import *
import arviz as az
import matplotlib.pyplot as plt
from keras.engine.data_adapter import TensorLikeDataAdapter
from keras.engine.data_adapter import _get_tensor_types, _process_tensorlike, broadcast_sample_weight_modes, pack_x_y_sample_weight, _check_data_cardinality
from keras.engine import training_utils

import Code.configs.config as cfg
from Code.src.utils.file_processing import delete_all_files

# from keras.models import Sequential

tfd = tfp.distributions
tfpl = tfp.layers


class FeatureExtractor(tf.keras.Model):
    def __init__(self, input_shape, params):
        super().__init__()
        self.input_shp = input_shape
        self.params = params

        kl_divergence_fn = lambda q, p, _: tfd.kl_divergence(q, p) / input_shape.shape[0]

        # Use the same convolutional layer setup as in BayesPINN
        self.conv1d = tf.keras.layers.Conv1D(
            input_shape=self.input_shp,
            filters=params["filter_1D"],
            kernel_size=params["Kernel_size_1D"],
            activation=params["activation"]
        )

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

        self.global_avg = tf.keras.layers.GlobalAveragePooling1D()
        self.flatten = tf.keras.layers.Flatten()

    def call(self, inputs, training=None, mask=None):
        x = self.conv1d(inputs)
        x = self.global_avg(x)
        x = self.flatten(x)
        return x



class BayesPINN(tf.keras.Model):
    def __init__(self, X_train, params):
        super().__init__()
        # X_train = (926,4385,4)
        self.input_shp = X_train.shape[1:]
        self.params = params
        self.history = None
        self.loss_tracker = Mean(name="loss")
        self.elbo_tracker = Mean(name="elbo")
        self.mse_tracker = MeanSquaredError(name="mse")
        self.phy_tracker = Mean(name='phy_loss')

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

        # self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.params["learning_rate"])
        negloglik = lambda y, rv_y: -rv_y.log_prob(y)
        self.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.params["learning_rate"]), loss=negloglik)

    def call(self, inputs, training=None, mask=None):
        x = self.conv1d(inputs)
        x = self.global_avg(x)
        x = self.flatten(x)
        x = self.dense1(x)
        x = self.dense2(x)
        return self.distribution_lambda(x)


    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None):
        # Base ELBO (NLL + KL)
        elbo = self.compiled_loss(
            y, y_pred, sample_weight, regularization_losses=self.losses
        )

        # capacity predictions
        capacity_mean = tf.squeeze(y_pred.mean())
        # tf.print("Capacity mean:", capacity_mean)

        # Cycles are the last feature
        cycles = tf.cast(x[:, 0, -1], tf.float32)
        # tf.print("cycles:", cycles)

        def compute_batch_penalties():
            """Compute penalties for all consecutive pairs in the batch"""
            capacity_pairs = tf.stack([capacity_mean[:-1], capacity_mean[1:]], axis=1)
            cycle_pairs = tf.stack([cycles[:-1], cycles[1:]], axis=1)


            capacity_diffs = capacity_pairs[:, 1] - capacity_pairs[:, 0]
            # tf.print("Capacity differences:", capacity_diffs)
            cycle_diffs = cycle_pairs[:, 1] - cycle_pairs[:, 0]


            valid_pairs = tf.greater(cycle_diffs, 0)
            # tf.print("valid_pairs:", valid_pairs)

            penalties = tf.where(
                valid_pairs,
                tf.nn.relu(capacity_diffs),
                tf.zeros_like(capacity_diffs)
            )
            # tf.print("Individual penalties:", penalties)

            # Return mean penalty across valid pairs
            num_valid = tf.reduce_sum(tf.cast(valid_pairs, tf.float32))
            total_penalty = tf.reduce_sum(penalties)

            return tf.cond(
                num_valid > 0,
                lambda: total_penalty / num_valid,
                lambda: tf.constant(0.0, dtype=tf.float32)
            )

        monotonic_penalty = tf.cond(
            tf.greater(tf.shape(capacity_mean)[0], 1),
            compute_batch_penalties,
            lambda: tf.constant(0.0, dtype=tf.float32)
        )

        total_loss = self.params["lambda_elbo"] * elbo + self.params["lambda_phy"] * monotonic_penalty

        # Update metrics
        self.elbo_tracker.update_state(elbo)
        self.phy_tracker.update_state(monotonic_penalty)
        self.loss_tracker.update_state(total_loss)

        # tf.print("\nDebugging values:")
        # tf.print("Capacity mean:", capacity_mean)
        # tf.print("Capacity differences:", capacity_diffs)
        # tf.print("Valid pairs:", valid_pairs)
        # tf.print("Individual penalties:", penalties)
        # tf.print("Total penalty:", total_penalty)
        # tf.print("Number of valid pairs:", num_valid)
        # tf.print("Mean penalty:", total_penalty / num_valid)

        return total_loss

    @property
    def metrics(self):
        return [self.loss_tracker, self.elbo_tracker, self.phy_tracker]

    def get_weights_biases(self):
        return [layer.get_weights() for layer in self.layers if
                isinstance(layer, (
                    tfpl.Convolution1DReparameterization, tfpl.Convolution1DFlipout, tfpl.DenseFlipout, tf.keras.layers.Conv1D, tfpl.DenseReparameterization))]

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
        # self.compile(optimizer=self.optimizer)



        print('** Fitting model for {} epochs **'.format(self.params["epochs"]))
        self.history = self.fit(
            X_train,
            Y_train,
            batch_size=self.params["batch_size"],
            epochs=self.params["epochs"],
            callbacks=callbacks,
            validation_split=0.2,
            # shuffle='batch',
            shuffle=True,
            verbose=True)

        print('** Final loss: {} **'.format(np.min(self.history.history['loss'])))
        self.load_weights(check_path)

        # Save training history
        print("Saving History")
        with open(history_path, 'wb') as file_pi:
            pickle.dump(self.history.history, file_pi)

        return self.history.history

    def posterior_predictive_check(self, x_test, y_test, num_samples=100):
        posterior_predictive_samples = []
        for _ in range(num_samples):
            y_pred = self(x_test)
            posterior_predictive_samples.append(y_pred.mean().numpy())

        posterior_predictive_samples = np.array(posterior_predictive_samples)

        # Reshape to (1, num_samples, length of x_test)
        posterior_predictive_samples = posterior_predictive_samples.reshape(1, num_samples, -1)

        posterior_trace = az.from_dict(
            observed_data={"observations": y_test},
            posterior_predictive={"observations": posterior_predictive_samples},
            coords={"observation": np.arange(len(y_test))},
            dims={"observations": ["observation"]}
        )

        az.plot_ppc(posterior_trace, group="posterior", observed=True, num_pp_samples=20)
        plt.title("Posterior Predictive Check")
        plt.savefig(f"./results/final/experiment/img/Posterior_predictive_check.png")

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
