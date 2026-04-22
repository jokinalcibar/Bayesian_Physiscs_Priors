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
from keras.layers import GlobalAveragePooling1D, Flatten

import Code.configs.config as cfg
from Code.src.Prior.priors import *
from Code.src.utils.file_processing import delete_all_files

tfd = tfp.distributions
tfpl = tfp.layers
tfb = tfp.bijectors


class BCNN(tf.keras.Model):
    def __init__(self, X_train, params, weights_biases=None):
        super(BCNN, self).__init__()

        self.input_shp = X_train.shape[1:]  # X_train shape ndarray(2400,3955,4)
        self.params = params
        self.history = None

        # kl_divergence_fn = lambda q, p, _: tfd.kl_divergence(q, p) / X_train.shape[0]
        kl_divergence_fn = lambda q, p, _: (params["beta"] * tfd.kl_divergence(q, p) / X_train.shape[0])



        # Create physics based custom priors
        conv_kernel_prior = create_custom_prior_flipout(weights_biases[0][0], weights_biases[0][1])
        conv_bias_prior = create_custom_prior_flipout(weights_biases[0][2], weights_biases[0][3])
        dense1_kernel_prior = create_custom_prior_flipout(weights_biases[1][0], weights_biases[1][1])
        dense1_bias_prior = create_custom_prior_flipout(weights_biases[1][2], weights_biases[1][3])
        dense2_kernel_prior = create_custom_prior_flipout(weights_biases[2][0], weights_biases[2][1])
        dense2_bias_prior = create_custom_prior_flipout(weights_biases[2][2], weights_biases[2][3])

        # Create physics based custom trainable posteriors
        conv_kernel_posterior = create_custom_posterior_flipout(weights_biases[0][0], weights_biases[0][1])
        conv_bias_posterior = create_custom_posterior_flipout(weights_biases[0][2], weights_biases[0][3])
        dense1_kernel_posterior = create_custom_posterior_flipout(weights_biases[1][0], weights_biases[1][1])
        dense1_bias_posterior = create_custom_posterior_flipout(weights_biases[1][2], weights_biases[1][3])
        dense2_kernel_posterior = create_custom_posterior_flipout(weights_biases[2][0], weights_biases[2][1])
        dense2_bias_posterior = create_custom_posterior_flipout(weights_biases[2][2], weights_biases[2][3])

        if params["prior"] == "physics":
            conv_kernel_prior_1 = conv_kernel_prior
            conv_bias_prior_1 = conv_bias_prior
            conv_kernel_posterior_1 = conv_kernel_posterior
            conv_bias_posterior_1 = conv_bias_posterior
            kernel_prior_1 = dense1_kernel_prior
            bias_prior_1 = dense1_bias_prior
            kernel_posterior_1 = dense1_kernel_posterior
            bias_posterior_1 = dense1_bias_posterior
            kernel_prior_2 = dense2_kernel_prior
            bias_prior_2 = dense2_bias_prior
            kenel_posterior_2 = dense2_kernel_posterior
            bias_posterior_2 = dense2_bias_posterior
        elif params["prior"] == "isotropic":
            conv_kernel_prior_1 = isotropic_gaussian_prior
            conv_bias_prior_1 = isotropic_gaussian_prior
            conv_kernel_posterior_1 = isotropic_posterior_fn(scale=1e-2)
            conv_bias_posterior_1 = isotropic_posterior_fn(scale=1e-2)
            kernel_prior_1 = isotropic_gaussian_prior
            bias_prior_1 = isotropic_gaussian_prior
            kernel_posterior_1 = isotropic_posterior_fn(scale=1e-2)
            bias_posterior_1 = isotropic_posterior_fn(scale=1e-2)
            kernel_prior_2 = isotropic_gaussian_prior
            bias_prior_2 = isotropic_gaussian_prior
            kenel_posterior_2 = isotropic_posterior_fn(scale=1e-2)
            bias_posterior_2 = isotropic_posterior_fn(scale=1e-2)
        elif params["prior"] == "laplace":
            conv_kernel_prior_1 = laplace_prior
            conv_bias_prior_1 = laplace_prior
            conv_kernel_posterior_1 = laplace_posterior
            conv_bias_posterior_1 = laplace_posterior
            kernel_prior_1 = laplace_prior
            bias_prior_1 = laplace_prior
            kernel_posterior_1 = laplace_posterior
            bias_posterior_1 = laplace_posterior
            kernel_prior_2 = laplace_prior
            bias_prior_2 = laplace_prior
            kenel_posterior_2 = laplace_posterior
            bias_posterior_2 = laplace_posterior


        self.conv1d = tf.keras.layers.Conv1D(
            input_shape=self.input_shp,
            filters=params["filter_1D"],
            kernel_size=params["Kernel_size_1D"],
            activation=params["activation"]
        )

        # self.conv1d = tfpl.Convolution1DReparameterization(
        #         input_shape=self.input_shp, filters=params["filter_1D"],
        #         kernel_size=params["Kernel_size_1D"], activation=params["activation"],
        #         kernel_prior_fn=conv_kernel_prior_1,
        #         kernel_posterior_fn=conv_kernel_posterior_1,
        #         kernel_divergence_fn=kl_divergence_fn,
        #         bias_prior_fn=conv_bias_prior_1,
        #         bias_posterior_fn=conv_bias_posterior_1,
        #         bias_divergence_fn=kl_divergence_fn,
        #     )
        self.global_avg = GlobalAveragePooling1D()
        self.flatten = Flatten()
        self.dense1 = tfpl.DenseReparameterization(
            units=params["FC_layer1"],  # Outputting mean and variance
            activation=params["activation"],
            kernel_prior_fn=kernel_prior_1,
            kernel_posterior_fn=kernel_posterior_1,
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=bias_prior_1,
            bias_posterior_fn=bias_posterior_1,
            bias_divergence_fn=kl_divergence_fn,
        )

        self.dense2 = tfpl.DenseReparameterization(
            units=2,  # Outputting mean and variance
            activation=None,
            kernel_prior_fn=kernel_prior_2,
            kernel_posterior_fn=kenel_posterior_2,
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=bias_prior_2,
            bias_posterior_fn=bias_posterior_2,
            bias_divergence_fn=kl_divergence_fn,
        )

        self.distribution_lambda = tfpl.DistributionLambda(lambda t: tfd.Normal(
            loc=t[..., :1],
            scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])
        ))

        negloglik = lambda y, rv_y: -rv_y.log_prob(y)
        self.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.params["learning_rate"]), loss=negloglik)

        # optimizer = tf.keras.optimizers.Adam(learning_rate=self.params["learning_rate"])
        # optimizer = tf.keras.optimizers.SGD(learning_rate=self.params["learning_rate"], momentum=0.9)
        # optimizer = tf.keras.optimizers.RMSprop(learning_rate=self.params["learning_rate"],rho=0.9,momentum=0.0,epsilon=1e-07)
        # optimizer = tf.keras.optimizers.Adagrad(learning_rate=self.params["learning_rate"],initial_accumulator_value=0.1,epsilon=1e-07)

    def call(self, inputs, training=None, mask=None):
        x = self.conv1d(inputs)
        x = self.global_avg(x)
        x = self.flatten(x)
        x = self.dense1(x)
        x = self.dense2(x)
        return self.distribution_lambda(x)

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None):
        del x
        # Base ELBO (NLL + KL)
        elbo = self.compiled_loss(
            y, y_pred, sample_weight, regularization_losses=self.losses
        )
        return elbo

    def get_weights_biases(self):
        return [layer.get_weights() for layer in self.layers if
                isinstance(layer, (
                    tfpl.Convolution1DReparameterization, tfpl.Convolution1DFlipout, tfpl.DenseFlipout, tf.keras.layers.Conv1D, tfpl.DenseReparameterization))]

    def set_weights_biases(self, weights_biases):
        flipout_layers = [layer for layer in self.layers if isinstance(layer, (tfpl.Convolution1DFlipout, tfpl.DenseFlipout))]
        for layer, wb in zip(flipout_layers, weights_biases):
            layer.set_weights(wb)

    def prior_predictive_check(self, x_test, y_test, num_samples=100):
        prior_predictive_samples = []
        for _ in range(num_samples):
            y_pred = self(x_test)
            prior_predictive_samples.append(y_pred.mean().numpy())

        prior_predictive_samples = np.array(prior_predictive_samples)

        # Reshape to (1, num_samples, length of x_test)
        prior_predictive_samples = prior_predictive_samples.reshape(1, num_samples, -1)

        prior_trace = az.from_dict(
            observed_data={"observations": y_test},
            prior_predictive={"observations": prior_predictive_samples},
            coords={"observation": np.arange(len(y_test))},
            dims={"observations": ["observation"]}
        )

        az.plot_ppc(prior_trace, group="prior", observed=True, num_pp_samples=20)
        plt.title("Prior Predictive Check")
        plt.savefig(f"./results/final/experiment/img/Prior_predictive_check.png")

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
            patience=15,
            min_delta=1e-9,
            verbose=1,
            mode='min')

        early_stopping_callback = tf.keras.callbacks.EarlyStopping(
            monitor='loss',
            patience=200,  # Number of epochs with no improvement after which training will be stopped
            verbose=1,
            mode='min',
            min_delta=1e-9,  # Minimum change to qualify as an improvement
            restore_best_weights=True)

        callbacks = [reduce_lr_on_plateau, model_checkpoint_callback, early_stopping_callback]
        # self.summary()

        print('')
        print('** Fiting models for {} epochs **'.format(self.params["epochs"]))
        self.history = self.fit(
            X_train,
            Y_train,
            batch_size=self.params["batch_size"],
            epochs=self.params["epochs"],
            callbacks=callbacks,
            validation_split=0.2,
            verbose=True)

        print('** Final loss models: {} **'.format(np.min(self.history.history['loss'])))
        self.load_weights(check_path)
        # print('Model Weights:', self.model.get_weights())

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
