#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 10/4/24 at 10:43:49

@author: jalcibar
"""
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

tfd = tfp.distributions
tfpl = tfp.layers
tfb = tfp.bijectors


# %% custom initializer
def create_custom_initializer(value):
    def custom_initializer(shape, dtype=None, partition_info=None):
        return tf.convert_to_tensor(value, dtype=dtype)
    return custom_initializer

# %% Priors for DenseFlipout (Has to be Independent and Normal)
def create_custom_prior_flipout(weights, scales):
    def get_weight_prior(dtype, shape, name, trainable, add_variable_fn):
        weights_tensor = tf.convert_to_tensor(weights, dtype=dtype)

        softplus_bijector = tfb.Softplus()
        scales_tensor = softplus_bijector.forward(tf.convert_to_tensor(scales, dtype=dtype))

        if weights_tensor.shape != shape or scales_tensor.shape != shape:
            raise ValueError(f"Weight/scale shape {weights_tensor.shape}/{scales_tensor.shape} does not match required shape {shape}")

        prior = tfd.Independent(
            tfd.Normal(loc=weights_tensor, scale=scales_tensor),
            reinterpreted_batch_ndims=len(shape)
        )
        return prior

    return get_weight_prior

def create_custom_posterior_flipout(weights, scales):
    def get_weight_posterior(dtype, shape, name, trainable, add_variable_fn):
        weights_tensor = tf.convert_to_tensor(weights, dtype=dtype)
        scales_tensor = tf.convert_to_tensor(scales, dtype=dtype)

        if weights_tensor.shape != shape or scales_tensor.shape != shape:
            raise ValueError(f"Weight/scale shape {weights_tensor.shape}/{scales_tensor.shape} does not match required shape {shape}")

        # Initialize loc (mean) parameter
        loc = add_variable_fn(
            name=f"{name}_loc",
            shape=shape,
            # initializer=tf.initializers.constant(weights_tensor), #create_custom_initializer(weights_biases[1][0])
            initializer=create_custom_initializer(weights), #create_custom_initializer(weights_biases[1][0])
            dtype=dtype,
            trainable=trainable
        )

        # Initialize untransformed scale parameter
        untransformed_scale = add_variable_fn(
            name=f"{name}_untransformed_scale",
            shape=shape,
            # initializer=tf.initializers.constant(tfb.Softplus().inverse(scales_tensor)),
            initializer=create_custom_initializer(scales),
            dtype=dtype,
            trainable=trainable
        )

        scale = tfp.util.DeferredTensor(
            untransformed_scale,
            lambda x: (np.finfo(dtype.as_numpy_dtype).eps + tf.nn.softplus(x)))


        # Create the posterior distribution
        posterior = tfd.Independent(
            tfd.Normal(loc=loc, scale=scale),
            reinterpreted_batch_ndims=len(shape)
        )

        return posterior

    return get_weight_posterior

def isotropic_gaussian_prior(dtype, shape, name, trainable, add_variable_fn):
    """
    Create an isotropic normal prior distribution.
    """
    distribution = tfd.Normal(loc=tf.zeros(shape, dtype),
                              scale=tf.ones(shape, dtype))
    batch_ndims = tf.size(distribution.batch_shape_tensor())
    return tfd.Independent(distribution,
                           reinterpreted_batch_ndims=batch_ndims)

def isotropic_posterior_fn(scale=1e-5):
    return tfpl.default_mean_field_normal_fn(
        is_singular=False,
        loc_initializer=tf.initializers.zeros(),
        untransformed_scale_initializer=tf.initializers.constant(np.log(np.expm1(scale)))
    )



# %% Priors for DenseReparameterization

def laplace_prior(dtype, shape, name, trainable, add_variable_fn):
    return tfd.Independent(
        tfd.Laplace(loc=tf.zeros(shape, dtype),
                    scale=tf.ones(shape, dtype)),
        reinterpreted_batch_ndims=len(shape)
    )


def laplace_posterior(dtype, shape, name, trainable, add_variable_fn):

    loc = add_variable_fn(
        name=f'{name}_loc',
        shape=shape,
        # initializer=tf.initializers.zeros(),
        initializer=tf.constant_initializer(0.01),
        dtype=dtype,
        trainable=trainable
    )

    untransformed_scale = add_variable_fn(
        name=f'{name}_untransformed_scale',
        shape=shape,
        # initializer=tf.initializers.ones(),
        initializer=tf.initializers.constant(np.log(np.expm1(1e-3))),
        dtype=dtype,
        trainable=trainable
    )

    scale = tf.nn.softplus(untransformed_scale)

    return tfd.Independent(
        tfd.Laplace(loc=loc, scale=scale),
        reinterpreted_batch_ndims=len(shape)
    )



def student_t_prior(dtype, shape, name, trainable, add_variable_fn):
    distribution = tfd.StudentT(df=3.0,
                                loc=tf.zeros(shape, dtype),
                                scale=tf.ones(shape, dtype))
    batch_ndims = tf.size(distribution.batch_shape_tensor())
    return tfd.Independent(distribution,
                           reinterpreted_batch_ndims=batch_ndims)


def cauchy_prior(dtype, shape, name, trainable, add_variable_fn):
    distribution = tfd.Cauchy(loc=tf.zeros(shape, dtype),
                              scale=tf.ones(shape, dtype))
    batch_ndims = tf.size(distribution.batch_shape_tensor())
    return tfd.Independent(distribution,
                           reinterpreted_batch_ndims=batch_ndims)


def horseshoe_prior(dtype, shape, name, trainable, add_variable_fn):
    half_cauchy = tfd.HalfCauchy(loc=0., scale=1.)
    tau = half_cauchy.sample(shape)
    distribution = tfd.Normal(loc=tf.zeros(shape, dtype),
                              scale=tau)
    batch_ndims = tf.size(distribution.batch_shape_tensor())
    return tfd.Independent(distribution,
                           reinterpreted_batch_ndims=batch_ndims)



# %% Multivariate Low Rank distribution for Benchmarking

def get_distribution(self):
    """Return prior distribution"""
    # For low-rank plus diagonal structure:
    # Σ = VV^T + σ²I where V is the low-rank factor
    return tfd.MultivariateNormalDiagPlusLowRank(
        loc=self.mu,  # mean vector
        scale_diag=tf.fill([self.param_size], self.sigma),  # diagonal part (σ²I)
        scale_perturb_factor=self.V  # low-rank part (V for VV^T)
    )


def low_rank_posterior(dtype, shape, name, trainable, add_variable_fn, rank=10):
    # Calculate total parameters
    param_size = np.prod(shape)

    # Create mean (loc) variable
    loc = add_variable_fn(
        name=f'{name}_loc',
        shape=shape,
        initializer=tf.constant_initializer(0.01),
        dtype=dtype,
        trainable=trainable
    )

    # Create diagonal scale variable
    scale_diag = add_variable_fn(
        name=f'{name}_scale_diag',
        shape=[param_size],
        initializer=tf.initializers.constant(np.log(np.expm1(1e-3))),
        dtype=dtype,
        trainable=trainable
    )

    # Create low-rank factor variable
    scale_perturb_factor = add_variable_fn(
        name=f'{name}_scale_perturb_factor',
        shape=[param_size, rank],
        initializer=tf.initializers.random_normal(stddev=0.01),
        dtype=dtype,
        trainable=trainable
    )

    # Reshape loc to match distribution requirements
    loc_reshape = tf.reshape(loc, [-1])

    return tfd.MultivariateNormalDiagPlusLowRank(
        loc=loc_reshape,
        scale_diag=tf.nn.softplus(scale_diag),
        scale_perturb_factor=scale_perturb_factor
    )


def make_informative_prior_fn(trained_posterior):
    def prior_fn(dtype, shape, name, trainable, add_variable_fn):
        return trained_posterior
    return prior_fn


def make_informative_posterior_fn(trained_posterior):
    def get_weight_posterior(dtype, shape, name, trainable, add_variable_fn):
        # Extract parameters from trained posterior
        weights = trained_posterior.mean().numpy()
        scales = trained_posterior.stddev().numpy()

        # Initialize loc (mean) parameter
        loc = add_variable_fn(
            name=f"{name}_loc",
            shape=shape,
            initializer=tf.initializers.constant(weights),
            dtype=dtype,
            trainable=trainable
        )

        # Initialize untransformed scale parameter
        untransformed_scale = add_variable_fn(
            name=f"{name}_untransformed_scale",
            shape=shape,
            initializer=tf.initializers.constant(tfb.Softplus().inverse(scales)),
            dtype=dtype,
            trainable=trainable
        )

        scale = tfp.util.DeferredTensor(
            untransformed_scale,
            lambda x: (np.finfo(dtype.as_numpy_dtype).eps + tf.nn.softplus(x))
        )

        # Create new learnable posterior distribution
        posterior = tfd.Independent(
            tfd.Normal(loc=loc, scale=scale),
            reinterpreted_batch_ndims=len(shape)
        )

        return posterior

    return get_weight_posterior