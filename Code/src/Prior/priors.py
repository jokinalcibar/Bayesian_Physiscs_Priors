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


# %% Priors for DenseFlipout (Has to be Independent and Normal)
def create_custom_prior_flipout(weights, scales):
    def get_weight_prior(dtype, shape, name, trainable, add_variable_fn):
        weights_tensor = tf.convert_to_tensor(weights, dtype=dtype)

        softplus_bijector = tfb.Softplus()
        # weights_tensor = softplus_bijector.forward(tf.convert_to_tensor(weights, dtype=dtype))
        scales_tensor = softplus_bijector.forward(tf.convert_to_tensor(scales, dtype=dtype))
        # scales_tensor += 1e-5

        if weights_tensor.shape != shape or scales_tensor.shape != shape:
            raise ValueError(f"Weight/scale shape {weights_tensor.shape}/{scales_tensor.shape} does not match required shape {shape}")

        prior = tfd.Independent(
            tfd.Normal(loc=weights_tensor, scale=scales_tensor),
            reinterpreted_batch_ndims=len(shape)
        )
        return prior

    return get_weight_prior


def isotropic_normal_prior(dtype, shape, name, trainable, add_variable_fn):
    """
    Create an isotropic normal prior distribution.
    """
    distribution = tfd.Normal(loc=tf.zeros(shape, dtype),
                              scale=tf.ones(shape, dtype))
    batch_ndims = tf.size(distribution.batch_shape_tensor())
    return tfd.Independent(distribution,
                           reinterpreted_batch_ndims=batch_ndims)



# %% Priors for DenseReparameterization


def laplace_prior(dtype, shape, name, trainable, add_variable_fn):
    distribution = tfd.Laplace(loc=tf.zeros(shape, dtype),
                               scale=tf.ones(shape, dtype))
    batch_ndims = tf.size(distribution.batch_shape_tensor())
    return tfd.Independent(distribution,
                           reinterpreted_batch_ndims=batch_ndims)


def laplace_posterior(dtype, shape, name, trainable, add_variable_fn):
    n = tf.reduce_prod(shape)

    loc = add_variable_fn(
        name=f'{name}_loc',
        shape=(n,),
        initializer=tf.initializers.zeros(),
        dtype=dtype,
        trainable=trainable
    )

    untransformed_scale = add_variable_fn(
        name=f'{name}_untransformed_scale',
        shape=(n,),
        initializer=tf.initializers.ones(),
        dtype=dtype,
        trainable=trainable
    )

    scale = tf.nn.softplus(untransformed_scale)

    distribution = tfd.Laplace(loc=tf.reshape(loc, shape),
                               scale=tf.reshape(scale, shape))

    batch_ndims = tf.size(distribution.batch_shape_tensor())
    return tfd.Independent(distribution,
                           reinterpreted_batch_ndims=batch_ndims)


def maxent_prior(dtype, shape, name, trainable, add_variable_fn):
    num_elements = tf.reduce_prod(shape)
    prob = 1.0 / tf.cast(num_elements, dtype)


    return tfd.Independent(
        tfd.Uniform(
            low=tf.zeros(shape, dtype),
            high=tf.ones(shape, dtype) / prob
        ),
        reinterpreted_batch_ndims=tf.size(shape)
    )


def maxent_posterior(dtype, shape, name, trainable, add_variable_fn):
    num_elements = tf.reduce_prod(shape)

    low = add_variable_fn(
        name=name + '_low',
        shape=shape,
        dtype=dtype,
        initializer=tf.zeros_initializer(),
        trainable=trainable
    )

    high = add_variable_fn(
        name=name + '_high',
        shape=shape,
        dtype=dtype,
        initializer=lambda shape, dtype: tf.ones(shape, dtype) / tf.cast(num_elements, dtype),
        trainable=trainable
    )

    return tfd.Independent(
        tfd.Uniform(low=low, high=high),
        reinterpreted_batch_ndims=tf.size(shape)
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
