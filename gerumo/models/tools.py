"""
Tools
======

Fix, debug or modify models
"""


__all__ = [
    'split_model'
]

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input
import numpy as np
import tensorflow as tf

def split_model(model, split_layer_name=None, split_layer_index=None, mc_dropout_layer_prefix="bayesian_"):
    """
    Split a trained model for predictions.

    If `split_layer_name` and `split_layer_index` are both provided, `split_layer_index` will take precedence.
    Indices are based on order of horizontal graph traversal (bottom-up).

    Parameters
    ----------
    model : `tensorflow.keras.Model`
        Source trained model.
    split_layer_name : `str` or `None`
        Name of layer to split model. 
    split_layer_index : `int` or `None`
        Telescope type.
    Returns
    =======
        `tuple` of `tensorflow.keras.Model`
        Encoder and Regressor models with source model's weigths.
    """
    # First model
    split_layer_index = split_layer_index or model.layers.index(model.get_layer(split_layer_name))

    encoder = Model(
        model.input,
        model.get_layer(index=split_layer_index).output
    )
    latent_variables_shape = encoder.output.shape[1:]
    # Seconad model
    x = regressor_input = Input(shape=latent_variables_shape)
    for layer in model.layers[split_layer_index + 1:]:
        if mc_dropout_layer_prefix is not None and\
            mc_dropout_layer_prefix in layer.name:
            x = layer(x, training=True)
        else:
            x = layer(x)
    regressor = Model(regressor_input, x)
    ## copy weights
    for layer in regressor.layers[1:]:
        layer.set_weights(
            model.get_layer(name=layer.name).get_weights()
        )
    return encoder, regressor

def decode_covariance(chol_params, n, eps=1e-6):
    """NumPy version: (batch, n(n+1)/2) Cholesky parameters -> covariance matrices (batch, n, n)."""
    p = np.array(chol_params, dtype=float)
    p = p + _diag_eps(n, eps).astype(float)
    L = np.einsum("bk,kij->bij", p, _placement(n).astype(float))
    return L @ np.swapaxes(L, -1, -2)

#--------------------------support functions for heteroscedastic network loss and training------------
def n_targets_from_width(width):
    """Number of targets n from the model output width n(n+3)/2."""
    if width is None:
        raise ValueError("The model output width must be static")
    n = int(round((-3 + tf.math.sqrt(9 + 8 * width)) / 2))
    if n < 1 or n * (n + 3) // 2 != width:
        raise ValueError(f"Output width {width} is not n(n+3)/2 for any integer n")
    return n

def n_cholesky_params(n):
    return n + n * (n - 1) // 2
 
 
def _placement(n):
    """Constant tensor (n_params, n, n) that places the Cholesky parameters in a lower triangular matrix."""
    P = np.zeros((n_cholesky_params(n), n, n), dtype=np.float32)
    for i in range(n):
        P[i, i, i] = 1.0                      # diagonal
    k = n
    for i in range(1, n):
        for j in range(i):
            P[k, i, j] = 1.0                  # off-diagonal, row-major
            k += 1
    return P
 
 
def _diag_eps(n, eps):
    return np.array([eps] * n + [0.0] * (n * (n - 1) // 2), dtype=np.float32)

def cholesky_factor(chol_params, n, eps=1e-6):
    """(batch, n(n+1)/2) -> L (batch, n, n), lower triangular, diagonal >= eps."""
    P = tf.constant(_placement(n), dtype=chol_params.dtype)
    shift = tf.constant(_diag_eps(n, eps), dtype=chol_params.dtype)
    return tf.einsum("bk,kij->bij", chol_params + shift, P)

def _gaussian_nll(y, mu, L):
    """Per-sample NLL of N(y; mu, L L^T). y, mu: (batch, n); L: (batch, n, n)."""
    n = L.shape[-1]
    r = (y - mu)[..., tf.newaxis]                                   # (batch, n, 1)
    z = tf.linalg.triangular_solve(L, r, lower=True)                # L^{-1} r
    maha = tf.reduce_sum(tf.square(z), axis=[-2, -1])               # r^T Sigma^{-1} r
    log_det = 2.0 * tf.reduce_sum(tf.math.log(tf.linalg.diag_part(L)), axis=-1)
    return 0.5 * (n * tf.math.log(2.0 * np.pi) + log_det + maha)
