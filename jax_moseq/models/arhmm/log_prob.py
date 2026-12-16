import jax
import jax.numpy as jnp
import numpy as np
from jax_moseq.utils import mixed_map, mixed_map_jit
from jax_moseq.utils.autoregression import (
    get_nlags,
    ar_log_likelihood,
    ar_log_likelihoods,
)
from jax_moseq.utils.precision import full_float32_matmuls
from jax_moseq.utils.distributions import hmm_marginal_log_likelihood
from functools import partial
from typing import Callable

na = jnp.newaxis


def map_segment_log_likelihoods(
    segment_log_likelihoods: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    mask: jax.Array,
    nlags: int,
    transform: Callable = lambda lls: lls,
) -> jax.Array:
    """Masked log likelihoods of a chunk of segments, one segment at a time.

    Meant for the chunk function of a ``batched``
    :py:func:`jax_moseq.utils.mixed_map` over segments. A segment's
    (T - nlags, num_states) log likelihoods, from
    ``segment_log_likelihoods(x[i])``, are masked and passed through
    ``transform`` before the next segment's are computed, so only one
    segment's temporaries, and whatever ``transform`` returns, are held for
    the whole chunk.
    """

    def per_segment(args):
        x, mask = args
        return transform(segment_log_likelihoods(x) * mask[nlags:, na])

    return jax.lax.map(per_segment, (x, mask))


def map_log_likelihoods(x, mask, Ab, Q, transform=lambda lls: lls):
    """AR log likelihoods of a chunk of segments
    (:py:func:`map_segment_log_likelihoods`)."""
    return map_segment_log_likelihoods(
        lambda x: ar_log_likelihoods(x, Ab, Q), x, mask, get_nlags(Ab), transform
    )


def discrete_stateseq_log_prob(z, pi, **kwargs):
    """
    Calculate the log probability of a discrete state sequence
    at each timestep given a matrix of transition probabilities.

    Parameters
    ----------
    z : jax_array of shape (..., T - n_lags)
        Discrete state sequences.
    pi : jax_array of shape (num_states, num_states)
        Transition probabilities.
    **kwargs : dict
        Overflow, for convenience.

    Returns
    -------
    log_pz : jax array of shape (..., T - 1)
        Log probability of ``z``.
    """
    return jnp.log(pi[z[..., :-1], z[..., 1:]])


def continuous_stateseq_log_prob(x, z, Ab, Q, **kwargs):
    """
    Calculate the log probability of the trajectory ``x`` at each time
    step, given switching autoregressive (AR) parameters

    Parameters
    ----------
    x : jax array of shape (..., T, latent_dim)
        Latent trajectories.
    z : jax_array of shape (..., T - n_lags)
        Discrete state sequences.
    Ab : jax array of shape (num_states, latent_dim, ar_dim)
        Autoregressive transforms.
    Q : jax array of shape (num_states, latent_dim, latent_dim)
        Autoregressive noise covariances.
    **kwargs : dict
        Overflow, for convenience.

    Returns
    -------
    log_px : jax array of shape (..., T - n_lags)
        Log probability of ``x``.
    """
    return ar_log_likelihood(x, (Ab[z], Q[z]))


@jax.jit
@full_float32_matmuls
def log_joint_likelihood(x, mask, z, pi, Ab, Q, **kwargs):
    """
    Calculate the total log probability for each latent state

    Parameters
    ----------
    x : jax array of shape (..., T, latent_dim)
        Latent trajectories.
    mask : jax array
        Binary indicator for which data points are valid.
    z : jax_array of shape (..., T - n_lags)
        Discrete state sequences.
    pi : jax_array of shape (num_states, num_states)
        Transition probabilities.
    Ab : jax array of shape (num_states, latent_dim, ar_dim)
        Autoregressive transforms.
    Q : jax array of shape (num_states, latent_dim, latent_dim)
        Autoregressive noise covariances.
    **kwargs : dict
        Overflow, for convenience.

    Returns
    -------
    ll : dict
        Dictionary mapping state variable name to its
        total log probability.
    """
    ll = {}

    log_pz = discrete_stateseq_log_prob(z, pi)
    log_px = continuous_stateseq_log_prob(x, z, Ab, Q)

    nlags = get_nlags(Ab)
    ll["z"] = (log_pz * mask[..., nlags + 1 :]).sum()
    ll["x"] = (log_px * mask[..., nlags:]).sum()
    return ll


@full_float32_matmuls
def model_likelihood(data, states, params, hypparams=None, **kwargs):
    """
    Convenience function that invokes :py:func:`jax_moseq.models.arhmm.log_prob.log_joint_likelihood`.

    Parameters
    ----------
    data : dict
        Data dictionary containing the observations and mask.
    states : dict
        State values for each latent variable.
    params : dict
        Values for each model parameter.
    hypparams : dict, optional
        Values for each group of hyperparameters.
    **kwargs : dict
        Overflow, for convenience.

    Returns
    ------
    ll : dict
        Dictionary mapping state variable name to its
        total log probability.
    """
    return log_joint_likelihood(**data, **states, **params)


@mixed_map_jit
def _cross_terms(x, z, valid, Ab, Q, *, mixed_map_iters=None, mixed_map_gpus=None):
    """Per-segment sum of the log likelihoods of each state's frames under
    every state, shape (N, num_states, num_states)."""

    def cross_term(x, z, valid):
        lls = jnp.where(valid[:, na], ar_log_likelihoods(x, Ab, Q), 0)
        labels = jax.nn.one_hot(z, Ab.shape[0], dtype=lls.dtype)
        return jnp.matmul(labels.T, lls, precision=jax.lax.Precision.HIGHEST)

    # one segment at a time within a chunk, as for the other log likelihoods
    chunk_terms = lambda *chunk: jax.lax.map(lambda a: cross_term(*a), chunk)
    mixed = mixed_map(chunk_terms, iters=mixed_map_iters, gpus=mixed_map_gpus, batched=True)
    return mixed(x, z, valid)


def state_cross_likelihoods(params, states, mask, **kwargs):
    """
    Calculate log likelihoods of frames assigned to each state,
    given the dynamics of each other state. See page 33 of the
    supplement (Wiltchsko, 2015) for a formal definition.
    """
    x, z, Ab, Q = jax.device_put((states["x"], states["z"], params["Ab"], params["Q"]))
    nlags = get_nlags(Ab)
    valid = np.asarray(mask[:, nlags:] > 0)
    summed = np.asarray(_cross_terms(x, z, valid, Ab, Q)).sum(0)

    z = np.asarray(states["z"])[valid]
    changepoints = np.diff(z).nonzero()[0] + 1
    counts = np.bincount(z[changepoints])

    # row j holds the log likelihoods of state j's frames under every state
    own = np.diag(summed)[:, None]
    return (summed - own) / (counts[:, None] + 1e-6)


@jax.jit
@full_float32_matmuls
def marginal_log_likelihood(mask, x, Ab, Q, pi, **kwargs):
    """Marginal log likelihood of continuous latents given model parameters.

    Parameters
    ----------
    mask : jax array
        Binary indicator for which data points are valid.
    x : jax array of shape (..., T, latent_dim)
        Latent trajectories.
    Ab : jax array of shape (num_states, latent_dim, ar_dim)
        Autoregressive transforms.
    Q : jax array of shape (num_states, latent_dim, latent_dim)
        Autoregressive noise covariances.
    pi : jax_array of shape (num_states, num_states)
        Transition probabilities.

    Returns
    -------
    ml : float
        Marginal log likelihood.
    """
    nlags = get_nlags(Ab)

    # one segment at a time, so only one segment's whitened residuals are
    # held at once
    log_likelihoods = jax.lax.map(lambda x: ar_log_likelihoods(x, Ab, Q), x)
    masked_log_likelihoods = log_likelihoods * mask[:, nlags:, None]

    get_mll = lambda ll: hmm_marginal_log_likelihood(pi, ll)
    # all segments at once: the filter keeps at most one normalizer per
    # frame, so mixed_map's passes would save little memory
    mlls = jax.vmap(get_mll)(masked_log_likelihoods)
    return mlls.sum()
