import jax
import jax.numpy as jnp
import jax.random as jr
from functools import partial
import tensorflow_probability.substrates.jax.distributions as tfd

from jax_moseq.utils import convert_data_precision, nan_check, wrap_angle
from jax_moseq.utils.transitions import resample_hdp_transitions
from jax_moseq.models.keypoint_slds import angle_to_rotation_matrix
from jax_moseq.utils.distributions import sample_inv_gamma, sample_hmm_stateseq
from jax_moseq.utils.autoregression import split_frames

na = jnp.newaxis


def compute_delta_heading_centroid(h, v):
    """
    Compute change in heading and centroid for each time step,
    where centroid change is in egocentric coordinates.

    Parameters
    ----------
    h : jax array of shape (N, T)
        Heading angles.
    v : jax array of shape (N, T, 2)
        Centroid positions.

    Returns
    -------
    dh : jax array of shape (N, T)
        Change in heading.
    dv : jax array of shape (N, T, 2)
        Change in centroid.
    """
    R = angle_to_rotation_matrix(-h[..., :-1], 2)
    dv = jnp.einsum("...j,...ij->...i", jnp.diff(v, axis=-2), R)
    dh = wrap_angle(jnp.diff(h, axis=-1))
    return dh, dv


def sample_normal_inverse_gamma(seed, mu, lam, alpha, beta, shape=()):
    """
    Draw a mean and a variance from a normal-inverse-gamma distribution.

    The variance is drawn from InvGamma(alpha, beta) and, given it, each
    entry of the mean independently from N(mu, variance / lam). The two
    draws use separate keys split from ``seed``.

    Parameters
    ----------
    seed : jr.PRNGKey
        JAX random seed.
    mu : float or jax array of shape ``shape``
        Mean of the mean.
    lam : float
        Number of pseudo-observations behind ``mu``: the mean's variance
        is the drawn variance divided by ``lam``.
    alpha, beta : floats
        Shape and scale of the inverse-gamma distribution of the variance.
    shape : tuple, default=()
        Shape of the mean.

    Returns
    -------
    mean : jax array of shape ``shape``
    variance : jax array of shape ()
    """
    seed_variance, seed_mean = jr.split(seed)
    variance = sample_inv_gamma(seed_variance, alpha, beta)
    mean = jr.normal(seed_mean, shape) * jnp.sqrt(variance / lam) + mu
    return mean, variance


def sample_heading_dynamics(seed, n, dh_mean, ssq, alpha0_h, beta0_h, lambda0_h):
    """
    Draw one state's heading dynamics parameters from their
    normal-inverse-gamma posterior (prior mean 0), given the state's
    sufficient statistics.

    Parameters
    ----------
    seed : jr.PRNGKey
        JAX random seed.
    n : float
        Number of heading changes the state labels.
    dh_mean : float
        Their regularized mean, ``(sum + 1e-6) / (n + 1e-6)``.
    ssq : float
        Their summed squared deviation from ``dh_mean``.
    alpha0_h, beta0_h, lambda0_h : floats
        Normal-inverse-gamma hyperparameters.

    Returns
    -------
    delta_h : float
        Mean change in heading.
    sigmasq_h : float
        Variance of change in heading.
    """
    mu_post = (n * dh_mean) / (lambda0_h + n)
    lambda_post = lambda0_h + n

    alpha_post = alpha0_h + n / 2
    beta_post = (
        beta0_h + 0.5 * ssq + n * lambda0_h * dh_mean**2 / (2 * (lambda0_h + n))
    )

    return sample_normal_inverse_gamma(seed, mu_post, lambda_post, alpha_post, beta_post)


def sample_centroid_dynamics(seed, n, dv_mean, ssq, alpha0_v, beta0_v, lambda0_v):
    """
    Draw one state's centroid dynamics parameters from their
    normal-inverse-gamma posterior (prior mean 0), given the state's
    sufficient statistics. Both coordinates of a step share the variance.

    Parameters
    ----------
    seed : jr.PRNGKey
        JAX random seed.
    n : float
        Number of centroid steps the state labels.
    dv_mean : jax array of shape (2,)
        Their regularized mean, ``(sum + 1e-6) / (n + 1e-6)``.
    ssq : float
        Their summed squared deviation from ``dv_mean``, over both
        coordinates.
    alpha0_v, beta0_v, lambda0_v : floats
        Normal-inverse-gamma hyperparameters.

    Returns
    -------
    delta_v : jax array of shape (2,)
        Mean change in centroid.
    sigmasq_v : float
        Variance of change in centroid.
    """
    mu_post = (n * dv_mean) / (lambda0_v + n)
    lambda_post = lambda0_v + n

    alpha_post = alpha0_v + n
    beta_post = (
        beta0_v
        + 0.5 * ssq
        + n * lambda0_v * (dv_mean**2).sum() / (2 * (lambda0_v + n))
    )

    return sample_normal_inverse_gamma(
        seed, mu_post, lambda_post, alpha_post, beta_post, shape=(2,)
    )


def resample_heading_dynamics(seed, mask, dh, alpha0_h, beta0_h, lambda0_h):
    """
    Resample heading dynamics parameters for one state.

    The mean and variance of the state's heading change are drawn from
    their normal-inverse-gamma posterior given the changes ``mask``
    selects, with prior mean 0 (:py:func:`sample_heading_dynamics`).
    """
    n = mask.sum()
    dh_mean = ((dh * mask).sum() + 1e-6) / (n + 1e-6)
    ssq = jnp.sum(mask * (dh - dh_mean) ** 2)
    return sample_heading_dynamics(seed, n, dh_mean, ssq, alpha0_h, beta0_h, lambda0_h)


def resample_centroid_dynamics(seed, mask, dv, alpha0_v, beta0_v, lambda0_v):
    """
    Resample centroid dynamics parameters for one state.

    The mean (2D) and variance (shared by both coordinates) of the state's
    centroid step are drawn from their normal-inverse-gamma posterior given
    the steps ``mask`` selects, with prior mean 0
    (:py:func:`sample_centroid_dynamics`).
    """
    n = mask.sum()
    dv_mean = ((dv * mask[..., na]).sum(0) + 1e-6) / (n + 1e-6)
    ssq = jnp.sum(mask[..., na] * (dv - dv_mean) ** 2)
    return sample_centroid_dynamics(seed, n, dv_mean, ssq, alpha0_v, beta0_v, lambda0_v)


def _per_state_sums(num_states, columns, z, *segments):
    """
    Sum per-frame columns over the frames of each state.

    A segment at a time, ``columns`` computes the segment's columns from its
    slices of ``segments``, and within the segment ``FRAMES_PER_CHUNK``
    frames at a time, each chunk's columns are added into their states by
    one matrix product with the chunk's one-hot labels, as the AR-parameter
    step forms its sufficient statistics
    (:py:func:`jax_moseq.models.arhmm.resample_ar_params`). So no
    (num_states, frames) array and nothing for every frame of every segment
    is formed, and the sums don't depend on the order of a GPU's atomic
    additions, as a scatter-add's do.

    Parameters
    ----------
    num_states : int
        Number of discrete states.
    columns : callable
        Maps one segment's slices of ``segments`` to an array of shape
        (T', c), the columns to sum, already weighted by the mask.
    z : jax array of shape (N, T')
        Discrete states.
    *segments : jax arrays with leading dimension N
        Per-segment inputs of ``columns``.

    Returns
    -------
    sums : jax array of shape (num_states, c)
    """
    shape = jax.eval_shape(columns, *(x[0] for x in segments))

    def add_chunk(sums, args):
        z, values = args
        one_hot = jax.nn.one_hot(z, num_states, dtype=values.dtype)
        return sums + jnp.matmul(one_hot.T, values, precision=jax.lax.Precision.HIGHEST), None

    def add_segment(sums, args):
        z, *segment = args
        chunks, _ = split_frames([z, columns(*segment)])
        return jax.lax.scan(add_chunk, sums, chunks)[0], None

    sums = jnp.zeros((num_states, shape.shape[-1]), shape.dtype)
    return jax.lax.scan(add_segment, sums, (z, *segments))[0]


@partial(jax.jit, static_argnames="num_states")
def allocentric_dynamics_stats(mask, v, h, z, num_states):
    """
    Sufficient statistics of each state's heading changes and centroid steps.

    The sums run over the frames of each state with
    :py:func:`_per_state_sums`, in two passes: the first sums each state's
    frames, heading changes and centroid steps, from which come the means;
    the second sums the squared deviations of each frame from its state's
    means. Memory beyond the inputs does not grow with the number of
    segments.

    Parameters
    ----------
    mask : jax array of shape (N, T)
        Mask of valid observations.
    v : jax array of shape (N, T, 2)
        Centroid positions.
    h : jax array of shape (N, T)
        Heading angles.
    z : jax array of shape (N, T - 1)
        Discrete states.
    num_states : int
        Number of discrete states.

    Returns
    -------
    n : jax array of shape (num_states,)
        Number of valid steps each state labels.
    dh_mean : jax array of shape (num_states,)
        Regularized mean heading change, ``(sum + 1e-6) / (n + 1e-6)``.
    dv_mean : jax array of shape (num_states, 2)
        Regularized mean centroid step, in the animal's frame.
    ssq_h : jax array of shape (num_states,)
        Summed squared deviation of the heading changes from ``dh_mean``.
    ssq_v : jax array of shape (num_states,)
        Summed squared deviation of the centroid steps from ``dv_mean``,
        over both coordinates.
    """
    num_frames = mask.shape[-1]
    mask = mask.reshape(-1, num_frames)
    h = h.reshape(-1, num_frames)
    v = v[..., :2].reshape(-1, num_frames, 2)
    z = z.reshape(-1, num_frames - 1)

    def steps(h, v, mask):
        dh, dv = compute_delta_heading_centroid(h, v)
        return dh, dv, mask[1:].astype(dh.dtype)

    def first_pass(h, v, mask):
        dh, dv, w = steps(h, v, mask)
        return jnp.concatenate([w[:, na], (dh * w)[:, na], dv * w[:, na]], axis=-1)

    sums = _per_state_sums(num_states, first_pass, z, h, v, mask)
    n = sums[:, 0]
    dh_mean = (sums[:, 1] + 1e-6) / (n + 1e-6)
    dv_mean = (sums[:, 2:] + 1e-6) / (n[:, na] + 1e-6)

    def second_pass(z, h, v, mask):
        dh, dv, w = steps(h, v, mask)
        return jnp.stack(
            [
                w * (dh - dh_mean[z]) ** 2,
                (w[:, na] * (dv - dv_mean[z]) ** 2).sum(-1),
            ],
            axis=-1,
        )

    ssq = _per_state_sums(num_states, second_pass, z, z, h, v, mask)
    return n, dh_mean, dv_mean, ssq[:, 0], ssq[:, 1]


@partial(jax.jit, static_argnames="num_states")
def resample_allocentric_dynamics_params(
    seed,
    *,
    mask,
    v,
    h,
    z,
    alpha0_h,
    beta0_h,
    lambda0_h,
    alpha0_v,
    beta0_v,
    lambda0_v,
    num_states,
    **kwargs
):
    """
    Resample the parameters of the allocentric dynamics model.

    Each state's mean and variance of the heading change and of the
    centroid step are drawn from their normal-inverse-gamma posterior
    (:py:func:`sample_heading_dynamics`,
    :py:func:`sample_centroid_dynamics`), given the sufficient statistics
    of the frames it labels (:py:func:`allocentric_dynamics_stats`). The
    statistics are summed a chunk of frames at a time, so the step's memory
    does not grow with the number of states times the number of frames.

    Parameters
    ----------
    seed : jr.PRNGKey
        JAX random seed.
    mask : jax array of shape (N, T)
        Mask of valid observations.
    v : jax array of shape (N, T, 2)
        Centroid positions.
    h : jax array of shape (N, T)
        Heading angles.
    z : jax array of shape (N, T - 1)
        Discrete states.
    lambda_h, alpha_h, beta_h : floats
        Normal-inverse-gamma hyperparameters for heading dynamics.
    lambda_v, alpha_v, beta_v : floats
        Normal-inverse-gamma hyperparameters for centroid dynamics.
    num_states : int
        Number of discrete states.

    Returns
    -------
    delta_h: jax array of shape (num_states,)
        Mean change in heading for each discrete state.
    sigmasq_h: jax array of shape (num_states,)
        Variance of change in heading for each discrete state.
    delta_v: jax array of shape (num_states, 2)
        Mean change in centroid for each discrete state.
    sigmasq_v: jax array of shape (num_states,)
        Variance of change in centroid for each discrete state.
    """
    n, dh_mean, dv_mean, ssq_h, ssq_v = allocentric_dynamics_stats(
        mask, v, h, z, num_states
    )
    seeds_h = jr.split(jr.split(seed)[0], num_states)
    seeds_v = jr.split(jr.split(seed)[1], num_states)

    delta_h, sigmasq_h = jax.vmap(
        sample_heading_dynamics, in_axes=(0, 0, 0, 0, None, None, None)
    )(seeds_h, n, dh_mean, ssq_h, alpha0_h, beta0_h, lambda0_h)

    delta_v, sigmasq_v = jax.vmap(
        sample_centroid_dynamics, in_axes=(0, 0, 0, 0, None, None, None)
    )(seeds_v, n, dv_mean, ssq_v, alpha0_v, beta0_v, lambda0_v)

    return delta_h, sigmasq_h, delta_v, sigmasq_v


@jax.jit
def allo_log_likelihood(h, v, delta_h, sigmasq_h, delta_v, sigmasq_v):
    dh, dv = compute_delta_heading_centroid(h, v)
    ll = tfd.Normal(delta_h, jnp.sqrt(sigmasq_h)).log_prob(dh)
    sigmasq_v = jnp.broadcast_to(sigmasq_v[..., na], delta_v.shape)
    ll += tfd.MultivariateNormalDiag(delta_v, jnp.sqrt(sigmasq_v)).log_prob(dv)
    return ll


def resample_discrete_stateseqs(
    seed, h, v, mask, delta_h, sigmasq_h, delta_v, sigmasq_v, pi, **kwargs
):
    """
    Resamples the discrete state sequence ``z``.

    Parameters
    ----------
    seed : jr.PRNGKey
        JAX random seed.
    h : jax array of shape (N, T)
        Heading angles.
    v : jax array of shape (N, T, d)
        Centroid positions.
    mask : jax array of shape (N, T)
        Binary indicator for valid frames.
    delta_h: jax array of shape (num_states,)
        Mean change in heading for each discrete state.
    sigmasq_h: jax array of shape (num_states,)
        Variance of change in heading for each discrete state.
    delta_v: jax array of shape (num_states, 2)
        Mean change in centroid for each discrete state.
    sigmasq_v: jax array of shape (num_states, 2)
        Variance of change in centroid for each discrete state.
    pi : jax_array of shape (num_states, num_states)
        Transition probabilities.
    **kwargs : dict
        Overflow, for convenience.

    Returns
    ------
    z : jax_array of shape (N, T - n_lags)
        Discrete state sequences.
    """
    log_likelihoods = jax.vmap(allo_log_likelihood, in_axes=(None, None, 0, 0, 0, 0))(
        h, v, delta_h, sigmasq_h, delta_v, sigmasq_v
    )

    _, z = jax.vmap(sample_hmm_stateseq, in_axes=(0, na, 0, 0))(
        jr.split(seed, mask.shape[0]),
        pi,
        jnp.moveaxis(log_likelihoods, 0, -1),
        mask.astype(float)[..., 1:],
    )
    return convert_data_precision(z)


def resample_model(
    data, seed, states, params, hypparams, states_only=False, verbose=False, **kwargs
):
    """
    Resamples the allocentric dynamics model.

    Parameters
    ----------
    data : dict
        Data dictionary containing the observations and mask.
    seed : jr.PRNGKey
        JAX random seed.
    states : dict
        State values for each latent variable.
    params : dict
        Values for each model parameter.
    hypparams : dict
        Values for each group of hyperparameters.
    states_only : bool, default=False
        Whether to restrict sampling to states.
    verbose : bool, default=False
        Whether to print progress info during resampling.

    Returns
    ------
    model : dict
        Dictionary containing the hyperparameters and
        updated seed, states, and parameters of the model.
    """
    seed = jr.split(seed)[1]
    params = params.copy()
    states = states.copy()

    if not states_only:
        if verbose:
            print("Resampling pi (transition matrix)")
        params["betas"], params["pi"] = resample_hdp_transitions(
            seed, **data, **states, **params, **hypparams["trans_hypparams"]
        )

        if verbose:
            print("Resampling allocentric dynamics")
        (
            params["delta_h"],
            params["sigmasq_h"],
            params["delta_v"],
            params["sigmasq_v"],
        ) = resample_allocentric_dynamics_params(
            seed, **data, **states, **hypparams["allo_hypparams"]
        )

    if verbose:
        print("Resampling z (discrete latent states)")
    states["z"] = resample_discrete_stateseqs(seed, **data, **states, **params)

    return {"seed": seed, "states": states, "params": params, "hypparams": hypparams}
