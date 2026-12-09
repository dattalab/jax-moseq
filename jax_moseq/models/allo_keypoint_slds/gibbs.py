import jax
import jax.numpy as jnp
import jax.random as jr
from functools import partial

na = jnp.newaxis
import time

from jax_moseq.models import keypoint_slds, arhmm, allo_dynamics
from jax_moseq.utils.precision import full_float32_matmuls
from jax_moseq.utils import convert_data_precision, mixed_map
from jax_moseq.utils.autoregression import (
    get_nlags,
    ar_log_likelihood,
    ar_log_likelihoods,
)
from jax_moseq.models.keypoint_slds import (
    angle_to_rotation_matrix,
    estimate_aligned,
    apply_rotation,
)

from jax_moseq.utils.distributions import (
    hmm_sampler_uses_log_space,
    hmm_smoothed_marginals,
    sample_hmm_stateseq_from_likelihoods,
    sample_hmm_stateseq_from_log_likelihoods,
)
from jax_moseq.utils.kalman import extended_kalman_sample, kalman_sample

from dynamax.nonlinear_gaussian_ssm import ParamsNLGSSM


def _segment_log_likelihoods(
    x, h, v, mask, Ab, Q, delta_h, sigmasq_h, delta_v, sigmasq_v
):
    """
    Masked log likelihood of each discrete state at each time step of one
    segment, from pose, heading and centroid dynamics.

    Parameters
    ----------
    x : jax array of shape (T, latent_dim)
        Latent trajectory.
    h : jax array of shape (T,)
        Heading angles.
    v : jax array of shape (T, d)
        Centroid positions.
    mask : jax array of shape (T - n_lags,)
        Binary indicator for the valid frames that have a discrete state.
    Ab, Q, delta_h, sigmasq_h, delta_v, sigmasq_v : jax arrays
        See :py:func:`resample_discrete_stateseqs`.

    Returns
    ------
    log_likelihoods : jax array of shape (T - n_lags, num_states)
        Zero at masked time steps.
    """
    nlags = get_nlags(Ab)
    ll_fun = jax.vmap(partial(allo_dynamics.allo_log_likelihood, h, v[..., :2]))
    log_likelihoods = ll_fun(delta_h, sigmasq_h, delta_v, sigmasq_v)[..., nlags - 1 :]
    log_likelihoods = log_likelihoods.T + ar_log_likelihoods(x, Ab, Q)
    return log_likelihoods * mask[:, na]


@jax.jit
def resample_discrete_stateseqs(
    seed, x, h, v, mask, Ab, Q, delta_h, sigmasq_h, delta_v, sigmasq_v, pi, **kwargs
):
    """
    Resamples the discrete state sequence ``z``.

    The log likelihood of each state at each time step is the sum of its
    pose (AR), heading and centroid log likelihoods, computed and masked one
    segment at a time (:py:func:`_segment_log_likelihoods`), so that only
    the masked log likelihoods of all segments are held, as in
    :py:func:`jax_moseq.models.arhmm.resample_discrete_stateseqs`, which
    also gives the choice of sampler: in float32 the states are drawn in
    log space, in any other precision from likelihoods scaled by each
    frame's largest.

    Parameters
    ----------
    seed : jr.PRNGKey
        JAX random seed.
    x : jax array of shape (N, T, latent_dim)
        Latent trajectories.
    h : jax array of shape (N, T)
        Heading angles.
    v : jax array of shape (N, T, d)
        Centroid positions.
    mask : jax array of shape (N, T)
        Binary indicator for valid frames.
    Ab : jax array of shape (num_states, latent_dim, ar_dim)
        Autoregressive transforms.
    Q : jax array of shape (num_states, latent_dim, latent_dim)
        Autoregressive noise covariances.
    delta_h: jax array of shape (num_states,)
        Mean change in heading for each discrete state.
    sigmasq_h: jax array of shape (num_states,)
        Variance of change in heading for each discrete state.
    delta_v: jax array of shape (num_states, 2)
        Mean change in centroid for each discrete state.
    sigmasq_v: jax array of shape (num_states,)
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
    nlags = get_nlags(Ab)
    params = (Ab, Q, delta_h, sigmasq_h, delta_v, sigmasq_v)
    segments = (x, h, v, mask.astype(float)[:, nlags:])
    seeds = jr.split(seed, mask.shape[0])

    def log_likelihoods(args):
        return _segment_log_likelihoods(*args, *params)

    ll_dtype = jax.eval_shape(log_likelihoods, tuple(a[0] for a in segments)).dtype
    if hmm_sampler_uses_log_space(ll_dtype):
        lls = jax.lax.map(log_likelihoods, segments)
        _, z = jax.vmap(sample_hmm_stateseq_from_log_likelihoods, in_axes=(0, na, 0))(
            seeds, pi, lls
        )
        return convert_data_precision(z)

    def likelihoods(args):
        log_likelihoods_ = log_likelihoods(args)
        ll_max = log_likelihoods_.max(axis=1)
        return jnp.exp(log_likelihoods_ - ll_max[:, na]), ll_max

    probs, ll_max = jax.lax.map(likelihoods, segments)
    _, z = jax.vmap(sample_hmm_stateseq_from_likelihoods, in_axes=(0, na, 0, 0))(
        seeds, pi, probs, ll_max
    )
    return convert_data_precision(z)


@jax.jit
@full_float32_matmuls
def stateseq_marginals(
    x, h, v, mask, Ab, Q, delta_h, sigmasq_h, delta_v, sigmasq_v, pi, **kwargs
):
    """
    Computes the marginal probability of each discrete state at each time
    step, using pose, heading and centroid dynamics. These are the marginals
    of the distribution that :py:func:`resample_discrete_stateseqs` samples
    from, and their log likelihoods are computed and masked one segment at a
    time in the same way.

    Parameters
    ----------
    x : jax array of shape (N, T, latent_dim)
        Latent trajectories.
    h : jax array of shape (N, T)
        Heading angles.
    v : jax array of shape (N, T, d)
        Centroid positions.
    mask : jax array of shape (N, T)
        Binary indicator for valid frames.
    Ab : jax array of shape (num_states, latent_dim, ar_dim)
        Autoregressive transforms.
    Q : jax array of shape (num_states, latent_dim, latent_dim)
        Autoregressive noise covariances.
    delta_h: jax array of shape (num_states,)
        Mean change in heading for each discrete state.
    sigmasq_h: jax array of shape (num_states,)
        Variance of change in heading for each discrete state.
    delta_v: jax array of shape (num_states, 2)
        Mean change in centroid for each discrete state.
    sigmasq_v: jax array of shape (num_states,)
        Variance of change in centroid for each discrete state.
    pi : jax_array of shape (num_states, num_states)
        Transition probabilities.
    **kwargs : dict
        Overflow, for convenience.

    Returns
    ------
    z_marginals : jax array of shape (N, T - n_lags, num_states)
        Marginal probability of each discrete state at each time step.
    """
    nlags = get_nlags(Ab)
    params = (Ab, Q, delta_h, sigmasq_h, delta_v, sigmasq_v)
    masked_log_likelihoods = jax.lax.map(
        lambda args: _segment_log_likelihoods(*args, *params),
        (x, h, v, mask[:, nlags:]),
    )

    smoother = lambda lls: hmm_smoothed_marginals(pi, lls)
    return mixed_map(smoother)(masked_log_likelihoods)


@partial(jax.jit, static_argnames="num_states")
def resample_allocentric_dynamics_params(seed, *, mask, v, h, Ab, num_states, **kwargs):
    """
    Resample allocentric dynamics parameters for each state.

    Thin wrapper around :py:func:`jax_moseq.models.allo_dynamics.resample_allocentric_dynamics_params`
    that first removes first `nlags-1` timepoints of `v` and `h` and `mask`.
    """
    nlags = get_nlags(Ab)
    return allo_dynamics.resample_allocentric_dynamics_params(
        seed,
        mask=mask[..., nlags - 1 :],
        v=v[..., nlags - 1 :, :2],
        h=h[..., nlags - 1 :],
        num_states=num_states,
        **kwargs
    )


def perturb_heading_and_centroid(
    seed, mask, Y, Y_bar, obs_variance, delta_h, sigmasq_h, delta_v, sigmasq_v
):
    """
    Draw the heading and centroid of one segment jointly from an extended
    Kalman approximation to their posterior. The dynamics are given by

    h[t] = h[t-1] + delta_h[z_t] + N(0, sigmasq_h[z_t])
    v[t] = v[t-1] + R(h[t-1]) delta_v[z_t] + N(0, sigmasq_v[z_t] I_2)

    The keypoints depend on the heading through a rotation, and the filter
    linearizes that dependence around each frame's predicted heading, so
    the draw is from an approximation to the posterior rather than the
    posterior itself. :py:func:`resample_heading_and_centroid` keeps the
    heading and draws the centroid again given it with
    :py:func:`resample_centroid_given_heading`.

    The draw is :py:func:`jax_moseq.utils.kalman.extended_kalman_sample`,
    which conditions in Joseph form with the gain computed in information
    form, so the filtered covariances stay positive semi-definite in
    float32 at each segment's first frame, where the initial variance of
    1e4 meets keypoints tens of pixels from the centroid, and on masked
    frames, where a dynamics variance of 1e8 meets an observation variance
    of 1e-2. The emission covariance is passed as its diagonal entries.
    """

    def dynamics_function(hv, t):
        h, v = hv[:1], hv[1:]
        R = angle_to_rotation_matrix(h, 2)[0]
        v_next = v + delta_v[t] @ R.T
        h_next = h + delta_h[t]
        hv_next = jnp.concatenate([h_next, v_next])
        return hv_next * mask[t] + hv * (1 - mask[t])

    def emission_function(hv, t):
        h, v = hv[0], hv[1:]
        Ypred = apply_rotation(Y_bar[t], h) + v
        return Ypred.flatten()

    Ytarg = Y.reshape(-1, Y.shape[-2] * 2)

    # diagonal entries of each frame's emission covariance
    emission_covariance = jnp.repeat(obs_variance, 2, axis=-1) * mask[..., na]
    emission_covariance += 1e-2 * (1 - mask[..., na])

    dynamics_covariance = (
        jnp.vstack([sigmasq_h, sigmasq_v, sigmasq_v]).T[:, :, na] * jnp.eye(3)[na, :, :]
    )
    dynamics_covariance *= mask[..., 1:, na, na]
    dynamics_covariance += 1e8 * (1 - mask[..., 1:, na, na]) * jnp.eye(3)[na, :, :]

    params = ParamsNLGSSM(
        initial_mean=jnp.concatenate([jnp.zeros(1), Y[0].mean(0)]),
        initial_covariance=jnp.eye(3) * 1e4,
        dynamics_function=dynamics_function,
        dynamics_covariance=dynamics_covariance,
        emission_function=emission_function,
        emission_covariance=emission_covariance,
    )

    hv = extended_kalman_sample(seed, params, Ytarg, jnp.arange(len(mask)))
    h, v = hv[:, 0], hv[:, 1:]
    return h, v


def resample_centroid_given_heading(
    seed,
    mask,
    Y,
    Y_bar,
    obs_variance,
    h,
    delta_v,
    sigmasq_v,
    parallel_message_passing=True,
):
    """
    Draw the centroid from its conditional distribution given the heading.

    Given the heading, the centroid follows a linear-Gaussian model,

    v[t+1] = v[t] + R(h[t]) delta_v[t] + N(0, sigmasq_v[t] I_2)
    Y[t, j] = R(h[t]) Y_bar[t, j] + v[t] + N(0, obs_variance[t, j] I_2)

    with v[0] ~ N(mean of Y[0], 1e4 I_2), and the draw is exact, by Kalman
    filtering and backward sampling
    (:py:func:`jax_moseq.utils.kalman.kalman_sample`). The keypoints of each
    frame enter through their precision-weighted mean of
    Y[t, j] - R(h[t]) Y_bar[t, j], which carries the same information about
    v[t]. Masked frames follow :py:func:`perturb_heading_and_centroid`: their
    keypoints have variance 1e-2, a step out of a masked frame has no drift
    and a step into one has variance 1e8, so the masked frames at the end of
    a segment do not inform the frames before them.

    Parameters
    ----------
    seed : jr.PRNGKey
        JAX random seed.
    mask : jax array of shape (N, T)
        Mask of valid observations.
    Y : jax array of shape (N, T, k, 2)
        Keypoint observations.
    Y_bar : jax array of shape (N, T, k, 2)
        Aligned keypoints, before rotation and translation.
    obs_variance : jax array of shape (N, T, k)
        Variance of each keypoint's observation noise.
    h : jax array of shape (N, T)
        Heading angles.
    delta_v : jax array of shape (N, T - 1, 2)
        Mean centroid change of each step, in the frame of the heading at
        the step's start.
    sigmasq_v : jax array of shape (N, T - 1)
        Variance of each step's centroid change.
    parallel_message_passing : bool, default=True
        Use associative scan for Kalman sampling, which is faster on
        a GPU but has a significantly longer jit time.

    Returns
    ------
    v : jax array of shape (N, T, 2)
        Centroid positions.
    """
    num_steps = mask.shape[-1] - 1
    eye = jnp.eye(2, dtype=Y.dtype)

    variance = jnp.where(mask[..., na] > 0, obs_variance, 1e-2)
    gammasq = 1 / (1 / variance).sum(-1)
    mu = jnp.einsum(
        "...tkd,...tk->...td", Y - apply_rotation(Y_bar, h), gammasq[..., na] / variance
    )
    Rs = jnp.repeat(gammasq[..., na], 2, axis=-1)

    rotations = angle_to_rotation_matrix(h[..., :-1], 2).astype(Y.dtype)
    drift = jnp.einsum("...ij,...j->...i", rotations, delta_v)
    drift *= mask[..., :-1, na]
    step_variance = jnp.where(mask[..., 1:] > 0, sigmasq_v, 1e8)
    Q = step_variance[..., na, na] * eye

    # each step gets its own dynamics, so the masking is in A, B and Q
    # rather than in kalman_sample's masked parameters
    zs = jnp.arange(num_steps)
    A = jnp.broadcast_to(eye, (num_steps, 2, 2))
    m0 = Y[..., 0, :, :].mean(-2)
    S0 = eye * 1e4
    unmasked = jnp.ones(mask.shape[-1], dtype=bool)
    unused_masked_dynamics = {"weights": eye, "bias": jnp.zeros(2, Y.dtype), "cov": eye}
    unused_masked_obs_noise = jnp.ones(2, Y.dtype)

    seeds = jr.split(seed, mask.shape[0])
    in_axes = (0, 0, na, na, 0, na, na, 0, 0, na, na, 0, na, na)
    return jax.vmap(partial(kalman_sample, parallel=parallel_message_passing), in_axes)(
        seeds,
        mu,
        unmasked,
        zs,
        m0,
        S0,
        A,
        drift,
        Q,
        eye,
        jnp.zeros(2, Y.dtype),
        Rs,
        unused_masked_dynamics,
        unused_masked_obs_noise,
    )


@partial(jax.jit, static_argnames=("parallel_message_passing",))
def resample_heading_and_centroid(
    seed,
    mask,
    Y,
    x,
    z,
    s,
    Cd,
    sigmasq,
    delta_h,
    sigmasq_h,
    delta_v,
    sigmasq_v,
    sigmasq_height=1,
    parallel_message_passing=True,
    **kwargs
):
    """
    Resample centroids `v` and heading angles `h`.

    The heading is drawn with an extended Kalman sampler for the heading
    and centroid jointly (:py:func:`perturb_heading_and_centroid`), which
    linearizes the rotation of the keypoints, so the heading is a draw from
    an approximation to its posterior. The centroid that sampler draws
    alongside is discarded, and the centroid is drawn from its exact
    conditional given the heading
    (:py:func:`resample_centroid_given_heading`). For 3D keypoints, the
    height is drawn given the heading with
    :py:func:`jax_moseq.models.keypoint_slds.resample_location`.

    Parameters
    ----------
    seed : jr.PRNGKey
        JAX random seed.
    mask : jax array of shape (N, T)
        Mask of valid observations.
    Y : jax array of shape (N, T, k, d)
        Keypoint observations.
    x : jax array of shape (N, T, latent_dim)
        Latent trajectories.
    z : jax array of shape (N, T)
        Discrete states.
    s : jax array of shape (N, T, k)
        Noise scales.
    Cd : jax array of shape ((k - 1) * d, latent_dim + 1)
        Observation transform.
    sigmasq : jax_array of shape k
        Unscaled noise.
    delta_h : jax array of shape (num_states,)
        Mean change in heading for each discrete state.
    sigmasq_h : jax array of shape (num_states,)
        Variance of heading change for each discrete state.
    delta_v : jax array of shape (num_states, 2)
        Mean change in centroid for each discrete state.
    sigmasq_v : jax array of shape (num_states,)
        Variance of centroid change for each discrete state.
    sigmasq_height : float, default=1
        Variance of height change on each step.
    parallel_message_passing : bool, default=True
        Use associative scan for the Kalman sampling of the centroid,
        which is faster on a GPU but has a significantly longer jit time.
        A Python bool, since it selects the compiled program.
    **kwargs : dict
        Overflow, for convenience.

    Returns
    ------
    h : jax array of shape (N, T)
        Resampled heading angles.
    v : jax array of shape (N, T, d)
        Resampled centroid positions.
    """
    # pad the state sequence to account for AR lags
    nlags = mask.shape[-1] - z.shape[-1]
    z_padding = jnp.repeat(z[..., 0:1], nlags - 1, axis=-1)
    z = jnp.concatenate([z_padding, z], axis=-1)

    obs_variance = sigmasq * s
    Y_bar = estimate_aligned(x, Cd, Y.shape[-2])[..., :2]

    # draw the heading with an extended Kalman sampler
    seeds = jr.split(seed, Y.shape[0])
    h, _ = jax.vmap(perturb_heading_and_centroid)(
        seeds,
        mask,
        Y[..., :2],
        Y_bar,
        obs_variance,
        delta_h[z],
        sigmasq_h[z],
        delta_v[z],
        sigmasq_v[z],
    )

    # draw the centroid given the heading
    v = resample_centroid_given_heading(
        jr.fold_in(seed, 1),
        mask,
        Y[..., :2],
        Y_bar,
        obs_variance,
        h,
        delta_v[z],
        sigmasq_v[z],
        parallel_message_passing=parallel_message_passing,
    )

    # if the keypoints are 3D, then resample the height
    if Y.shape[-1] == 3:
        seed = jr.split(seed)[0]
        v_height = keypoint_slds.resample_location(
            seed,
            Y,
            mask,
            x,
            h,
            s,
            Cd,
            sigmasq,
            sigmasq_height,
            parallel_message_passing=parallel_message_passing,
        )[..., 2:]
        v = jnp.concatenate([v, v_height], axis=-1)

    return h, v


@full_float32_matmuls
def resample_model(
    data,
    seed,
    states,
    params,
    hypparams,
    noise_prior,
    ar_only=False,
    states_only=False,
    skip_noise=False,
    ignore_allo_dynamics_for_location_sampling=False,
    verbose=False,
    jitter=0,
    parallel_message_passing=None,
    **kwargs
):
    """
    Resamples the allocentric keypoint SLDS model.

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
    noise_prior : scalar or jax array broadcastable to ``s``
        Prior on noise scale.
    ar_only : bool, default=False
        Whether to restrict sampling to ARHMM components.
    states_only : bool, default=False
        Whether to restrict sampling to states.
    skip_noise : bool, default=False
        Whether to exclude ``sigmasq`` and ``s`` from resampling.
    ignore_allo_dynamics_for_location_sampling : default=False
        Whether to ignore allocentric dynamics when resampling centroid
        and heading using
    jitter : float, default=1e-3
        Amount to boost the diagonal of the covariance matrix
        during backward-sampling of the continuous states.
    verbose : bool, default=False
        Whether to print progress info during resampling.
    parallel_message_passing : bool, optional
        Use associative scan for the Kalman sampling of the continuous
        states and the centroid, which is faster on a GPU but has a
        significantly longer jit time. If not given, the continuous
        states use the sequential sampler and the centroid the
        associative scan.

    Returns
    ------
    model : dict
        Dictionary containing the hyperparameters and
        updated seed, states, and parameters of the model.
    """
    # Without an explicit choice, the continuous states use the sequential
    # Kalman sampler and the centroid the parallel one.
    parallel_x = bool(parallel_message_passing)
    parallel_v = True if parallel_message_passing is None else parallel_message_passing

    seed = jr.split(seed)[1]
    params = params.copy()
    states = states.copy()

    if not states_only:
        if verbose:
            print("Resampling pi (transition matrix)")
        params["betas"], params["pi"] = arhmm.resample_hdp_transitions(
            seed, **data, **states, **params, **hypparams["trans_hypparams"]
        )

        if verbose:
            print("Resampling Ab,Q (AR parameters)")
        params["Ab"], params["Q"] = arhmm.resample_ar_params(
            seed, **data, **states, **params, **hypparams["ar_hypparams"]
        )

        if verbose:
            print("Resampling allocentric dynamics")
        (
            params["delta_h"],
            params["sigmasq_h"],
            params["delta_v"],
            params["sigmasq_v"],
        ) = resample_allocentric_dynamics_params(
            seed, **data, **states, **params, **hypparams["allo_hypparams"]
        )

    if verbose:
        print("Resampling z (discrete latent states)")
    states["z"] = resample_discrete_stateseqs(seed, **data, **states, **params)

    if not ar_only:
        if not (states_only or skip_noise):
            if verbose:
                print("Resampling sigmasq (global noise scales)")
            params["sigmasq"] = keypoint_slds.resample_obs_variance(
                seed,
                **data,
                **states,
                **params,
                s_0=noise_prior,
                **hypparams["obs_hypparams"]
            )

        if verbose:
            print("Resampling x (continuous latent states)")
        states["x"] = keypoint_slds.resample_continuous_stateseqs(
            seed,
            **data,
            **states,
            **params,
            jitter=jitter,
            parallel_message_passing=parallel_x
        )

        if verbose:
            print("Resampling centroid and heading")
        if ignore_allo_dynamics_for_location_sampling:
            states["h"] = keypoint_slds.resample_heading(
                seed, **data, **states, **params
            )
            states["v"] = keypoint_slds.resample_location(
                seed,
                **data,
                **states,
                **params,
                **hypparams["cen_hypparams"],
                parallel_message_passing=parallel_v
            )
        else:
            states["h"], states["v"] = resample_heading_and_centroid(
                seed,
                **data,
                **states,
                **params,
                **hypparams["allo_hypparams"],
                parallel_message_passing=parallel_v
            )

        if not skip_noise:
            if verbose:
                print("Resampling s (local noise scales)")
            states["s"] = keypoint_slds.resample_scales(
                seed,
                **data,
                **states,
                **params,
                s_0=noise_prior,
                **hypparams["obs_hypparams"]
            )

    return {
        "seed": seed,
        "states": states,
        "params": params,
        "hypparams": hypparams,
        "noise_prior": noise_prior,
    }
