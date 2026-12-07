import jax
import jax.numpy as jnp
import jax.random as jr

from functools import partial

from dynamax.hidden_markov_model.inference import hmm_posterior_mode

from jax_moseq.utils import nan_check, mixed_map
from jax_moseq.utils import convert_data_precision
from jax_moseq.utils.distributions import (
    hmm_smoothed_marginals,
    sample_hmm_stateseq,
)
from jax_moseq.utils.autoregression import get_nlags
from jax_moseq.utils.transitions import resample_hdp_transitions

from jax_moseq.models.arhmm.gibbs import _resample_ar_params
from jax_moseq.models.robust_arhmm.log_prob import (
    nu_log_posterior,
    robust_ar_log_likelihood,
    tau_posterior_params,
)

na = jnp.newaxis

# Metropolis-Hastings settings for the degrees of freedom, matching
# pybasicbayes RobustRegression._resample_nu.
NU_MH_STEPS = 100
NU_PROPOSAL_STD = 0.1
NU_MIN = 1e-3


@jax.jit
def resample_discrete_stateseqs(seed, x, mask, Ab, Q, nu, pi, **kwargs):
    """Resample the discrete state sequence ``z`` under multivariate-t noise."""
    nlags = get_nlags(Ab)
    log_likelihoods = jax.lax.map(
        partial(robust_ar_log_likelihood, x), (Ab, Q, nu)
    )
    _, z = jax.vmap(sample_hmm_stateseq, in_axes=(0, na, 0, 0))(
        jr.split(seed, mask.shape[0]),
        pi,
        jnp.moveaxis(log_likelihoods, 0, -1),
        mask.astype(float)[:, nlags:],
    )
    return z


@jax.jit
def stateseq_marginals(x, mask, Ab, Q, nu, pi, **kwargs):
    """Marginal probability of each state at each time step.

    The heavy-tailed counterpart of
    ``jax_moseq.models.arhmm.gibbs.stateseq_marginals``, and the counterpart of
    moseq2-model's ``run_e_step``: it returns the posterior over states at
    every frame rather than one sampled assignment, which is what a caller
    wants when it needs per-frame uncertainty instead of a single draw.

    Parameters
    ----------
    x : jax array of shape (N, T, latent_dim)
        Latent trajectories.
    mask : jax array of shape (N, T)
        Binary indicator for which data points are valid.
    Ab : jax array of shape (num_states, latent_dim, ar_dim)
        Autoregressive transforms.
    Q : jax array of shape (num_states, latent_dim, latent_dim)
        Autoregressive noise covariances.
    nu : jax array of shape (num_states,)
        Degrees of freedom.
    pi : jax array of shape (num_states, num_states)
        Transition probabilities.
    **kwargs : dict
        Overflow, for convenience.

    Returns
    -------
    z_marginals : jax array of shape (N, T - nlags, num_states)
        Marginal probability of each discrete state at each time step.
    """
    nlags = get_nlags(Ab)

    log_likelihoods = jax.lax.map(
        partial(robust_ar_log_likelihood, x), (Ab, Q, nu)
    )
    log_likelihoods = jnp.moveaxis(log_likelihoods, 0, -1)
    masked_log_likelihoods = log_likelihoods * mask[:, nlags:, na]

    smoother = lambda lls: hmm_smoothed_marginals(pi, lls)
    return mixed_map(smoother)(masked_log_likelihoods)


@jax.jit
def stateseq_mode(x, mask, Ab, Q, nu, pi, **kwargs):
    """Most probable state sequence at each time step.

    The Viterbi counterpart of :py:func:`stateseq_marginals`: it returns the
    single most probable state sequence rather than the per-frame posterior or a
    draw from it. This is what moseq2-model's ``apply_model`` needs, since
    applying a fitted model to new recordings should be deterministic -- two
    runs over the same data must label it the same way.

    Parameters
    ----------
    x : jax array of shape (N, T, latent_dim)
        Latent trajectories.
    mask : jax array of shape (N, T)
        Binary indicator for valid frames.
    Ab : jax array of shape (num_states, latent_dim, ar_dim)
        Autoregressive transforms.
    Q : jax array of shape (num_states, latent_dim, latent_dim)
        Autoregressive noise covariances.
    nu : jax array of shape (num_states,)
        Degrees of freedom.
    pi : jax array of shape (num_states, num_states)
        Transition probabilities.
    **kwargs : dict
        Overflow, for convenience.

    Returns
    -------
    z : jax array of shape (N, T - nlags)
        Most probable discrete state at each time step.
    """
    nlags = get_nlags(Ab)
    num_states = pi.shape[0]

    initial_distribution = jnp.ones(num_states) / num_states
    log_likelihoods = jax.lax.map(
        partial(robust_ar_log_likelihood, x), (Ab, Q, nu)
    )
    log_likelihoods = jnp.moveaxis(log_likelihoods, 0, -1)
    masked_log_likelihoods = log_likelihoods * mask[:, nlags:, na]

    decode = lambda lls: hmm_posterior_mode(initial_distribution, pi, lls)
    return convert_data_precision(mixed_map(decode)(masked_log_likelihoods))


@jax.jit
def resample_tau(seed, x, mask, z, Ab, Q, nu, **kwargs):
    """Resample the per-frame precisions of the scale-mixture representation.

    Returns
    -------
    tau : jax array of shape (N, T - nlags)
        Precisions scaling the noise covariance at each frame.
    """
    a, b = tau_posterior_params(x, z, Ab, Q, nu)
    tau = jr.gamma(seed, a) / b
    # Masked frames carry no information; pinning them to one keeps them from
    # contributing anything through the weighted statistics below.
    nlags = get_nlags(Ab)
    return jnp.where(mask[:, nlags:] > 0, tau, 1.0)


@nan_check
@partial(jax.jit, static_argnames=("num_states", "nlags"))
def resample_ar_params(
    seed, *, nlags, num_states, mask, x, z, tau, nu_0, S_0, M_0, K_0, **kwargs
):
    """Resample ``Ab`` and ``Q`` from precision-weighted sufficient statistics.

    The Gaussian AR-HMM's step
    (``jax_moseq.models.arhmm.gibbs.resample_ar_params``) with each frame's
    contribution to its state's sums weighted by its sampled precision
    ``tau``, which is what turns the multivariate-t observation model into a
    conditionally Gaussian one. The degrees of freedom advance by the number
    of frames each state labels, not by the sum of their weights, matching
    ``RobustRegression._get_scaled_statistics``, which returns the raw count
    ``n`` alongside the weighted moments.

    As in the Gaussian step, the precision of ``x`` selects the computation
    (``jax_moseq.models.arhmm.gibbs.ar_params_use_refinement``). In float32
    each state's posterior mean AR matrix is refined with passes over its
    frames and the inverse-Wishart scale is computed from the weighted
    residuals (:py:func:`resample_ar_params_with_passes`); in any other
    precision both are computed from the per-state sums. The sums are formed
    a chunk of frames at a time, so no (num_states, frames) array is held.

    Parameters
    ----------
    seed : jr.PRNGKey
        JAX random seed.
    nlags : int
        Number of autoregressive lags.
    num_states : int
        Max number of HMM states.
    mask : jax array of shape (N, T)
        Binary indicator for valid frames.
    x : jax array of shape (N, T, latent_dim)
        Latent trajectories.
    z : jax array of shape (N, T - n_lags)
        Discrete state sequences.
    tau : jax array of shape (N, T - n_lags)
        Per-frame precisions of the scale-mixture representation.
    nu_0 : int
        Inverse-Wishart degrees of freedom parameter for Q.
    S_0 : jax array of shape (latent_dim, latent_dim)
        Inverse-Wishart scale parameter for Q.
    M_0 : jax array of shape (latent_dim, ar_dim)
        Matrix normal expectation for Ab.
    K_0 : jax array of shape (ar_dim, ar_dim)
        Matrix normal column scale parameter for Ab.
    **kwargs : dict
        Overflow, for convenience.

    Returns
    ------
    Ab : jax array of shape (num_states, latent_dim, ar_dim)
        Autoregressive transforms.
    Q : jax array of shape (num_states, latent_dim, latent_dim)
        Autoregressive noise covariances.
    """
    Ab, Q, _ = _tau_weighted_ar_params(
        seed, nlags, num_states, mask, x, z, tau, nu_0, S_0, M_0, K_0
    )
    return Ab, Q


@partial(jax.jit, static_argnames=("num_states", "nlags"))
def resample_ar_params_with_passes(
    seed, *, nlags, num_states, mask, x, z, tau, nu_0, S_0, M_0, K_0, **kwargs
):
    """Resample ``Ab`` and ``Q``, and return the number of refinement passes
    each state took.

    Draws what :py:func:`resample_ar_params` draws. The passes are those of
    the Gaussian step
    (``jax_moseq.models.arhmm.gibbs.resample_ar_params_with_passes``), taken
    over the ``tau``-weighted frames.

    Parameters are those of :py:func:`resample_ar_params`.

    Returns
    ------
    Ab : jax array of shape (num_states, latent_dim, ar_dim)
        Autoregressive transforms.
    Q : jax array of shape (num_states, latent_dim, latent_dim)
        Autoregressive noise covariances.
    passes : jax array of shape (num_states,)
        Passes over the frames each state took, each of which computes its
        residuals; 0 for every state in precisions other than float32.
    """
    return _tau_weighted_ar_params(
        seed, nlags, num_states, mask, x, z, tau, nu_0, S_0, M_0, K_0
    )


def _tau_weighted_ar_params(seed, nlags, num_states, mask, x, z, tau, nu_0, S_0, M_0, K_0):
    # a frame weighs mask * tau in its state's sums and counts once if that
    # weight is positive, so a masked frame adds nothing to either
    weights = mask[..., nlags:] * tau
    return _resample_ar_params(
        seed, nlags, num_states, x, z, weights, weights > 0, nu_0, S_0, M_0, K_0
    )


@partial(jax.jit, static_argnames=("num_steps",))
def nu_mh_walk(seed, nu, n_obs, mean_tau, mean_log_tau, num_steps=NU_MH_STEPS):
    """Metropolis-Hastings walk on one state's degrees of freedom.

    A symmetric normal proposal on ``nu`` with a Gamma prior, run for a fixed
    number of steps. Proposals at or below ``NU_MIN`` are rejected. With
    ``n_obs = 0`` the likelihood term vanishes and the walk targets the prior
    alone, which is how ``pybasicbayes.RobustRegression`` draws its starting
    ``nu`` at construction; see :py:func:`init_nu`.
    """

    def step(carry, step_seed):
        current, lp_current = carry
        prop_seed, accept_seed = jr.split(step_seed)
        proposal = current + NU_PROPOSAL_STD * jr.normal(prop_seed)
        lp_proposal = nu_log_posterior(
            jnp.maximum(proposal, NU_MIN), n_obs, mean_tau, mean_log_tau
        )
        accept = jnp.logical_and(
            proposal > NU_MIN,
            jnp.log(jr.uniform(accept_seed)) < lp_proposal - lp_current,
        )
        current = jnp.where(accept, proposal, current)
        lp_current = jnp.where(accept, lp_proposal, lp_current)
        return (current, lp_current), None

    lp_init = nu_log_posterior(nu, n_obs, mean_tau, mean_log_tau)
    (final, _), _ = jax.lax.scan(
        step, (nu, lp_init), jr.split(seed, num_steps)
    )
    return final


@partial(jax.jit, static_argnames=("num_states", "nlags"))
def resample_nu(seed, mask, z, tau, nu, num_states, nlags, **kwargs):
    """Resample each state's degrees of freedom by Metropolis-Hastings.

    Runs :py:func:`nu_mh_walk` for every state against the sufficient
    statistics of its sampled precisions. States with no assigned frames keep
    their current value.
    """
    valid = mask[:, nlags:] > 0
    flat_z = z.reshape(-1)
    flat_tau = tau.reshape(-1)
    flat_valid = valid.reshape(-1)

    onehot = jnp.eye(num_states)[:, flat_z] * flat_valid.reshape(1, -1)
    n_obs = onehot.sum(1)
    sum_tau = (onehot * flat_tau.reshape(1, -1)).sum(1)
    sum_log_tau = (onehot * jnp.log(flat_tau).reshape(1, -1)).sum(1)

    safe_n = jnp.maximum(n_obs, 1.0)
    mean_tau = sum_tau / safe_n
    mean_log_tau = sum_log_tau / safe_n

    # vmap rather than lax.map: the states are independent, and mapping them
    # sequentially would serialize num_states * NU_MH_STEPS scan steps.
    final = jax.vmap(nu_mh_walk)(
        jr.split(seed, num_states), nu, n_obs, mean_tau, mean_log_tau
    )
    # A state with no frames has no information about its own nu.
    return jnp.where(n_obs > 0, final, nu)


def resample_model(
    data, seed, states, params, hypparams, states_only=False, verbose=False, **kwargs
):
    """Resample the robust ARHMM.

    Adds two steps to the Gaussian sampler: the per-frame precisions ``tau``
    that represent the multivariate-t noise as a scale mixture, and the
    per-state degrees of freedom ``nu``.
    """
    seed = jr.split(seed)[1]
    params = params.copy()
    states = states.copy()

    ar_hypparams = hypparams["ar_hypparams"]
    nlags = ar_hypparams["nlags"]
    num_states = ar_hypparams["num_states"]

    if verbose:
        print("Resampling tau (precisions)")
    states["tau"] = resample_tau(seed, **data, **states, **params)

    if not states_only:
        if verbose:
            print("Resampling pi (transition matrix)")
        params["betas"], params["pi"] = resample_hdp_transitions(
            seed, **data, **states, **params, **hypparams["trans_hypparams"]
        )

        if verbose:
            print("Resampling Ab,Q (AR parameters)")
        params["Ab"], params["Q"] = resample_ar_params(
            seed, **data, **states, **params, **ar_hypparams
        )

        if verbose:
            print("Resampling nu (degrees of freedom)")
        params["nu"] = resample_nu(
            seed, data["mask"], states["z"], states["tau"], params["nu"],
            num_states, nlags,
        )

    if verbose:
        print("Resampling z (discrete latent states)")
    states["z"] = resample_discrete_stateseqs(seed, **data, **states, **params)

    return {
        "seed": seed,
        "states": states,
        "params": params,
        "hypparams": hypparams,
    }
