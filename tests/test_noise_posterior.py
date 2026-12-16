"""Posterior draws of the observation noise of the keypoint SLDS and the SLDS.

In the keypoint models each keypoint's squared error sums its d coordinates
(d = 2 or 3), which share one global variance ``sigmasq`` and one noise
scale ``s`` per frame. Residuals are simulated with known variances around
fixed predicted coordinates, and:

- the draws of ``sigmasq`` average to their scaled inverse chi-squared
  posterior's mean, with nu_sigma + d degrees of freedom per valid frame,
  and recover the simulated variances, in 2D and 3D, with masked frames
  that hold large errors;
- the draws of ``s`` are calibrated: with ``s`` simulated from its prior,
  the simulated value's rank among posterior draws is uniform, in 2D and
  3D, and a draw with nu_s + 3 degrees of freedom on 2D data fails the
  same check;
- the SLDS, whose squared errors are one per observation dimension, draws
  both with 1 degree of freedom per frame;
- on 3D data the draws equal 0.3.14's, which counted 3 coordinates.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from jax_moseq.models import keypoint_slds, slds  # noqa: E402
from jax_moseq.models.keypoint_slds.gibbs import compute_squared_error  # noqa: E402
from jax_moseq.models.slds.gibbs import _resample_spread  # noqa: E402

N_SEGMENTS = 4
T = 2500
NUM_KEYPOINTS = 4
LATENT_DIM = 3
SIGMASQ = np.array([0.5, 1.0, 2.0, 4.0])
NU_S = 5
S_0 = 1.0


def keypoint_problem(d, seed=0):
    """Keypoints at the centroid (Cd = 0), so the predicted coordinates are
    the centroid ``v``, observed with noise of variance sigmasq * s in each
    of the d coordinates. The last 500 frames of the first segment are
    masked and hold errors 100 times larger."""
    rng = np.random.default_rng(seed)
    s = NU_S * S_0 / rng.chisquare(NU_S, (N_SEGMENTS, T, NUM_KEYPOINTS))
    v = rng.standard_normal((N_SEGMENTS, T, d)).cumsum(1)
    noise = np.sqrt(SIGMASQ * s)[..., None] * rng.standard_normal((N_SEGMENTS, T, NUM_KEYPOINTS, d))
    mask = np.ones((N_SEGMENTS, T))
    mask[0, -500:] = 0
    noise[0, -500:] *= 10
    return {
        "Y": jnp.asarray(v[:, :, None, :] + noise),
        "mask": jnp.asarray(mask),
        "x": jnp.zeros((N_SEGMENTS, T, LATENT_DIM)),
        "v": jnp.asarray(v),
        "h": jnp.zeros((N_SEGMENTS, T)),
        "Cd": jnp.zeros(((NUM_KEYPOINTS - 1) * d, LATENT_DIM + 1)),
        "s": jnp.asarray(s),
    }


@pytest.mark.parametrize("d", [2, 3])
def test_obs_variance_draws_match_their_posterior(d):
    p = keypoint_problem(d)
    nu_sigma, sigmasq_0 = 2.0, 1.0
    seeds = jr.split(jr.PRNGKey(1), 4000)
    draws = jax.vmap(
        lambda seed: keypoint_slds.resample_obs_variance(
            seed, **p, nu_sigma=nu_sigma, sigmasq_0=sigmasq_0
        )
    )(seeds)
    draws = np.asarray(draws)

    sqerr = np.asarray(compute_squared_error(p["Y"], p["x"], p["v"], p["h"], p["Cd"], p["mask"]))
    S = (sqerr / np.asarray(p["s"])).reshape(-1, NUM_KEYPOINTS).sum(0)
    n = float(np.asarray(p["mask"]).sum())
    degs = nu_sigma + d * n
    posterior_mean = (nu_sigma * sigmasq_0 + S) / (degs - 2)
    posterior_sd = posterior_mean * np.sqrt(2 / (degs - 4))

    # the mean of 4,000 draws is within 4 standard errors of the posterior mean
    assert np.all(np.abs(draws.mean(0) - posterior_mean) < 4 * posterior_sd / np.sqrt(len(seeds)))
    np.testing.assert_allclose(draws.std(0), posterior_sd, rtol=0.05)
    # and the posterior recovers the simulated variances (n d = 18,000 or
    # 27,000 squared errors per keypoint: within 3%; counting 3 coordinates
    # on 2D data gives 2/3 of them)
    np.testing.assert_allclose(draws.mean(0), SIGMASQ, rtol=0.03)


@pytest.mark.parametrize("d", [2, 3])
def test_scale_draws_are_calibrated(d):
    """s simulated from its prior; with 19 posterior draws per valid frame
    and keypoint, the simulated value's rank among them is uniform on 0-19
    (38,000 ranks)."""
    p = keypoint_problem(d, seed=1)
    sigmasq = jnp.asarray(SIGMASQ)
    seeds = jr.split(jr.PRNGKey(2), 19)
    draws = jax.vmap(
        lambda seed: keypoint_slds.resample_scales(
            seed, p["Y"], p["x"], p["v"], p["h"], p["Cd"], sigmasq, NU_S, S_0
        )
    )(seeds)
    valid = np.asarray(p["mask"]) > 0
    ranks = (np.asarray(draws) < np.asarray(p["s"])).sum(0)[valid].ravel()
    counts = np.bincount(ranks, minlength=20)
    assert stats.chisquare(counts).pvalue > 0.001

    # the same check rejects nu_s + 3 degrees of freedom on 2D data
    if d == 2:
        sqerr = compute_squared_error(p["Y"], p["x"], p["v"], p["h"], p["Cd"])
        wrong = jax.vmap(
            lambda seed: slds.resample_scales_from_sqerr(seed, sqerr, sigmasq, NU_S, S_0, d=3)
        )(seeds)
        wrong_ranks = (np.asarray(wrong) < np.asarray(p["s"])).sum(0)[valid].ravel()
        assert stats.chisquare(np.bincount(wrong_ranks, minlength=20)).pvalue < 1e-6


def slds_problem(seed=0):
    """SLDS observations of dimension 5 around an affine map of the
    latents, each dimension with its own variance and scale."""
    rng = np.random.default_rng(seed)
    obs_dim = 5
    sigmasq = np.geomspace(0.5, 4.0, obs_dim)
    s = NU_S * S_0 / rng.chisquare(NU_S, (N_SEGMENTS, T, obs_dim))
    x = rng.standard_normal((N_SEGMENTS, T, LATENT_DIM))
    Cd = rng.standard_normal((obs_dim, LATENT_DIM + 1))
    Y = x @ Cd[:, :-1].T + Cd[:, -1] + np.sqrt(sigmasq * s) * rng.standard_normal(s.shape)
    return sigmasq, {
        "Y": jnp.asarray(Y),
        "mask": jnp.ones((N_SEGMENTS, T)),
        "x": jnp.asarray(x),
        "Cd": jnp.asarray(Cd),
        "s": jnp.asarray(s),
    }


def test_slds_draws_count_one_degree_of_freedom_per_observation():
    sigmasq, p = slds_problem()
    seeds = jr.split(jr.PRNGKey(3), 2000)
    draws = jax.vmap(
        lambda seed: slds.resample_obs_variance(seed, **p, nu_sigma=2.0, sigmasq_0=1.0)
    )(seeds)
    np.testing.assert_allclose(np.asarray(draws).mean(0), sigmasq, rtol=0.03)

    s_draws = jax.vmap(
        lambda seed: slds.resample_scales(
            seed, p["Y"], p["x"], p["Cd"], jnp.asarray(sigmasq), NU_S, S_0
        )
    )(jr.split(jr.PRNGKey(4), 19))
    ranks = (np.asarray(s_draws) < np.asarray(p["s"])).sum(0).ravel()
    assert stats.chisquare(np.bincount(ranks, minlength=20)).pvalue > 0.001


@jax.jit
def obs_variance_from_sqerr_0_3_14(seed, sqerr, mask, s, nu_sigma, sigmasq_0):
    degs = nu_sigma + 3 * mask.sum()
    k = sqerr.shape[-1]
    S_y = (sqerr / s).reshape(-1, k).sum(0)
    variance = nu_sigma * sigmasq_0 + S_y
    return _resample_spread(seed, degs, variance)


@jax.jit
def scales_from_sqerr_0_3_14(seed, sqerr, sigmasq, nu_s, s_0):
    degs = nu_s + 3
    variance = sqerr / sigmasq + s_0 * nu_s
    return _resample_spread(seed, degs, variance)


@jax.jit
def obs_variance_0_3_14(seed, Y, mask, Cd, x, v, h, s, nu_sigma, sigmasq_0):
    """0.3.14's keypoint_slds.resample_obs_variance, which counted 3
    coordinates per squared error."""
    sqerr = compute_squared_error(Y, x, v, h, Cd, mask)
    return obs_variance_from_sqerr_0_3_14(seed, sqerr, mask, s, nu_sigma, sigmasq_0)


@jax.jit
def scales_0_3_14(seed, Y, x, v, h, Cd, sigmasq, nu_s, s_0):
    """0.3.14's keypoint_slds.resample_scales."""
    sqerr = compute_squared_error(Y, x, v, h, Cd)
    return scales_from_sqerr_0_3_14(seed, sqerr, sigmasq, nu_s, s_0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_3d_draws_equal_0_3_14s(dtype):
    """Float32 runs with 64-bit types off, as keypoint-moseq fits."""
    problem = keypoint_problem(3, seed=2)
    seeds = jr.split(jr.PRNGKey(5), 3)
    with jax.enable_x64(dtype == jnp.float64):
        p = {k: jnp.asarray(np.asarray(v), dtype) for k, v in problem.items()}
        sigmasq = jnp.asarray(SIGMASQ, dtype)
        compare_3d_draws(p, sigmasq, seeds, dtype)


def compare_3d_draws(p, sigmasq, seeds, dtype):
    nu_sigma, sigmasq_0 = 1e5, 0.1
    args = (p["Y"], p["x"], p["v"], p["h"], p["Cd"], sigmasq, NU_S, S_0)
    for seed in seeds:
        new_sigmasq = keypoint_slds.resample_obs_variance(
            seed, **p, nu_sigma=nu_sigma, sigmasq_0=sigmasq_0
        )
        old_sigmasq = obs_variance_0_3_14(
            seed, p["Y"], p["mask"], p["Cd"], p["x"], p["v"], p["h"], p["s"], nu_sigma, sigmasq_0
        )
        new_s = keypoint_slds.resample_scales(seed, *args)
        # resample_scales draws each session with its own seed from
        # jr.split(seed, N), so 0.3.14's draw is replayed per session
        old_s = jax.vmap(
            lambda sd, Y, x, v, h: scales_0_3_14(sd, Y, x, v, h, *args[4:])
        )(jr.split(seed, p["Y"].shape[0]), *args[:4])
        assert new_sigmasq.dtype == new_s.dtype == dtype
        np.testing.assert_array_equal(new_sigmasq, old_sigmasq)
        np.testing.assert_array_equal(new_s, old_s)
