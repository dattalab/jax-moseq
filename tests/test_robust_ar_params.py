"""The robust AR-HMM's AR-parameter step from per-state sufficient statistics.

The robust ``resample_ar_params`` is the Gaussian step of
``tests/test_ar_params.py`` with each frame weighted by ``mask * tau``. It
must draw what one ``tau``-weighted regression per state over all frames
draws (jax-moseq 0.3.12's computation, kept here as the reference), up to
the summation order of the statistics, including for a state that labels no
frame. The inverse-Wishart's degrees of freedom advance by the number of
frames a state labels, not by the sum of their ``tau``, as in pybasicbayes'
``RobustRegression._get_scaled_statistics``. With every ``tau`` equal to one
it draws exactly what the Gaussian step draws. It forms the statistics a
chunk of frames at a time, so it holds no (num_states, frames) array.

In float32 the step stays finite where the residual sum of a state is below
the resolution of its float32 sums of x x^T, and it reports how many
refinement passes each state took, as the Gaussian step does.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jax_moseq.models import arhmm  # noqa: E402
from jax_moseq.models.arhmm import init_hyperparams  # noqa: E402
from jax_moseq.models.robust_arhmm import (  # noqa: E402
    resample_ar_params,
    resample_ar_params_with_passes,
)
from jax_moseq.utils import pad_affine, psd_inv, psd_solve  # noqa: E402
from jax_moseq.utils.autoregression import get_lags  # noqa: E402
from jax_moseq.utils.distributions import sample_mniw  # noqa: E402

N_SEGMENTS = 20
T = 402
LATENT_DIM = 2
NUM_STATES = 50
NLAGS = 2
UNUSED_STATE = 7

FLOAT_INPUTS = ("x", "mask", "tau", "S_0", "M_0", "K_0")


@pytest.fixture(scope="module")
def inputs():
    """Random labels over 50 states, one of which (UNUSED_STATE) labels no
    frame, masked frames in two segments, and tau drawn from Gamma(2, 1/2)
    (mean 1, SD 0.7), pinned to one at masked frames as ``resample_tau``
    pins it."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((N_SEGMENTS, T, LATENT_DIM)).cumsum(1) * 0.3
    mask = np.ones((N_SEGMENTS, T))
    mask[3, 300:] = 0
    mask[5, 10:40] = 0
    z = rng.integers(0, NUM_STATES, size=(N_SEGMENTS, T - NLAGS))
    z[z == UNUSED_STATE] = UNUSED_STATE + 1
    tau = rng.gamma(2.0, 0.5, size=(N_SEGMENTS, T - NLAGS))
    tau[mask[:, NLAGS:] == 0] = 1.0
    hypparams = init_hyperparams(
        {"num_states": NUM_STATES},
        {"latent_dim": LATENT_DIM, "nlags": NLAGS, "S_0_scale": 0.01, "K_0_scale": 10.0},
    )["ar_hypparams"]
    return {
        "x": jnp.asarray(x),
        "mask": jnp.asarray(mask),
        "z": jnp.asarray(z),
        "tau": jnp.asarray(tau),
        **hypparams,
    }


def as_float32(inputs):
    return {k: jnp.asarray(v, jnp.float32) if k in FLOAT_INPUTS else v
            for k, v in inputs.items()}


def frames_and_weights(x, mask, z, tau, num_states, nlags):
    """x_in and x_out of every frame, and a (num_states, frames) array of
    each frame's weight in each state's sums, as 0.3.12's robust step formed
    them."""
    weights = mask[..., nlags:] * tau
    masks = weights.reshape(1, -1) * jnp.eye(num_states)[:, z.reshape(-1)]
    x_in = pad_affine(get_lags(x, nlags)).reshape(-1, nlags * x.shape[-1] + 1)
    x_out = x[..., nlags:, :].reshape(-1, x.shape[-1])
    return x_in, x_out, masks


def einsum_statistics(x_in, x_out, weights):
    """One state's tau-weighted sums of x_out x_out^T, x_out x_in^T and
    x_in x_in^T over all frames, as 0.3.12's robust step formed them."""
    S_out_out = jnp.einsum("ti,tj,t->ij", x_out, x_out, weights)
    S_out_in = jnp.einsum("ti,tj,t->ij", x_out, x_in, weights)
    S_in_in = jnp.einsum("ti,tj,t->ij", x_in, x_in, weights)
    return S_out_out, S_out_in, S_in_in


def posterior(S_out_out, S_out_in, S_in_in, S_0, M_0, K_0):
    """The matrix normal inverse-Wishart posterior's M_n, K_n and S_n, from
    the sums."""
    K_0_inv = psd_inv(K_0)
    K_n_inv = K_0_inv + S_in_in
    K_n = psd_inv(K_n_inv)
    M_n = psd_solve(K_n_inv.T, K_0_inv @ M_0.T + S_out_in.T).T
    S_n = S_0 + S_out_out + (M_0 @ K_0_inv @ M_0.T - M_n @ K_n_inv @ M_n.T)
    return M_n, K_n, S_n


@pytest.fixture(scope="module")
def tau_weighted_regression():
    @jax.jit
    def ar_params(seed, x, mask, z, tau, nu_0, S_0, M_0, K_0, count_tau=False):
        """One tau-weighted regression per state over all frames, as jax-moseq
        0.3.12's robust step drew it. The degrees of freedom advance by the
        state's frame count, or with ``count_tau`` by the sum of its tau."""
        seeds = jr.split(seed, NUM_STATES)
        x_in, x_out, masks = frames_and_weights(x, mask, z, tau, NUM_STATES, NLAGS)

        def one_state(args):
            seed, weights = args
            stats = einsum_statistics(x_in, x_out, weights)
            M_n, K_n, S_n = posterior(*stats, S_0, M_0, K_0)
            n = jnp.where(count_tau, weights.sum(), (weights > 0).sum())
            return sample_mniw(seed, nu_0 + n, S_n, M_n, K_n)

        return jax.lax.map(one_state, (seeds, masks))

    def run(seed, inputs, count_tau=False):
        i = inputs
        return ar_params(
            seed, i["x"], i["mask"], i["z"], i["tau"],
            i["nu_0"], i["S_0"], i["M_0"], i["K_0"], count_tau,
        )

    return run


def test_matches_tau_weighted_regression(inputs, tau_weighted_regression):
    seed = jr.PRNGKey(3)
    Ab, Q = resample_ar_params(seed, **inputs)
    Ab_ref, Q_ref = tau_weighted_regression(seed, inputs)
    assert Ab.dtype == jnp.float64
    assert Ab.shape == (NUM_STATES, LATENT_DIM, LATENT_DIM * NLAGS + 1)
    np.testing.assert_allclose(Ab, Ab_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Q, Q_ref, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_tau_of_one_matches_the_gaussian_step(inputs, dtype):
    """With every tau equal to one the robust step draws exactly what the
    Gaussian step draws, in float64 from the sums and in float32 with
    refinement."""
    ones = {**inputs, "tau": jnp.ones_like(inputs["tau"])}
    if dtype == jnp.float32:
        ones = as_float32(ones)
    with jax.enable_x64(dtype == jnp.float64):
        Ab, Q = resample_ar_params(jr.PRNGKey(3), **ones)
        Ab_ref, Q_ref = arhmm.resample_ar_params(jr.PRNGKey(3), **ones)
    assert Ab.dtype == dtype
    np.testing.assert_array_equal(Ab, Ab_ref)
    np.testing.assert_array_equal(Q, Q_ref)


def test_degrees_of_freedom_count_frames_not_tau(inputs, tau_weighted_regression):
    """With every tau equal to 4 the sums are 4 times the unweighted ones and
    the sum of a state's tau is 4 times its frame count. The draw is the one
    whose degrees of freedom advance by the frame count."""
    fours = {**inputs, "tau": jnp.full_like(inputs["tau"], 4.0)}
    seed = jr.PRNGKey(3)
    Ab, Q = resample_ar_params(seed, **fours)
    Ab_frames, Q_frames = tau_weighted_regression(seed, fours)
    Ab_tau, Q_tau = tau_weighted_regression(seed, fours, count_tau=True)
    np.testing.assert_allclose(Ab, Ab_frames, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Q, Q_frames, rtol=1e-10, atol=1e-14)
    assert not np.allclose(Q, Q_tau, rtol=1e-3)


def test_holds_no_state_by_frame_array(inputs):
    """XLA's compile-time temp memory is below half an array of shape
    (num_states, frames) in float64."""
    jitted = resample_ar_params.__wrapped__  # inside the NaN-check decorator
    compiled = jitted.lower(jr.PRNGKey(0), **inputs).compile()
    temp = compiled.memory_analysis().temp_size_in_bytes
    one_array = NUM_STATES * N_SEGMENTS * (T - NLAGS) * 8
    assert temp < 0.5 * one_array, f"temp {temp / one_array:.2f} arrays"


def interpolated_state_inputs():
    """The float32 inputs of ``tests/test_ar_params.py``'s
    ``interpolated_state_inputs`` with tau drawn from Gamma(4, 1/4) (mean 1,
    SD 0.5). Four 3,000-frame segments of x that an AR model predicts almost
    exactly: smooth sums of slow sinusoids of amplitude 30 with noise of SD
    0.003. State 0 takes six of every seven frames and state 1 the rest, so
    the residual sum of state 0 is far below the resolution of the float32
    sums of x x^T it would be computed from as a difference."""
    latent_dim, nlags, n_seg, t = 6, 3, 4, 3000
    rng = np.random.default_rng(2)
    frames = np.arange(t)
    x = np.zeros((n_seg, t, latent_dim))
    for s in range(n_seg):
        for d in range(latent_dim):
            w = rng.uniform(0.03, 0.1)
            phase = rng.uniform(0, 2 * np.pi)
            x[s, :, d] = 30 * np.sin(w * frames + phase) + 15 * np.sin(2.3 * w * frames + 1.0)
    x += 0.003 * rng.standard_normal(x.shape)
    z = np.zeros((n_seg, t - nlags), int)
    z[:, ::7] = 1
    tau = rng.gamma(4.0, 0.25, size=(n_seg, t - nlags))
    hypparams = init_hyperparams(
        {"num_states": 2},
        {"latent_dim": latent_dim, "nlags": nlags, "S_0_scale": 0.01, "K_0_scale": 10.0},
    )["ar_hypparams"]
    f32 = jnp.float32
    return {
        "x": jnp.asarray(x, f32),
        "mask": jnp.ones((n_seg, t), f32),
        "z": jnp.asarray(z, jnp.int32),
        "tau": jnp.asarray(tau, f32),
        "nlags": nlags,
        "num_states": 2,
        "nu_0": hypparams["nu_0"],
        **{k: jnp.asarray(hypparams[k], f32) for k in ("S_0", "M_0", "K_0")},
    }


def test_float32_draw_is_finite_when_the_residual_is_below_the_sums_resolution():
    """The inverse-Wishart scale of state 0 that 0.3.12 formed from its
    float32 sums is indefinite on these inputs, and the draw is finite."""
    i = interpolated_state_inputs()
    with jax.enable_x64(False):
        x_in, x_out, masks = frames_and_weights(
            i["x"], i["mask"], i["z"], i["tau"], 2, i["nlags"]
        )
        stats = jax.jit(einsum_statistics)(x_in, x_out, masks[0])
        _, _, S_n = posterior(*stats, i["S_0"], i["M_0"], i["K_0"])
        Ab, Q = resample_ar_params(jr.PRNGKey(0), **i)
    assert S_n.dtype == jnp.float32
    assert np.linalg.eigvalsh(np.asarray(S_n, np.float64)).min() < 0
    assert Ab.dtype == jnp.float32
    assert np.isfinite(Ab).all() and np.isfinite(Q).all()


def test_float32_reports_the_refinement_passes_of_each_state():
    """In float32 every state takes between 1 and 30 passes over its frames
    and the draw is that of ``resample_ar_params``; in float64 no state
    takes any."""
    inputs = interpolated_state_inputs()
    with jax.enable_x64(False):
        Ab, Q, passes = resample_ar_params_with_passes(jr.PRNGKey(0), **inputs)
        Ab_alone, Q_alone = resample_ar_params(jr.PRNGKey(0), **inputs)
    assert passes.shape == (2,)
    assert ((passes >= 1) & (passes <= 30)).all()
    np.testing.assert_array_equal(Ab, Ab_alone)
    np.testing.assert_array_equal(Q, Q_alone)

    as64 = {k: jnp.asarray(v, jnp.float64) if k in FLOAT_INPUTS else v
            for k, v in inputs.items()}
    _, _, passes64 = resample_ar_params_with_passes(jr.PRNGKey(0), **as64)
    np.testing.assert_array_equal(passes64, 0)
