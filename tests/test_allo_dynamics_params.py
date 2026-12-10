"""Heading and centroid dynamics parameters of the location-aware model.

Each syllable's mean and variance of the heading change and of the centroid
step are drawn from their normal-inverse-gamma posterior (prior mean 0):
the variance from InvGamma(alpha_post, beta_post) and, given it, the mean
from N(mu_post, variance / lambda_post). The tests check

- that the drawn means, standardized with sqrt(variance / lambda_post),
  are standard normal and independent of the drawn variance, and that the
  variances follow the inverse-gamma posterior, for the Gibbs step and for
  the initialization from the prior;
- that the variance and the mean are drawn with different keys, in the
  Gibbs step, the initialization and the simulation of new data;
- that the Gibbs step, which sums each state's statistics a chunk of frames
  at a time, draws what a dense computation over a (states, frames) mask
  draws with the same keys, and that its compiled memory holds no
  (states, frames) array.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from jax_moseq.models import allo_dynamics  # noqa: E402
from jax_moseq.models.allo_dynamics import gibbs as allo_gibbs  # noqa: E402
from jax_moseq.models.allo_dynamics import generate as allo_generate  # noqa: E402

NUM_DRAWS = 20000
HYPPARAMS = {
    "alpha0_h": 3.0, "beta0_h": 0.2, "lambda0_h": 2.0,
    "alpha0_v": 4.0, "beta0_v": 0.5, "lambda0_v": 3.0,
}


def few_frames_per_state():
    """Two segments of 13 frames in three states with a handful of frames
    each, so that the posterior's spread is wide enough to measure. The
    second segment's last three frames are masked."""
    rng = np.random.default_rng(3)
    n, t, num_states = 2, 13, 3
    h = 0.4 * rng.standard_normal((n, t)).cumsum(1)
    v = rng.standard_normal((n, t, 2)).cumsum(1)
    z = rng.integers(0, num_states, (n, t - 1))
    mask = np.ones((n, t))
    mask[1, -3:] = 0
    return dict(h=jnp.asarray(h), v=jnp.asarray(v), z=jnp.asarray(z), mask=jnp.asarray(mask)), num_states


def posterior_parameters(h, v, z, mask, num_states):
    """Each state's normal-inverse-gamma posterior of the heading change and
    of the centroid step, written out with numpy from the frames each state
    labels: mu_post, lambda_post, alpha_post, beta_post."""
    dh, dv = map(np.asarray, allo_gibbs.compute_delta_heading_centroid(h, v))
    w = np.asarray(mask)[:, 1:] > 0
    z = np.asarray(z)
    out = {"h": [], "v": []}
    for k in range(num_states):
        sel = w & (z == k)
        n = sel.sum()
        x, y = dh[sel], dv[sel]
        lam_h, lam_v = HYPPARAMS["lambda0_h"], HYPPARAMS["lambda0_v"]
        xbar = (x.sum() + 1e-6) / (n + 1e-6)
        ybar = (y.sum(0) + 1e-6) / (n + 1e-6)
        out["h"].append((
            n * xbar / (lam_h + n), lam_h + n, HYPPARAMS["alpha0_h"] + n / 2,
            HYPPARAMS["beta0_h"] + 0.5 * ((x - xbar) ** 2).sum() + n * lam_h * xbar**2 / (2 * (lam_h + n)),
        ))
        out["v"].append((
            n * ybar / (lam_v + n), lam_v + n, HYPPARAMS["alpha0_v"] + n,
            HYPPARAMS["beta0_v"] + 0.5 * ((y - ybar) ** 2).sum() + n * lam_v * (ybar**2).sum() / (2 * (lam_v + n)),
        ))
    return out


def check_normal_inverse_gamma(means, variances, mu, lam, alpha, beta):
    """The variances follow InvGamma(alpha, beta), and the means,
    standardized with sqrt(variance / lam), are standard normal and
    uncorrelated with the log variance. With 20,000 draws, the KS bounds are
    about 2.4 times the 95% critical value, and the moment bounds 5
    standard errors."""
    num = len(variances)
    ks_bound = 3 / np.sqrt(num)
    assert stats.kstest(variances, stats.invgamma(alpha, scale=beta).cdf).statistic < ks_bound
    standardized = ((means - mu) / np.sqrt(variances / lam)[:, None]).ravel()
    assert stats.kstest(standardized, stats.norm.cdf).statistic < ks_bound
    assert abs(standardized.std() - 1) < 5 / np.sqrt(2 * len(standardized))
    for column in ((means - mu) / np.sqrt(variances / lam)[:, None]).T:
        assert abs(np.corrcoef(column, np.log(variances))[0, 1]) < 5 / np.sqrt(num)


def test_gibbs_step_draws_from_the_normal_inverse_gamma_posterior():
    """resample_allocentric_dynamics_params, drawn with 20,000 keys. Fails
    with the mean's spread at variance / lambda_post instead of
    sqrt(variance / lambda_post): the standardized means then have a
    standard deviation far below 1."""
    data, num_states = few_frames_per_state()
    draw = jax.jit(lambda seed: allo_dynamics.resample_allocentric_dynamics_params(
        seed, **data, **HYPPARAMS, num_states=num_states))
    delta_h, sigmasq_h, delta_v, sigmasq_v = map(
        np.asarray, jax.vmap(draw)(jr.split(jr.PRNGKey(0), NUM_DRAWS)))
    posterior = posterior_parameters(**data, num_states=num_states)
    for k in range(num_states):
        mu, lam, alpha, beta = posterior["h"][k]
        check_normal_inverse_gamma(delta_h[:, k, None], sigmasq_h[:, k], mu, lam, alpha, beta)
        mu, lam, alpha, beta = posterior["v"][k]
        check_normal_inverse_gamma(delta_v[:, k], sigmasq_v[:, k], mu, lam, alpha, beta)


def test_initialization_draws_from_the_normal_inverse_gamma_prior():
    """init_allocentric_dynamics_params with 20,000 states, each drawn from
    the prior with mean 0."""
    delta_h, sigmasq_h, delta_v, sigmasq_v = map(
        np.asarray,
        allo_dynamics.init_allocentric_dynamics_params(
            jr.PRNGKey(1), num_states=NUM_DRAWS, **HYPPARAMS),
    )
    check_normal_inverse_gamma(
        delta_h[:, None], sigmasq_h, 0.0,
        HYPPARAMS["lambda0_h"], HYPPARAMS["alpha0_h"], HYPPARAMS["beta0_h"])
    check_normal_inverse_gamma(
        delta_v, sigmasq_v, 0.0,
        HYPPARAMS["lambda0_v"], HYPPARAMS["alpha0_v"], HYPPARAMS["beta0_v"])


@pytest.fixture
def recorded_keys(monkeypatch):
    """The keys passed to the inverse-gamma and normal draws of the
    allocentric dynamics modules, by draw, in call order."""
    calls = []
    inv_gamma, normal, choice = allo_gibbs.sample_inv_gamma, jr.normal, jr.choice

    def record(name, fn):
        def wrapped(seed, *args, **kwargs):
            calls.append((name, np.asarray(jr.key_data(seed) if jnp.issubdtype(seed.dtype, jax.dtypes.prng_key) else seed)))
            return fn(seed, *args, **kwargs)
        return wrapped

    monkeypatch.setattr(allo_gibbs, "sample_inv_gamma", record("inv_gamma", inv_gamma))
    monkeypatch.setattr(jr, "normal", record("normal", normal))
    monkeypatch.setattr(jr, "choice", record("choice", choice))
    return calls


def assert_distinct(calls, seed):
    keys = [tuple(key.ravel()) for _, key in calls]
    assert len(set(keys)) == len(keys), [name for name, _ in calls]
    assert tuple(np.asarray(seed).ravel()) not in keys


@pytest.mark.parametrize("which", ["heading", "centroid"])
def test_variance_and_mean_draws_use_different_keys(recorded_keys, which):
    """One state's draw, run eagerly so the keys are concrete."""
    data, _ = few_frames_per_state()
    dh, dv = allo_gibbs.compute_delta_heading_centroid(data["h"], data["v"])
    mask = data["mask"][:, 1:].reshape(-1)
    seed = jr.PRNGKey(4)
    if which == "heading":
        allo_gibbs.resample_heading_dynamics(
            seed, mask, dh.reshape(-1), HYPPARAMS["alpha0_h"], HYPPARAMS["beta0_h"], HYPPARAMS["lambda0_h"])
    else:
        allo_gibbs.resample_centroid_dynamics(
            seed, mask, dv.reshape(-1, 2), HYPPARAMS["alpha0_v"], HYPPARAMS["beta0_v"], HYPPARAMS["lambda0_v"])
    assert [name for name, _ in recorded_keys] == ["inv_gamma", "normal"]
    assert_distinct(recorded_keys, seed)


def test_normal_inverse_gamma_draw_uses_different_keys(recorded_keys):
    """The draw the Gibbs step and the initialization make for each state
    (the initialization's own use of it is checked below)."""
    seed = jr.PRNGKey(5)
    allo_gibbs.sample_normal_inverse_gamma(seed, 0.0, 2.0, 3.0, 0.2)
    assert [name for name, _ in recorded_keys] == ["inv_gamma", "normal"]
    assert_distinct(recorded_keys, seed)


def test_initialization_uses_the_normal_inverse_gamma_draw(monkeypatch):
    """init_allocentric_dynamics_params draws every state's heading and
    centroid parameters with sample_normal_inverse_gamma."""
    from jax_moseq.models.allo_dynamics import initialize

    calls = []
    original = initialize.sample_normal_inverse_gamma

    def spy(*args, **kwargs):
        calls.append(kwargs.get("shape", ()))
        return original(*args, **kwargs)

    monkeypatch.setattr(initialize, "sample_normal_inverse_gamma", spy)
    initialize.init_allocentric_dynamics_params(jr.PRNGKey(0), num_states=4, **HYPPARAMS)
    assert calls == [(), (2,)]


def test_simulation_draws_state_heading_and_centroid_with_different_keys(recorded_keys):
    """generate_next_state draws the next state, heading change and centroid
    step with three keys split from its seed."""
    seed = jr.PRNGKey(6)
    num_states = 3
    allo_generate.generate_next_state(
        seed, 0, jnp.zeros(1), jnp.zeros((1, 2)),
        jnp.zeros(num_states), jnp.ones(num_states), jnp.zeros((num_states, 2)), jnp.ones(num_states),
        jnp.full((num_states, num_states), 1 / num_states),
    )
    assert [name for name, _ in recorded_keys] == ["choice", "normal", "normal"]
    assert_distinct(recorded_keys, seed)


def long_segments(dtype):
    """Three segments of 9,001 frames, longer than FRAMES_PER_CHUNK (4,096),
    so each segment is summed in three chunks; six states, one of them
    unused; the last 500 frames of the second segment masked; headings
    that wrap around pi."""
    rng = np.random.default_rng(7)
    n, t, num_states = 3, 9001, 6
    z = rng.integers(0, num_states - 1, (n, t - 1))
    h = np.pi - 0.2 + 0.05 * rng.standard_normal((n, t)).cumsum(1)
    v = 50 + 0.5 * rng.standard_normal((n, t, 2)).cumsum(1)
    mask = np.ones((n, t))
    mask[1, -500:] = 0
    data = dict(h=h, v=v, z=z, mask=mask)
    return {k: jnp.asarray(x, jnp.int32 if k == "z" else dtype) for k, x in data.items()}, num_states


def dense_params(seed, mask, v, h, z, num_states, **hypparams):
    """The step as jax-moseq 0.3.14 computed it, over a (states, frames)
    mask, with the per-state draws of resample_heading_dynamics and
    resample_centroid_dynamics."""
    dh, dv = allo_gibbs.compute_delta_heading_centroid(h, v[..., :2])
    dh, dv = dh.reshape(-1), dv.reshape(-1, 2)
    masks = mask[..., 1:].reshape(1, -1) * jnp.eye(num_states, dtype=dh.dtype)[:, z.reshape(-1)]
    seeds_h = jr.split(jr.split(seed)[0], num_states)
    seeds_v = jr.split(jr.split(seed)[1], num_states)
    h_args = [hypparams[k] for k in ("alpha0_h", "beta0_h", "lambda0_h")]
    v_args = [hypparams[k] for k in ("alpha0_v", "beta0_v", "lambda0_v")]
    in_axes = (0, 0, None, None, None, None)
    delta_h, sigmasq_h = jax.vmap(allo_gibbs.resample_heading_dynamics, in_axes)(seeds_h, masks, dh, *h_args)
    delta_v, sigmasq_v = jax.vmap(allo_gibbs.resample_centroid_dynamics, in_axes)(seeds_v, masks, dv, *v_args)
    return delta_h, sigmasq_h, delta_v, sigmasq_v


def dense_stats(mask, v, h, z, num_states):
    """Each state's count, means and summed squared deviations, with numpy
    in float64."""
    dh, dv = map(np.asarray, allo_gibbs.compute_delta_heading_centroid(
        jnp.asarray(h, jnp.float64), jnp.asarray(v, jnp.float64)))
    w, z = np.asarray(mask, np.float64)[:, 1:], np.asarray(z)
    out = []
    for k in range(num_states):
        wk = w * (z == k)
        n = wk.sum()
        mh = ((wk * dh).sum() + 1e-6) / (n + 1e-6)
        mv = ((wk[..., None] * dv).sum((0, 1)) + 1e-6) / (n + 1e-6)
        out.append((n, mh, mv, (wk * (dh - mh) ** 2).sum(), (wk[..., None] * (dv - mv) ** 2).sum()))
    return [np.array(x) for x in zip(*out)]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_chunked_stats_equal_the_dense_sums(dtype):
    """Counts exactly; means and squared deviations to float64 rounding in
    float64 and to 2e-5 of their scale in float32."""
    with jax.enable_x64(dtype == "float64"):
        data, num_states = long_segments(dtype)
        stats_ = allo_gibbs.allocentric_dynamics_stats(**data, num_states=num_states)
        assert all(x.dtype == dtype for x in stats_)
        stats_ = [np.asarray(x, np.float64) for x in stats_]
    expected = dense_stats(**data, num_states=num_states)
    assert expected[0][-1] == 0 and stats_[0][-1] == 0
    np.testing.assert_array_equal(stats_[0], expected[0])
    rtol = 1e-12 if dtype == "float64" else 2e-5
    for ours, theirs in zip(stats_[1:], expected[1:]):
        np.testing.assert_allclose(ours, theirs, rtol=rtol, atol=rtol * np.abs(theirs).max())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_chunked_step_draws_what_the_dense_computation_draws(dtype):
    """Same keys, same parameters: to 1e-12 in float64; in float32 the
    variances to 1e-4 and the means to 1e-3 of their posterior standard
    deviation, from summing in another order."""
    with jax.enable_x64(dtype == "float64"):
        data, num_states = long_segments(dtype)
        seed = jr.PRNGKey(8)
        chunked = allo_dynamics.resample_allocentric_dynamics_params(
            seed, **data, **HYPPARAMS, num_states=num_states)
        dense = jax.jit(dense_params, static_argnames="num_states")(
            seed, **data, num_states=num_states, **HYPPARAMS)
        for ours, theirs in zip(chunked, dense):
            assert ours.dtype == theirs.dtype == dtype
        chunked = [np.asarray(x, np.float64) for x in chunked]
        dense = [np.asarray(x, np.float64) for x in dense]
    n = dense_stats(**data, num_states=num_states)[0]
    if dtype == "float64":
        for ours, theirs in zip(chunked, dense):
            np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-15)
        return
    (delta_h, sigmasq_h, delta_v, sigmasq_v), (dh_ref, sh_ref, dv_ref, sv_ref) = chunked, dense
    np.testing.assert_allclose(sigmasq_h, sh_ref, rtol=1e-4)
    np.testing.assert_allclose(sigmasq_v, sv_ref, rtol=1e-4)
    sd_h = np.sqrt(sh_ref / (HYPPARAMS["lambda0_h"] + n))
    sd_v = np.sqrt(sv_ref / (HYPPARAMS["lambda0_v"] + n))
    assert np.abs((delta_h - dh_ref) / sd_h).max() < 1e-3
    assert np.abs((delta_v - dv_ref) / sd_v[:, None]).max() < 1e-3


def test_step_holds_no_states_by_frames_array():
    """XLA's memory analysis of the step at 50 states and 40 segments of
    2,000 frames, in float32: its temporaries are less than a tenth of one
    (states, frames) array. The dense computation's are several."""
    rng = np.random.default_rng(9)
    n, t, num_states = 40, 2000, 50
    with jax.enable_x64(False):
        data = dict(
            mask=jnp.ones((n, t), jnp.float32),
            v=jnp.asarray(rng.standard_normal((n, t, 2)), jnp.float32),
            h=jnp.asarray(rng.standard_normal((n, t)), jnp.float32),
            z=jnp.asarray(rng.integers(0, num_states, (n, t - 1)), jnp.int32),
        )
        one_array = num_states * n * t * 4

        def temporaries(fn):
            compiled = jax.jit(fn).lower(jr.PRNGKey(0), data).compile()
            return compiled.memory_analysis().temp_size_in_bytes

        chunked = temporaries(lambda seed, d: allo_dynamics.resample_allocentric_dynamics_params(
            seed, **d, **HYPPARAMS, num_states=num_states))
        dense = temporaries(lambda seed, d: dense_params(seed, **d, num_states=num_states, **HYPPARAMS))
    assert chunked < 0.1 * one_array
    assert dense > one_array
