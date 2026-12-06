"""The log-space HMM filter raises entries to the floor only within float64's
range.

dynamax's float64 filter raises unnormalized filtered probabilities below
1e-15 to 1e-15 but leaves zeros at zero, and an entry below float64's
smallest positive value (log 2**-1074, about -744.44, on IEEE backends) is
zero. The log-space filter, which float32 fits use, raises an entry that is
zero only as a float32 probability to the floor, and leaves an entry below
float64's range unraised and unnormalized, so that it stays below that range
as float64's zero stays zero, unless every entry at that time step is below
it.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from dynamax.hidden_markov_model.inference import hmm_filter

from jax_moseq.utils.distributions import _hmm_log_filter, sample_hmm_stateseq

LOG_T = jnp.log(jnp.array([[0.9, 0.1], [0.1, 0.9]], dtype=jnp.float32))


def filtered_second_state(relative_log_likelihood):
    """Log filtered probability of state 1 at frame 0, where its log
    likelihood is ``relative_log_likelihood`` below state 0's; the initial
    distribution is uniform, so its unnormalized log probability is that
    plus log(1/2)."""
    log_likelihoods = jnp.array(
        [[0.0, relative_log_likelihood], [0.0, 0.0]], dtype=jnp.float32
    )
    _, log_filtered = _hmm_log_filter(LOG_T, log_likelihoods)
    return float(log_filtered[0, 1])


def test_entry_within_float64_range_is_raised_to_the_floor():
    # log(1/2) - 740 = -740.69: zero as a float32 probability, 1e-15 in float64
    floor = jnp.log(jnp.float32(1e-15)) - jnp.log(jnp.float32(0.5) + 1e-15)
    assert abs(filtered_second_state(-740.0) - float(floor)) < 1e-4


def test_entry_below_float64_range_keeps_its_unnormalized_value():
    # log(1/2) - 746 = -746.69: zero in float64
    assert abs(filtered_second_state(-746.0) - (-746.0 + np.log(0.5))) < 1e-3


def test_entry_far_below_float64_range_stays_finite():
    assert abs(filtered_second_state(-5000.0) - (-5000.0 + np.log(0.5))) < 1e-2


def lifted_by_normalization():
    """State 1 cannot return to state 0. Frame 1 favors state 1, reached
    from state 0 through a 1e-10 transition, with state 0 750 nats down:
    state 0's unnormalized log probability, -750, is below float64's range,
    and the frame's normalizer is about log(1e-10). Frame 2 favors state 0
    by 40 nats, which only state 0 itself can reach."""
    pi = np.array([[1 - 1e-10, 1e-10], [0.0, 1.0]])
    lls = np.array([[0.0, -2000.0], [-750.0, 0.0], [0.0, -40.0]])
    return pi, lls


def test_normalization_does_not_lift_an_entry_back_into_float64_range():
    """Normalizing frame 1 by about 1e-10 would put state 0 at about e^-727,
    inside float64's range, and frame 2 would raise it to the floor; float64
    holds it at zero, and so does the log-space filter, in float32 (draws)
    and in float64 (filtered probabilities equal dynamax's)."""
    pi, lls = lifted_by_normalization()
    num_timesteps = lls.shape[0]
    with jax.enable_x64(False):
        pi32, lls32 = jnp.asarray(pi, jnp.float32), jnp.asarray(lls, jnp.float32)
        _, log_filtered = _hmm_log_filter(jnp.log(pi32), lls32)
        assert float(log_filtered[2, 0]) < -744
        mask = jnp.ones(num_timesteps, jnp.float32)
        keys = jr.split(jr.PRNGKey(0), 200)
        z = jax.vmap(lambda key: sample_hmm_stateseq(key, pi32, lls32, mask)[1])(keys)
        np.testing.assert_array_equal(np.asarray(z)[:, 1:], 1)
    with jax.enable_x64(True):
        _, log_filtered = _hmm_log_filter(jnp.log(jnp.asarray(pi)), jnp.asarray(lls))
        expected = hmm_filter(jnp.ones(2) / 2, jnp.asarray(pi), jnp.asarray(lls)).filtered_probs
        np.testing.assert_allclose(jnp.exp(log_filtered), expected, atol=1e-12)
