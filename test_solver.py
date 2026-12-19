import numpy as np
import pytest
from scipy.optimize import brentq

from s2_stochastic_solver import (
    benchmark_relaxation_and_berry,
    simulate_nv_coherence,
    simulate_sttmram_switching,
    stratonovich_midpoint_s2,
    switching_time_integral,
    switching_time_j1_asymptotic,
)


def test_rk4_relaxation_precision():
    err_trans, err_iso, _ = benchmark_relaxation_and_berry()
    assert err_trans < 1e-13
    assert err_iso < 1e-13


@pytest.mark.parametrize("deg", [60.0, 90.0])
def test_berry_phase_contour(deg):
    _, _, berry = benchmark_relaxation_and_berry()
    _, _, err = berry[deg]
    assert err < 1e-12


def test_switching_time_threshold_and_inversion():
    t_num = switching_time_integral(1.0)
    t_asym = switching_time_j1_asymptotic()
    assert np.isclose(t_num * 1e6, 0.4773, atol=1e-3)
    assert np.isclose(t_num, t_asym, rtol=1e-3)

    j_6ns = brentq(lambda j: switching_time_integral(j) - 6e-9, 1.05, 10.0)
    assert np.isclose(j_6ns, 2.448, atol=1e-2)


def test_cayley_midpoint_preserves_norm_without_renormalization():
    rng = np.random.default_rng(0)
    n = np.array([0.3, -0.4, np.sqrt(1.0 - 0.25)])
    ez = np.array([0.0, 0.0, 1.0])

    def omega_det(m):
        return -2.0 * m[2] * ez - 0.05 * np.cross(ez, m)

    for _ in range(500):
        dW = rng.normal(0.0, 0.05, size=3)
        n = stratonovich_midpoint_s2(n, omega_det, dW, 1e-3, n_iter=6)
    assert abs(np.linalg.norm(n) - 1.0) < 1e-13


def test_nv_echo_extends_coherence():
    t2_star, t2_echo = simulate_nv_coherence(n_traj=200, seed=42)
    assert t2_echo > 2.5 * t2_star


def test_sttmram_switching_monotonic():
    p_sw, drift = simulate_sttmram_switching([0.6, 1.8], n_traj=120, seed=123)
    assert p_sw[1.8] > p_sw[0.6]
    assert drift < 1e-12
