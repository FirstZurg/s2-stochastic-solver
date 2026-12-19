import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def rk4_step(f, y, t, dt):
    k1 = f(y, t)
    k2 = f(y + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(y + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(y + dt * k3, t + dt)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def stratonovich_midpoint_s2(n, omega_det, dW, dt, n_iter=12):
    """Implicit Stratonovich midpoint step preserving |n| = 1 to machine precision."""
    n_next = n.copy()
    for _ in range(n_iter):
        m = 0.5 * (n + n_next)
        vec = omega_det(m) * dt + dW
        # Exact Cayley transform for (I - 0.5 [vec]_x) n_next = (I + 0.5 [vec]_x) n
        rhs = n + 0.5 * np.cross(vec, n)
        v2 = np.dot(vec, vec)
        n_next = (rhs + 0.5 * np.cross(vec, rhs) + 0.25 * np.dot(vec, rhs) * vec) / (1.0 + 0.25 * v2)
    return n_next


def benchmark_relaxation_and_berry():
    T1, T2 = 10.0, 4.0
    r0 = np.array([1.0, 0.0, 0.0])

    def rhs_transverse(r, _t):
        return np.array([-r[0] / T2, -r[1] / T2, -r[2] / T1])

    dt = 1e-3
    n_steps = int(round(T2 / dt))
    r = r0.copy()
    for k in range(n_steps):
        r = rk4_step(rhs_transverse, r, k * dt, dt)
    err_trans = abs(r[0] - np.exp(-1.0))

    r = np.array([1.0, 0.0, 0.0])

    def rhs_iso(r_vec, _t):
        return -r_vec / T2

    for k in range(n_steps):
        r = rk4_step(rhs_iso, r, k * dt, dt)
    err_iso = abs(r[0] - np.exp(-1.0))

    berry_errs = {}
    for deg in (60.0, 90.0):
        theta = np.deg2rad(deg)
        n_phi = 4000
        dphi = 2.0 * np.pi / n_phi
        phi_num = sum(0.5 * (1.0 - np.cos(theta)) * dphi for _ in range(n_phi))
        phi_exact = np.pi * (1.0 - np.cos(theta))
        berry_errs[deg] = (phi_num, phi_exact, abs(phi_num - phi_exact))

    return err_trans, err_iso, berry_errs


def switching_time_integral(j, alpha_G=0.015, f_k=3.5e9, delta_theta0=0.08):
    omega_k = 2.0 * np.pi * f_k
    u0 = -np.cos(delta_theta0)
    val, _ = quad(
        lambda u: 1.0 / ((j + u) * (1.0 - u * u)),
        u0,
        0.0,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    return val / (alpha_G * omega_k)


def switching_time_j1_asymptotic(alpha_G=0.015, f_k=3.5e9, delta_theta0=0.08):
    omega_k = 2.0 * np.pi * f_k
    eps = 1.0 - np.cos(delta_theta0)
    bracket = 0.5 / eps - 0.25 * np.log(eps) + 0.25 * np.log(2.0 - eps) - 0.5
    return bracket / (alpha_G * omega_k)


def find_1_over_e(t_arr, c_arr):
    target = np.exp(-1.0)
    below = np.where(c_arr <= target)[0]
    if len(below) == 0:
        return np.nan
    idx = below[0]
    if idx == 0:
        return float(t_arr[0])
    t0, t1 = t_arr[idx - 1], t_arr[idx]
    c0, c1 = c_arr[idx - 1], c_arr[idx]
    return float(t0 + (target - c0) * (t1 - t0) / (c1 - c0))


def simulate_nv_coherence(n_traj=600, seed=42):
    rng = np.random.default_rng(seed)
    gamma_e = 2.0 * np.pi * 28.024e9
    sigma_B = 2.8e-6
    tau_c = 25e-6
    dt = 50e-9
    t_grid = np.arange(0.0, 40e-6 + 0.5 * dt, dt)
    n_steps = len(t_grid)

    decay_ou = np.exp(-dt / tau_c)
    std_ou = sigma_B * np.sqrt(1.0 - decay_ou ** 2)

    dB = np.empty((n_traj, n_steps))
    dB[:, 0] = rng.normal(0.0, sigma_B, size=n_traj)
    for k in range(1, n_steps):
        dB[:, k] = decay_ou * dB[:, k - 1] + rng.normal(0.0, std_ou, size=n_traj)
    domega = gamma_e * dB

    phi_ramsey = np.cumsum(domega, axis=1) * dt
    coh_ramsey = np.mean(np.cos(phi_ramsey), axis=0)

    echo_indices = np.arange(0, n_steps, 2)
    t_echo = t_grid[echo_indices]
    coh_echo = np.empty(len(echo_indices))
    for idx_pos, k_end in enumerate(echo_indices):
        if k_end == 0:
            coh_echo[idx_pos] = 1.0
        else:
            k_mid = k_end // 2
            phi_e = (
                np.sum(domega[:, :k_mid], axis=1)
                - np.sum(domega[:, k_mid:k_end], axis=1)
            ) * dt
            coh_echo[idx_pos] = np.mean(np.cos(phi_e))

    return find_1_over_e(t_grid, coh_ramsey), find_1_over_e(t_echo, coh_echo)


def simulate_sttmram_switching(j_values, n_traj=2000, seed=123):
    """Perpendicular sLLGS with correlator 2 * sigma_th^2 * omega_k * delta_ij * delta(t - t')."""
    rng = np.random.default_rng(seed)
    omega_k = 2.0 * np.pi * 3.5e9
    alpha_G = 0.015
    sigma_th = 0.045
    tau_p = 6e-9
    dt = 5e-12
    n_steps = int(round(tau_p / dt))
    ez = np.array([0.0, 0.0, 1.0])
    noise_std = sigma_th * np.sqrt(2.0 * omega_k * dt)

    results = {}
    max_norm_drift = 0.0
    for j in j_values:
        a_J = omega_k * j
        switched = 0
        for _ in range(n_traj):
            theta0 = abs(rng.normal(0.0, 0.08))
            phi0 = rng.uniform(0.0, 2.0 * np.pi)
            n = np.array([
                np.sin(theta0) * np.cos(phi0),
                np.sin(theta0) * np.sin(phi0),
                -np.cos(theta0),
            ])

            def omega_det(m):
                nz = m[2]
                return (-omega_k * nz) * ez - alpha_G * (a_J + omega_k * nz) * np.cross(ez, m)

            for _step in range(n_steps):
                dW = rng.normal(0.0, noise_std, size=3)
                n = stratonovich_midpoint_s2(n, omega_det, dW, dt, n_iter=4)
            drift = abs(np.linalg.norm(n) - 1.0)
            if drift > max_norm_drift:
                max_norm_drift = drift
            if n[2] > 0.0:
                switched += 1
        results[j] = switched / n_traj
    return results, max_norm_drift

if __name__ == "__main__":
    err_t, err_iso, berry = benchmark_relaxation_and_berry()
    print(f"RK4 transverse error at t=T2: {err_t:.2e}")
    print(f"RK4 isotropic error at t=T2:  {err_iso:.2e}")
    for deg, (num, exact, err) in berry.items():
        print(f"Berry phase ({deg:.0f} deg): num={num:.10f}, exact={exact:.10f}, err={err:.2e}")

    t_sw_1 = switching_time_integral(1.0)
    t_sw_1_asym = switching_time_j1_asymptotic()
    j_6ns = brentq(lambda j: switching_time_integral(j) - 6e-9, 1.05, 10.0)
    print(f"t_sw(j=1) integral = {t_sw_1 * 1e6:.4f} us, asymptotic = {t_sw_1_asym * 1e6:.4f} us")
    print(f"Deterministic j for 6 ns switching: j = {j_6ns:.3f}")

    t2_star, t2_echo = simulate_nv_coherence(n_traj=600)
    print(f"NV Ramsey T2* = {t2_star * 1e6:.2f} us, Hahn echo T2 = {t2_echo * 1e6:.2f} us")

    p_sw, drift = simulate_sttmram_switching([0.6, 1.0, 1.2, 1.8], n_traj=400)
    print("STT-MRAM P_sw:", {k: f"{100.0 * v:.1f}%" for k, v in p_sw.items()})
    print(f"Max |n(tau_p)| - 1 drift (no renormalization): {drift:.2e}")
