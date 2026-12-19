---
title: 's2-stochastic-solver: A norm-preserving Python kernel for stochastic spin dynamics on S²'
tags:
  - Python
  - quantum sensing
  - NV centers
  - STT-MRAM
  - stochastic differential equations
  - Stratonovich integration
authors:
  - name: Evgeniy A. Tarasenko
    orcid: 0009-0003-1776-236X
    affiliation: 1
affiliations:
  - name: Independent Researcher, Chita 672042, Russia
    index: 1
date: 19 December 2026
bibliography: paper.bib
---

# Summary

`s2-stochastic-solver` is a lightweight Python package for simulating deterministic and stochastic spin dynamics across two applied device domains: nitrogen-vacancy (NV) center quantum magnetometry in diamond [@Barry2020] and perpendicular-anisotropy spin-transfer-torque magnetoresistive random-access memory (STT-MRAM) [@Slonczewski1996]. It separates dissipative relaxation inside the Bloch ball $\mathbb{B}^3$ (integrated via fourth-order Runge--Kutta, RK4) from norm-preserving Stratonovich stochastic evolution strictly on the unit two-sphere $S^2$ (integrated via an implicit midpoint Cayley transform). Across full stochastic ensembles without post-step vector renormalization, the maximum unit-norm drift satisfies $|\|\mathbf{n}(\tau_p)\| - 1| = 1.39 \times 10^{-14}$.

# Statement of Need

Device-level prototyping in NV magnetometry and nanomagnetic memory typically relies on separate simulation stacks and ad hoc vector renormalization after each time step to suppress radial numerical drift on $S^2$. `s2-stochastic-solver` provides a single, self-contained, analytically verified reference script (`s2_stochastic_solver.py`) suited for rapid parameter sweeps of dynamical decoupling sequences and nanosecond write-current margins.

# Mathematical Formulation and Verification

For ensemble relaxation inside $\mathbb{B}^3$, the Bloch equation with longitudinal ($T_1$) and transverse ($T_2$) damping is integrated with RK4. For pure-dephasing and macrospin trajectories constrained to $S^2$ ($\|\mathbf{n}(t)\| = 1$), the Stratonovich equation
$$d\mathbf{n} = [\boldsymbol{\Omega}_{\mathrm{det}}(\mathbf{n}) \times \mathbf{n}]\,dt + d\mathbf{W}(t) \times \mathbf{n}$$
is advanced from $\mathbf{n}_k$ to $\mathbf{n}_{k+1}$ using the midpoint $\mathbf{m} = \frac{1}{2}(\mathbf{n}_k + \mathbf{n}_{k+1})$ and an exact Cayley update for $(\mathbf{I} - \frac{1}{2}[\mathbf{v}]_\times)\mathbf{n}_{k+1} = (\mathbf{I} + \frac{1}{2}[\mathbf{v}]_\times)\mathbf{n}_k$, where $\mathbf{v} = \boldsymbol{\Omega}_{\mathrm{det}}(\mathbf{m})\,\Delta t + \Delta\mathbf{W}$. Because the Cayley map is strictly orthogonal for every vector $\mathbf{v} \in \mathbb{R}^3$, unit length is preserved to floating-point precision without renormalization.

For a perpendicular-anisotropy STT-MRAM free layer ($\omega_k / (2\pi) = 3.5~\mathrm{GHz}$, $\alpha_G = 0.015$, thermal noise correlator $\langle \xi_i(t)\xi_j(t') \rangle = 2\sigma_{\mathrm{th}}^2 \omega_k \delta_{ij}\delta(t - t')$ with $\sigma_{\mathrm{th}} = 0.045$, corresponding to $\Delta = \alpha_G / (2\sigma_{\mathrm{th}}^2) \approx 3.70$), the deterministic polar projection $u = n_z$ obeys $\dot{u} = \alpha_G \omega_k (j + u)(1 - u^2)$ with $j = I / I_{c0}$. Integrating from $u_0 = -\cos(\delta\theta_0)$ ($\delta\theta_0 = 0.08~\mathrm{rad}$) to the equator $u = 0$ yields the exact deterministic switching time $t_{\mathrm{sw}}(j)$.

| Benchmark | Numerical value | Analytical reference | Absolute error |
| :--- | :--- | :--- | :--- |
| RK4 transverse relaxation ($t = T_2$) | $e^{-1} + \delta$ | $e^{-1}$ | $1.05 \times 10^{-15}$ |
| RK4 isotropic depolarization ($t = T_1 = T_2$) | $e^{-1} + \delta$ | $e^{-1}$ | $1.05 \times 10^{-15}$ |
| Berry geometric phase [@Berry1984] ($\theta = 60^\circ$) | $1.5707963268$ | $\pi / 2$ | $7.97 \times 10^{-14}$ |
| Berry geometric phase [@Berry1984] ($\theta = 90^\circ$) | $3.1415926536$ | $\pi$ | $1.60 \times 10^{-13}$ |
| Threshold switching time $t_{\mathrm{sw}}(j = 1)$ | $0.4773~\mu\mathrm{s}$ | $0.4773~\mu\mathrm{s}$ (asymptotic) | $< 10^{-4}~\mu\mathrm{s}$ |
| Deterministic drive for $\tau_p = 6~\mathrm{ns}$ | $j = 2.448$ | Integral inversion | — |

# Device Benchmarks

1. **NV-center diamond magnetometer:** Modeling quasi-static $^{13}\mathrm{C}$ nuclear spin-bath noise as an Ornstein--Uhlenbeck process ($\sigma_B = 2.8~\mu\mathrm{T}$, $\tau_c = 25~\mu\mathrm{s}$, $\Delta t = 50~\mathrm{ns}$, $N_{\mathrm{traj}} = 600$) yields a Ramsey free-induction decay time $T_2^* = 2.99~\mu\mathrm{s}$ and a Hahn spin-echo coherence time $T_2 = 10.99~\mu\mathrm{s}$ (ac sensitivity gain $\sqrt{T_2 / T_2^*} \approx 1.92$).
2. **STT-MRAM nanosecond write pulse:** Over $\tau_p = 6~\mathrm{ns}$ ($\Delta t = 5~\mathrm{ps}$, $1200$ steps, initial polar dispersion $\sigma_{\theta_0} = 0.08~\mathrm{rad}$, $N_{\mathrm{traj}} = 400$ per current point), the switching probability increases monotonically across the thermally assisted transition: $P_{\mathrm{sw}}(0.6) = 12.5\%$, $P_{\mathrm{sw}}(1.0) = 39.0\%$, $P_{\mathrm{sw}}(1.2) = 48.5\%$, and $P_{\mathrm{sw}}(1.8) = 86.8\%$, consistent with $t_{\mathrm{sw}}(1) = 0.4773~\mu\mathrm{s} \gg \tau_p$ and the deterministic $6~\mathrm{ns}$ requirement $j = 2.448$.
