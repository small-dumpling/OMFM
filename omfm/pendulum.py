"""Damped, forced pendulum and trajectory collection, Appendix C.1."""

import math

import numpy as np
import torch

NAME = "pendulum"
HORIZON, STATE_DIM, CONTROL_DIM = 40, 2, 1
DT, SUBSTEPS, UPDATES = 0.1, 10, 1
BOUND = 2.0
OOD = "mixture_std_1.25"


def parameters(rng, ood):
    """A clipped Gaussian mixture on the support in Eq. 52."""
    centers = [
        [0.35, 0.25, 0.30, 0.15],
        [-0.35, 0.30, 0.20, 0.30],
        [0.25, -0.30, 0.35, -0.15],
        [-0.25, -0.20, -0.30, 0.30],
    ]
    k = rng.choice(4, p=[0.35, 0.25, 0.20, 0.20])
    center = np.asarray(centers[k])
    z = rng.multivariate_normal(center, 0.04 * np.eye(4))
    if ood:
        z = center + 1.25 * (z - center)
    return np.array([1, 0.15, 1, 0.20]) + np.array([0.25, 0.10, 0.25, 0.15]) * z.clip(-1, 1)


def initial_states(draw, key, count):
    rng = draw(key)
    return np.column_stack((rng.uniform(-1.5, 1.5, count), rng.uniform(-1, 1, count)))


def _smooth(rng, amplitude, knots=9):
    values = rng.uniform(-amplitude, amplitude, knots)
    return np.interp(np.linspace(0, knots - 1, HORIZON), np.arange(knots), values)


def random_control(rng, bound=BOUND):
    return _smooth(rng, bound, 10)[:, None]


def objective(future, controls, mask=None):
    """Eq. 54 uses s[1:H+1] and u[-1] = 0."""
    theta, omega = future.unbind(-1)
    u = controls.squeeze(-1)
    du = torch.diff(u, dim=-1, prepend=torch.zeros_like(u[..., :1]))
    return (theta.square() + 0.1 * omega.square() + 0.01 * u.square() + 0.002 * du.square()).mean(-1)


def simulate(initial, controls, params, device, gains=None):
    """Hold each input fixed for ten double-precision RK4 substeps (Eq. 51)."""
    # NumPy batches the small two-state systems without one GPU launch per operation.
    theta, omega = np.asarray(initial, dtype=np.float64).T
    frequency, damping, gain, amplitude = np.asarray(params, dtype=np.float64).T
    stiffness = frequency**2
    u = np.array(controls, dtype=np.float64, copy=True)
    states = np.empty((len(initial), HORIZON + 1, 2), dtype=np.float64)
    states[:, 0] = initial
    dt = DT / SUBSTEPS
    for t in range(HORIZON):
        if gains is not None:
            u[:, t, 0] = np.clip(u[:, t, 0] - gains[:, 0] * theta - gains[:, 1] * omega, -BOUND, BOUND)
        torque = gain * u[:, t, 0]

        def acceleration(x, v, time, torque=torque):
            return -stiffness * np.sin(x) - damping * v + torque + amplitude * math.sin(time)

        for r in range(SUBSTEPS):
            time = (t * SUBSTEPS + r) * dt
            a1 = acceleration(theta, omega, time)
            v2 = omega + 0.5 * dt * a1
            a2 = acceleration(theta + 0.5 * dt * omega, v2, time + 0.5 * dt)
            v3 = omega + 0.5 * dt * a2
            a3 = acceleration(theta + 0.5 * dt * v2, v3, time + 0.5 * dt)
            v4 = omega + dt * a3
            a4 = acceleration(theta + dt * v3, v4, time + dt)
            theta = theta + (dt / 6) * (omega + 2 * v2 + 2 * v3 + v4)
            omega = omega + (dt / 6) * (a1 + 2 * a2 + 2 * a3 + a4)
        states[:, t + 1, 0], states[:, t + 1, 1] = theta, omega
    return torch.from_numpy(states), torch.from_numpy(u)


def _open_loop(rng, kind, amp):
    t = np.arange(HORIZON)
    if kind == 0:
        return _smooth(rng, amp, 10)
    if kind == 1:
        n = rng.integers(6, 12)
        cuts = np.sort(rng.choice(t[1:], n - 1, replace=False))
        x = np.repeat(rng.uniform(-amp, amp, n), np.diff(np.r_[0, cuts, HORIZON]))
        return 0.5 * x + 0.25 * np.r_[x[0], x[:-1]] + 0.25 * np.r_[x[1:], x[-1]]
    if kind == 2:
        rho = rng.uniform(0.80, 0.98)
        x = np.r_[0.0, rng.normal(0, amp / 3, HORIZON - 1)]
        for i in range(1, HORIZON):
            x[i] += rho * x[i - 1]
        return x * (amp / np.max(np.abs(x)))
    if kind == 3:
        return _smooth(rng, amp, 5)
    if kind == 4:
        return amp * np.sin(rng.uniform(0.08, 0.7) * t + rng.uniform(0, 2 * np.pi))
    if kind == 5:
        f0, f1 = rng.uniform(0.02, 0.10), rng.uniform(0.30, 0.9)
        phase = f0 * t + 0.5 * (f1 - f0) / (HORIZON - 1) * t**2
        return amp * np.sin(2 * np.pi * phase + rng.uniform(0, 2 * np.pi))
    if kind == 6:
        x = np.zeros(HORIZON)
        for _ in range(rng.integers(3, 6)):
            start, width = rng.integers(HORIZON), rng.integers(2, 8)
            sign = 1 if rng.random() < 0.5 else -1
            x[start : start + width] += sign * rng.uniform(0.5, 1.0) * amp
        return x
    return amp * (
        np.sin(0.25 * t + rng.uniform(0, 2 * np.pi)) + 0.5 * np.sin(0.6 * t + rng.uniform(0, 2 * np.pi))
    )


def proposals(draw, ic):
    """PD, perturbed PD, smooth and oscillatory open-loop proposals."""
    gains = np.zeros((64, 2))
    residual = np.zeros((64, HORIZON, 1))
    for i in range(64):
        rng = draw("query_candidate", ic * 256 + i)
        kind = i % 32
        if kind < 24:
            gains[i] = np.exp(rng.uniform(np.log([0.25, 0.10]), np.log([10.0, 6.0])))
            if kind >= 16:
                residual[i, :, 0] = _smooth(rng, rng.uniform(0.1, 0.8) * BOUND)
        else:
            residual[i, :, 0] = _open_loop(rng, kind - 24, rng.uniform(0.35, 1.9))
    return residual.clip(-BOUND, BOUND), gains


def refine(draw, ic, pool, actions, costs):
    """Four local perturbations of each of the eight best control laws."""
    centers = np.argsort(costs)[:8].repeat(4)
    residual, gains = (array[centers].copy() for array in pool)
    for j, idx in enumerate(centers):
        rng = draw("query_candidate", ic * 256 + 64 + j)
        if idx % 32 < 24:
            gains[j] *= np.exp(rng.normal(0, 0.15, 2))
            if idx % 32 >= 16:
                residual[j] *= np.exp(rng.normal(0, 0.25))
        else:
            residual[j, :, 0] += _smooth(rng, rng.uniform(0.15, 0.7), 7)
    gains[centers % 32 < 24] = gains[centers % 32 < 24].clip([0.25, 0.1], [10.0, 6.0])
    return residual.clip(-BOUND, BOUND), gains
