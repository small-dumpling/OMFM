"""KS1D dissipation on [0, 2π), Appendix C.3."""

import numpy as np
import torch

NAME = "ks1d_dissipation"
HORIZON, STATE_DIM, CONTROL_DIM = 20, 128, 32
DT, SUBSTEPS, UPDATES = 0.025, 250, 3
BOUND = 2.0
OOD = "kappa_loguniform_0.12_0.15_0.45_0.50"


def basis():
    x = np.arange(STATE_DIM) * 2 * np.pi / STATE_DIM
    centers = np.arange(CONTROL_DIM) * 2 * np.pi / CONTROL_DIM
    distance = np.angle(np.exp(1j * (centers[:, None] - x)))
    return np.exp(-0.5 * (distance / (np.pi / 32)) ** 2)


def parameters(rng, ood):
    lo, hi = {0: (0.15, 0.45), -1: (0.12, 0.15), 1: (0.45, 0.50)}[ood]
    kappa = np.exp(rng.uniform(np.log(lo), np.log(hi)))
    if ood > 0:
        kappa = max(np.nextafter(lo, hi), kappa)
    elif ood < 0:
        kappa = min(np.nextafter(hi, lo), kappa)
    return np.array([kappa])


def initial_states(draw, key, count):
    x = np.arange(STATE_DIM) * 2 * np.pi / STATE_DIM
    fields = []
    for i in range(count):
        rng = draw(key, i)
        w = sum(rng.normal(0, m**-2) * np.sin(m * x + rng.uniform(0, 2 * np.pi)) for m in range(1, 7))
        w -= w.mean()
        fields.append(w / np.sqrt(np.mean(w**2)))
    return np.stack(fields)


def random_control(rng, bound=BOUND):
    z = rng.normal(size=(HORIZON, CONTROL_DIM)) * np.sqrt(1 - 0.8**2)
    for t in range(1, HORIZON):
        z[t] += 0.8 * z[t - 1]
    return bound * np.tanh(z)


def objective(future, controls, mask=None):
    """Eq. 62 on the full terminal field, Eq. 63 for masked prediction only."""
    terminal = future[..., -1, :].square()
    if mask is None:
        return terminal.mean(-1)
    return (terminal * mask).sum(-1) / mask.sum()


def _coefficients(kappa, k):
    """ETDRK4 coefficients by a 16-point complex contour quadrature."""
    dt = DT / SUBSTEPS
    z = dt * (k.square() - kappa * k.pow(4))
    angles = (torch.arange(16, dtype=k.dtype, device=k.device) + 0.5) * np.pi / 16
    r = z[..., None] + torch.exp(1j * angles)
    exp_r = r.exp()
    q = ((torch.exp(r / 2) - 1) / r).mean(-1).real
    f1 = ((-4 - r + exp_r * (4 - 3 * r + r**2)) / r**3).mean(-1).real
    f2 = ((2 + r + exp_r * (r - 2)) / r**3).mean(-1).real
    f3 = ((-4 - 3 * r - r**2 + exp_r * (4 - r)) / r**3).mean(-1).real
    return z.exp(), (z / 2).exp(), dt * q, dt * f1, 2 * dt * f2, dt * f3


def simulate(initial, controls, params, device, gains=None):
    """Batched double-precision ETDRK4. Feedback gains are used only to collect data."""

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    x, u, kappa = tensor(initial), tensor(controls).clone(), tensor(params)
    actuators = tensor(basis())
    if gains is not None:
        feedback = tensor(gains).reshape(-1, 1) / (actuators.square().sum(1) + 1e-12)
    # Only modes 0..42 survive two-thirds dealiasing. The other half is conjugate.
    modes = STATE_DIM // 3 + 1
    k = torch.arange(modes, device=device, dtype=x.dtype)
    e, half, q, f1, f2, f3 = _coefficients(kappa, k)
    derivative = -0.5j * k

    def spectral(y):
        return torch.fft.rfft(y)[..., :modes].contiguous()

    def field(v):
        return torch.fft.irfft(v, n=STATE_DIM)

    def nonlinear(v, forcing):
        # -w w_x = -0.5 ∂x(w²) on the dealiased grid.
        return derivative * spectral(field(v).square()) + forcing

    def advance(v, forcing, count):
        for _ in range(count):
            n = nonlinear(v, forcing)
            a = half * v + q * n
            na = nonlinear(a, forcing)
            b = half * v + q * na
            nb = nonlinear(b, forcing)
            c = half * a + q * (2 * nb - n)
            v = e * v + f1 * n + f2 * (na + nb) + f3 * nonlinear(c, forcing)
        return v

    v = spectral(x)
    # Capture repeated substeps once per batch. The forcing changes every interval.
    if x.is_cuda:
        block = 10
        forcing = torch.zeros_like(v)
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            advance(v, forcing, 1)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            v.copy_(advance(v, forcing, block))

    states = [x]
    for t in range(HORIZON):
        if gains is not None:
            u[:, t] = (u[:, t] - feedback * (x @ actuators.T)).clamp(-BOUND, BOUND)
        force = spectral(u[:, t] @ actuators)
        if x.is_cuda:
            forcing.copy_(force)
            for _ in range(SUBSTEPS // block):
                graph.replay()
        else:
            v = advance(v, force, SUBSTEPS)
        x = field(v)
        states.append(x)
    return torch.stack(states, 1), u


def proposals(draw, ic):
    """24 projected feedback and open-loop controls per initial field."""
    gains = np.array(
        [
            0,
            0.25,
            0.5,
            0.75,
            1,
            1.5,
            2,
            3,
            0.5,
            1,
            2,
            3,
            1,
            1.5,
            2,
            2.5,
            3,
            0.75,
            1.25,
            1.75,
            0,
            0,
            0,
            0,
        ]
    )
    residual = np.zeros((len(gains), HORIZON, CONTROL_DIM))
    t = np.linspace(0, 1, HORIZON)[:, None]
    for i in range(12, 24):
        rng = draw("base_proposal", ic * 32 + i)
        if i <= 20:
            residual[i] = random_control(rng, BOUND if i == 20 else 0.15 * BOUND)
        elif i == 21:
            idx = rng.choice(CONTROL_DIM, size=8, replace=False)
            residual[i][:, idx] = (
                BOUND
                * rng.uniform(0.2, 0.8, 8)
                * np.sin(2 * np.pi * t * rng.uniform(0.3, 1, 8) + rng.uniform(0, 6.28, 8))
            )
        elif i == 22:
            knots = rng.uniform(-BOUND, BOUND, (4, CONTROL_DIM))
            residual[i] = np.stack([np.interp(t[:, 0] * 3, np.arange(4), y) for y in knots.T], 1)
        else:
            residual[i][:, rng.choice(CONTROL_DIM, size=4, replace=False)] = 0.6 * BOUND
    return residual, gains


def refine(draw, ic, pool, actions, costs):
    """Two local perturbations of each of the four best executed controls."""
    result = []
    for j, idx in enumerate(np.argsort(costs, kind="stable")[:4].repeat(2)):
        rng = draw("local_refinement", ic * 8 + j)
        delta = random_control(rng, 0.12 * BOUND)
        result.append(np.clip(actions[idx] * rng.uniform(0.9, 1.1) + delta, -BOUND, BOUND))
    return np.stack(result), None
