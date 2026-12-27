"""Transition-aware context encoder, conditional control flow and dynamics predictor."""

import torch
from torch import nn
from torch.nn import functional as F

from . import ks1d

CONTEXT_DIM = 16
WIDTH = 96
EULER_STEPS = 8


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.depthwise = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, groups=width)
        self.mix = nn.Linear(width, width)

    def forward(self, x):
        h = self.depthwise(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.mix(F.silu(h))


class FourierBlock(nn.Module):
    """A residual spectral and pointwise convolution, optionally conditioned by FiLM."""

    def __init__(self, modes, conditioned=False, width=32):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.rand(width, width, modes, dtype=torch.cfloat) / width**2)
        self.pointwise = nn.Conv1d(width, width, 1)
        self.film = nn.Linear(CONTEXT_DIM, 2 * width) if conditioned else None

    def forward(self, x, context=None):
        spectrum = torch.fft.rfft(x)[..., : self.modes]
        mixed = torch.einsum("bik,iok->bok", spectrum, self.weight)
        h = F.gelu(torch.fft.irfft(mixed, n=x.size(-1)) + self.pointwise(x))
        if self.film is not None:
            scale, shift = self.film(context).chunk(2, -1)
            h = (1 + scale[..., None]) * h + shift[..., None]
        return x + h


def mean_max(x, dim):
    return torch.cat((x.mean(dim), x.amax(dim)), dim=-1)


class TACE(nn.Module):
    """Encode ordered transitions, then pool across the unordered set of trajectories."""

    def __init__(self, spatial):
        super().__init__()
        self.spatial = spatial
        width = 32 if spatial else WIDTH
        if spatial:
            self.lift = nn.Conv1d(6, width, 1)
            self.blocks = nn.Sequential(FourierBlock(8), FourierBlock(8))
        else:
            self.register_buffer("mean", torch.zeros(5))
            self.register_buffer("std", torch.ones(5))
            self.phi = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.temporal = nn.Sequential(TemporalBlock(width, 1), TemporalBlock(width, 2))
        self.rho = nn.Sequential(
            nn.Linear(4 * width, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, CONTEXT_DIM),
            nn.LayerNorm(CONTEXT_DIM, elementwise_affine=False),
        )

    def transitions(self, states, actions, mask, basis):
        previous = states[:, :, :-1] * mask
        delta = states.diff(dim=2) * mask
        if not self.spatial:
            return torch.cat((previous, actions, delta), -1)
        # The actuator field is known even where state measurements are masked.
        steps = actions.shape[2]
        phase = torch.arange(steps, device=states.device, dtype=states.dtype) / steps
        phase = phase.view(1, 1, steps, 1).expand_as(previous)
        return torch.stack(
            (previous, actions @ basis, delta, mask.expand_as(previous), phase.sin(), phase.cos()), -2
        )

    def forward(self, features):
        batch, count, steps = features.shape[:3]
        if self.spatial:
            x = self.blocks(self.lift(features.flatten(0, 2))).mean(-1)
        else:
            x = self.phi((features - self.mean) / self.std)
        x = self.temporal(x.reshape(batch * count, steps, -1))
        x = mean_max(x, 1).reshape(batch, count, -1)
        return self.rho(mean_max(x, 1))


class TemporalConv(nn.Conv1d):
    """Three-tap convolution with a vectorized CUDA inference path for dilated kernels."""

    def forward(self, x):
        d = self.dilation[0]
        if self.training or not x.is_cuda or d == 1:
            return super().forward(x)
        # Gather the three taps in Conv1d weight order and apply them to all candidates at once.
        windows = F.pad(x, (d, d)).unfold(-1, 2 * d + 1, 1)[..., ::d]
        y = F.linear(windows.transpose(1, 2).flatten(2), self.weight.flatten(1), self.bias)
        return y.transpose(1, 2).contiguous()


class ControlBlock(nn.Module):
    def __init__(self, dilation, conditioned=True):
        super().__init__()
        self.conv1 = TemporalConv(WIDTH, WIDTH, 3, padding=dilation, dilation=dilation)
        self.conv2 = TemporalConv(WIDTH, WIDTH, 3, padding=dilation, dilation=dilation)
        if conditioned:
            self.norm = nn.GroupNorm(1, WIDTH)
            self.film = nn.Linear(WIDTH, 2 * WIDTH)

    def forward(self, x, condition=None):
        h = self.conv1(x)
        if condition is not None:
            scale, shift = self.film(condition).chunk(2, -1)
            h = self.norm(h * (1 + scale[..., None]) + shift[..., None])
        return F.silu(x + self.conv2(F.silu(h)))


class ControlFlow(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.bound = task.BOUND
        self.in_proj = nn.Conv1d(task.CONTROL_DIM, WIDTH, 1)
        self.temporal_pos = nn.Parameter(torch.empty(1, task.HORIZON, WIDTH))
        nn.init.normal_(self.temporal_pos, std=0.02)
        self.base_cond = nn.Linear(task.STATE_DIM + 1, WIDTH)
        self.probe_proj = nn.Linear(CONTEXT_DIM, WIDTH, bias=False)
        self.backbone = nn.ModuleList(ControlBlock(d) for d in (1, 2, 4, 8))
        self.control_temporal = nn.Sequential(ControlBlock(1, False), ControlBlock(2, False))
        self.control_head = nn.Linear(WIDTH, task.CONTROL_DIM)

    def forward(self, u, alpha, initial, context):
        condition = self.base_cond(torch.cat((initial, alpha[:, None]), -1)) + self.probe_proj(context)
        h = self.in_proj(u.transpose(1, 2)) + self.temporal_pos.transpose(1, 2)
        for block in self.backbone:
            h = block(h, condition)
        return self.control_head(self.control_temporal(h).transpose(1, 2))

    def loss(self, actions, initial, context, noise, alpha):
        a = alpha[:, None, None]
        velocity = self((1 - a) * noise + a * actions, alpha, initial, context)
        return (velocity - (actions - noise)).square().mean((1, 2))

    def sample(self, initial, context, noise):
        u = noise
        for step in range(EULER_STEPS):
            alpha = u.new_full((len(u),), step / EULER_STEPS)
            u = u + self(u, alpha, initial, context) / EULER_STEPS
        return u.clamp(-self.bound, self.bound)


class Dynamics(nn.Module):
    """Kinematic pendulum model or residual 1D Fourier neural operator."""

    def __init__(self, task):
        super().__init__()
        self.dt = task.DT
        self.spatial = task is ks1d
        if self.spatial:
            self.lift = nn.Conv1d(5, 32, 1)
            self.blocks = nn.ModuleList(FourierBlock(12, conditioned=True) for _ in range(4))
            self.head = nn.Sequential(nn.Conv1d(32, 32, 1), nn.GELU(), nn.Conv1d(32, 1, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        else:
            self.network = nn.Sequential(
                nn.Linear(6 + CONTEXT_DIM, 128),
                nn.SiLU(),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, 1),
            )
            nn.init.normal_(self.network[-1].weight, std=0.01)
            nn.init.zeros_(self.network[-1].bias)

    def forward(self, state, u, context, time, mask, basis):
        phase = time.reshape(-1, 1)
        if self.spatial:
            channels = torch.stack(
                (
                    state * mask,
                    u @ basis,
                    mask.expand_as(state),
                    phase.sin().expand_as(state),
                    phase.cos().expand_as(state),
                ),
                1,
            )
            h = self.lift(channels)
            for block in self.blocks:
                h = block(h, context)
            return (state + self.dt * self.head(h).squeeze(1)) * mask
        theta, omega = state.split(1, -1)
        features = torch.cat(
            (theta.sin(), theta.cos(), omega, u, phase.sin(), phase.cos(), context), -1
        )
        acc = self.network(features)
        return torch.cat((theta + self.dt * omega + 0.5 * self.dt**2 * acc, omega + self.dt * acc), -1)

    def rollout(self, initial, actions, context, mask, basis):
        state, future = initial, []
        for t in range(actions.shape[1]):
            time = initial.new_full((len(initial),), t * self.dt)
            state = self(state, actions[:, t], context, time, mask, basis)
            future.append(state)
        return torch.stack(future, dim=1)

    def loss(self, states, actions, context, mask, basis):
        """Eq. 23 combines teacher forcing and recursive predictions on multiple horizons."""
        batch, steps = actions.shape[:2]
        target = states[:, 1:]
        time = torch.arange(steps, device=states.device, dtype=states.dtype) * self.dt
        one = self(
            states[:, :-1].flatten(0, 1),
            actions.flatten(0, 1),
            context.repeat_interleave(steps, 0),
            time.repeat(batch),
            mask,
            basis,
        ).reshape_as(target)
        recursive = self.rollout(states[:, 0], actions, context, mask, basis)
        scale = target.square().mean(1, keepdim=True)
        if self.spatial:
            scale = scale / mask.sum()
        scale = scale.sqrt().clamp_min(0.1)

        def errors(prediction):
            loss = F.smooth_l1_loss(prediction / scale, target / scale, reduction="none")
            return (loss * mask).sum(-1) / mask.sum()

        multi = errors(recursive)
        horizons = [multi[:, :h].mean() for h in (5, 10, 20, 40) if h <= steps]
        return errors(one).mean() + 0.5 * torch.stack(horizons).mean()


class OMFM(nn.Module):
    def __init__(self, task, partial=False):
        super().__init__()
        mask = torch.ones(task.STATE_DIM)
        if partial:
            mask[32:96] = 0
        basis = torch.tensor(ks1d.basis(), dtype=torch.float32) if task is ks1d else None
        self.register_buffer("mask", mask, persistent=False)
        self.register_buffer("basis", basis, persistent=False)
        self.encoder = TACE(task is ks1d)
        self.flow = ControlFlow(task)
        self.predictor = Dynamics(task)

    def encode(self, states, actions, calibrate=False):
        features = self.encoder.transitions(states, actions, self.mask, self.basis)
        if calibrate and not self.encoder.spatial:
            # Freeze input statistics from the first observed context, never from targets.
            std, mean = torch.std_mean(features.flatten(0, 2).double(), dim=0)
            self.encoder.mean.copy_(mean)
            self.encoder.std.copy_(std.clamp_min(1e-6))
        return self.encoder(features)
