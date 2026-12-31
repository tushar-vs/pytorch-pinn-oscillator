"""Analytical benchmark and physical parameters for a 1-DOF damped oscillator."""

from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class OscillatorConfig:
    omega0: float = 4.0 * np.pi   # Undamped natural frequency (rad/s)
    zeta: float = 0.08            # Damping ratio (underdamped: 0 < zeta < 1)
    u0: float = 1.0               # Initial displacement u(0)
    v0: float = 0.0               # Initial velocity u'(0)
    t_max: float = 1.5            # Time horizon (seconds)


def exact_solution_np(t: np.ndarray, cfg: OscillatorConfig) -> np.ndarray:
    """Closed-form solution for an underdamped harmonic oscillator."""
    wd = cfg.omega0 * np.sqrt(1.0 - cfg.zeta ** 2)
    decay = np.exp(-cfg.zeta * cfg.omega0 * t)
    a = cfg.u0
    b = (cfg.v0 + cfg.zeta * cfg.omega0 * cfg.u0) / wd
    return decay * (a * np.cos(wd * t) + b * np.sin(wd * t))


def exact_solution_torch(t: torch.Tensor, cfg: OscillatorConfig) -> torch.Tensor:
    """Torch tensor version of the closed-form solution for L2 error tracking."""
    wd = cfg.omega0 * np.sqrt(1.0 - cfg.zeta ** 2)
    decay = torch.exp(-cfg.zeta * cfg.omega0 * t)
    a = cfg.u0
    b = (cfg.v0 + cfg.zeta * cfg.omega0 * cfg.u0) / wd
    return decay * (a * torch.cos(wd * t) + b * torch.sin(wd * t))
