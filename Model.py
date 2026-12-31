"""Physics-Informed Neural Network (PINN) with automatic differentiation ODE residuals."""

import torch
import torch.nn as nn
from physics import OscillatorConfig


class OscillatorPINN(nn.Module):
    """Smooth MLP mapping normalized time t -> displacement u(t)."""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 4):
        super().__init__()
        layers = [nn.Linear(1, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t)


def compute_pinn_loss(
    model: OscillatorPINN,
    t_colloc: torch.Tensor,
    cfg: OscillatorConfig,
    w_ic: float = 10.0,
    w_phys: float = 1e-3,
):
    """Compute composite initial-condition + governing ODE residual loss."""
    # Initial conditions at t = 0
    t0 = torch.zeros((1, 1), dtype=t_colloc.dtype, device=t_colloc.device, requires_grad=True)
    u0_pred = model(t0)
    v0_pred = torch.autograd.grad(u0_pred, t0, grad_outputs=torch.ones_like(u0_pred), create_graph=True)[0]

    loss_u0 = (u0_pred - cfg.u0).pow(2).mean()
    loss_v0 = (v0_pred - cfg.v0).pow(2).mean()
    loss_ic = loss_u0 + loss_v0

    # Governing ODE residual across collocation points: u'' + 2*zeta*w0*u' + w0^2*u = 0
    u = model(t_colloc)
    du_dt = torch.autograd.grad(u, t_colloc, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    d2u_dt2 = torch.autograd.grad(du_dt, t_colloc, grad_outputs=torch.ones_like(du_dt), create_graph=True)[0]

    residual = d2u_dt2 + 2.0 * cfg.zeta * cfg.omega0 * du_dt + (cfg.omega0 ** 2) * u
    loss_phys = residual.pow(2).mean()

    total_loss = w_ic * loss_ic + w_phys * loss_phys
    return total_loss, loss_ic.item(), loss_phys.item()
