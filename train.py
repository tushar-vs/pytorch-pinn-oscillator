"""Train the PINN purely from physics (zero labeled trajectory data) and validate."""

import argparse
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import OscillatorPINN, compute_pinn_loss
from physics import OscillatorConfig, exact_solution_np, exact_solution_torch


def train_pinn(epochs: int = 8000, n_colloc: int = 300, lr: float = 1e-3, save_plot: str = "pinn_validation.png"):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OscillatorConfig()

    model = OscillatorPINN(hidden_dim=64, num_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    t_colloc = torch.linspace(0.0, cfg.t_max, n_colloc, device=device).view(-1, 1).requires_grad_(True)
    t_eval = torch.linspace(0.0, cfg.t_max, 500, device=device).view(-1, 1)
    u_true_eval = exact_solution_torch(t_eval, cfg)

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss, ic_val, phys_val = compute_pinn_loss(model, t_colloc, cfg)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 1000 == 0 or epoch == 1:
            with torch.no_grad():
                u_pred = model(t_eval)
                rel_l2 = torch.norm(u_pred - u_true_eval) / torch.norm(u_true_eval)
            print(
                f"Epoch {epoch:5d} | Total: {loss.item():.3e} | "
                f"IC: {ic_val:.3e} | Physics: {phys_val:.3e} | Rel L2: {rel_l2.item():.4f}"
            )

    # Generate comparison plot
    t_np = np.linspace(0.0, cfg.t_max, 500)
    u_exact = exact_solution_np(t_np, cfg)
    with torch.no_grad():
        u_pinn = model(t_eval).cpu().numpy().flatten()

    plt.figure(figsize=(8, 4.5), dpi=150)
    plt.plot(t_np, u_exact, label="Exact Analytical Solution", linewidth=2.2, color="#1f2937")
    plt.plot(t_np, u_pinn, "--", label="PyTorch PINN Prediction", linewidth=2.0, color="#2563eb")
    plt.xlabel("Time t (s)")
    plt.ylabel("Displacement u(t)")
    plt.title(f"Damped Harmonic Oscillator PINN (zeta={cfg.zeta}, w0={cfg.omega0:.2f} rad/s)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_plot)
    print(f"Saved validation plot to {save_plot}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a PyTorch PINN for a damped harmonic oscillator.")
    parser.add_argument("--epochs", type=int, default=8000)
    parser.add_argument("--colloc", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_pinn(epochs=args.epochs, n_colloc=args.colloc, lr=args.lr)
