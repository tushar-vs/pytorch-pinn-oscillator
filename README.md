# PyTorch PINN: Damped Harmonic Oscillator

A pure-PyTorch Physics-Informed Neural Network (PINN) solving the second-order linear dynamical system of an underdamped harmonic oscillator **without any labeled trajectory training data**.

## Governing Differential Equation

$$\frac{d^2 u}{dt^2} + 2\zeta\omega_0 \frac{du}{dt} + \omega_0^2 u = 0, \quad t \in [0, T]$$

Subject to initial conditions:
- $u(0) = 1.0$
- $u'(0) = 0.0$

## Architecture & Approach

- **Network:** 4-layer `Tanh` MLP with Xavier initialization (`Tanh` provides smooth, non-vanishing second derivatives required for second-order PDE/ODE residuals).
- **Automatic Differentiation:** Computes exact $\dot{u}(t)$ and $\ddot{u}(t)$ via `torch.autograd.grad` across 300 collocation points.
- **Validation:** Evaluates relative $L_2$ error against the closed-form analytical solution.

## Repository Files

- `physics.py` — Oscillator parameters and closed-form analytical benchmark.
- `model.py` — `OscillatorPINN` network and composite IC + ODE residual loss.
- `train.py` — Adam + CosineAnnealingLR trainer and validation plot exporter.
- `requirements.txt` — Minimal PyTorch, NumPy, and Matplotlib stack.
  

## Composite Physics Loss

$$\mathcal{L}(\theta) = w_{\text{IC}}\Big[(u_\theta(0) - u_0)^2 + (u'_\theta(0) - v_0)^2\Big] + w_{\text{phys}} \frac{1}{N_c} \sum_{i=1}^{N_c} \Big(\ddot{u}_\theta(t_i) + 2\zeta\omega_0 \dot{u}_\theta(t_i) + \omega_0^2 u_\theta(t_i)\Big)^2$$

## Quick Start

```bash
pip install -r requirements.txt
python train.py --epochs 8000 --colloc 300 --lr 1e-3
