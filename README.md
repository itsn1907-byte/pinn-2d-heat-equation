# Physics-Informed Neural Network for the 2D Heat Equation

Research internship project (April – June 2026) at the **Indian Institute of Science Education and Research (IISER) Thiruvananthapuram**, under the supervision of **Dr. Sudarshan Kumar K**.

A neural network is trained to approximate the temperature field u(x, y, t) of the two-dimensional heat equation. Instead of learning from labelled data, the network is trained on a loss built from the physics itself: the PDE residual, the initial condition and the boundary conditions. The PINN result is checked against a finite-difference (Crank–Nicolson) reference solution.

## Problem

$$
\frac{\partial u}{\partial t} = \kappa \left( \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} \right),
\qquad (x, y) \in [-1, 1]^2,\; t \in [0, 0.3],\; \kappa = 0.1
$$

- **Initial condition:** Gaussian pulse, u(x, y, 0) = exp(−(x/0.1)² − (y/0.1)²)
- **Boundary conditions:** periodic in both x and y

## Method

- **Network** (`net_2d.py`): fully connected, input (x, y, t) → output u; 6 hidden layers of width 32 with **Softplus** activations, used as a smooth alternative to standard activations so that second derivatives in the residual are well behaved.
- **Physics** (`model_2d.py`): the PDE residual u_t − κ(u_xx + u_yy) is computed with PyTorch **automatic differentiation**.
- **Loss** (`train_2d.py`):
  `loss = 1.0 · MSE(PDE residual) + 50 · MSE(initial condition) + 5 · MSE(periodic boundary)`
  with 20,000 interior, 5,000 initial and 2,000 boundary points resampled every epoch, optimised with Adam (lr = 1e-4).
- **Reference solution** (`numerical_solve_2d.py`): Crank–Nicolson finite-difference scheme with a periodic sparse Laplacian, solved with SciPy. A fine grid serves as the reference; coarser grids give the FDM error-vs-time curve.

## Files

| File | Purpose |
| --- | --- |
| `net_2d.py` | Softplus MLP used as the PINN |
| `model_2d.py` | Heat-equation residual and Gaussian initial condition |
| `model_test_2d.py` | Copy of `model_2d.py` used for test runs |
| `train_2d.py` | Trains the PINN, records MSE against the FDM reference over wall-clock time, and plots heatmap, convergence and 3D surface |
| `numerical_solve_2d.py` | Crank–Nicolson FDM solver, convergence study and FDM heatmap |
| `compare_fdm_pinn.py` | Plots PINN vs FDM error against wall-clock time on one log-log chart |
| `pinn_2d_test_result.py` | Test pipeline: trains/evaluates the PINN with relative L2 error, writes everything to `./test_result` |
| `fdm_2d_test_result.py` | Test FDM convergence run using relative L2 error, writes to `./test_result` |
| `learn_nn.py` | Early 1D heat-equation PINN experiment (learning notes; incomplete, does not run as is) |
| `plots.py` | Plotting helpers from an earlier TensorFlow-based experiment |

## Running

```bash
pip install -r requirements.txt
```

1. Generate the FDM reference (writes `./result_2d/txyu_NUMERICAL_2d.csv`):
   ```bash
   python numerical_solve_2d.py
   ```
2. Train the PINN. On the first run there is no saved model yet, so set `is_load=False` in `PINN_train` (or call `PINN_train(is_load=False)`):
   ```bash
   python train_2d.py
   ```
3. Compare PINN and FDM. `compare_fdm_pinn.py` reads `./result_2d/convergence_2d_2k_mse.csv`; rename or copy the `convergence_2d.csv` from your training run to that name, or edit the path in the script:
   ```bash
   python compare_fdm_pinn.py
   ```

Outputs (CSV files, trained model `PINN.pth`, figures) are written to `./result_2d/` and `./test_result/`, which are not tracked in git.

## Requirements

Python 3.9+, PyTorch, NumPy, SciPy, pandas, Matplotlib. `plots.py` additionally needs TensorFlow.

## Acknowledgements

This project was inspired by and builds on [**PINN-examples**](https://github.com/GuangdaJi/PINN-examples) by [Guangda Ji](https://github.com/GuangdaJi), in particular its [`continuous_time_solver-heat_transfer`](https://github.com/GuangdaJi/PINN-examples/tree/master/continuous_time_solver-heat_transfer) example. The structure of `net_2d.py`, `model_2d.py`, `train_2d.py` and `numerical_solve_2d.py` follows that example's `net.py`, `model.py`, `train.py` and `numerical_solve.py`. This repository extends it to the two-dimensional heat equation with periodic boundaries in x and y, Softplus activations, and an error-vs-wall-clock comparison between the PINN and the finite-difference solver.
