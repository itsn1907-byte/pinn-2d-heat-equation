from model_2d import EoM, initial_condition
from net_2d import Net
import os
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import time
from mpl_toolkits.mplot3d import Axes3D


# ============================================================
# TEST RUN SETTINGS
# Everything from this file will be saved inside ./test_result
# with the prefix test_2d
# ============================================================

RESULT_DIR = './test_result'
TAG = 'test_2d'
os.makedirs(RESULT_DIR, exist_ok=True)

# Load your already trained normal 2D PINN from here, if it exists
LOAD_MODEL_PATH = './test_result/test_2d_PINN.pth'

# Save all test outputs here
SAVE_MODEL_PATH = f'{RESULT_DIR}/{TAG}_PINN.pth'
CONVERGENCE_PATH = f'{RESULT_DIR}/{TAG}_convergence.csv'
RANDOM_PATH = f'{RESULT_DIR}/{TAG}_txyu_random.csv'
GRID_PATH = f'{RESULT_DIR}/{TAG}_txyu_grid.csv'

HEATMAP_PATH = f'{RESULT_DIR}/{TAG}_heatmap.png'
CONVERGENCE_PLOT_PATH = f'{RESULT_DIR}/{TAG}_convergence_plot.png'
SURFACE_PLOT_PATH = f'{RESULT_DIR}/{TAG}_surface_plot.png'

# Spectral reference test file
SPECTRAL_REFERENCE_PATH = f'{RESULT_DIR}/{TAG}_txyu_SPECTRAL.csv'

# FDM reference fallback file
FDM_REFERENCE_PATH = './result_2d/txyu_NUMERICAL_2d.csv'


def get_reference_path():
    """
    For test:
    1. If spectral reference exists in test_result, use that.
    2. Otherwise use the old FDM reference, so code will not crash.
    """
    if os.path.exists(SPECTRAL_REFERENCE_PATH):
        print("Using spectral reference:", SPECTRAL_REFERENCE_PATH)
        return SPECTRAL_REFERENCE_PATH

    print("Spectral reference not found.")
    print("Using FDM reference instead:", FDM_REFERENCE_PATH)
    return FDM_REFERENCE_PATH


def PINN_train(
    t_start=0.0,
    t_end=0.30,
    x_left=-1.0,
    x_right=1.0,
    y_bottom=-1.0,
    y_top=1.0,
    model_params=(0.1, ),
    is_load=True,

    # TEST RUN: keep 1000 first.
    # If this runs successfully, later change epoch to 10000.
    epoch=5000,

    n_b=2000,
    n_i=5000,
    n_f=20000,
    EoM_panelty=1.0,
    IC_panelty=50.0,
    BC_panelty=5.0,
    lr=0.0001
):

    device = torch.device('cpu')
    min_loss = float('inf')

    if is_load and os.path.exists(LOAD_MODEL_PATH):
        print("Loading trained model from:", LOAD_MODEL_PATH)
        PINN = torch.load(LOAD_MODEL_PATH, map_location=device, weights_only=False)
    else:
        print("Starting new model. Pretrained model not loaded.")
        PINN = Net(3, 1, hidden_layers=6, width=32).to(device)

    optimizer = optim.Adam(PINN.parameters(), lr=lr)

    time_list = []
    l2_list = []

    start_time = time.time()

    for i in range(epoch):
        optimizer.zero_grad()

        # Interior collocation points
        t_f = ((t_start + t_end) / 2 + (t_end - t_start) *
               (torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5)
               ).requires_grad_(True)

        x_f = ((x_left + x_right) / 2 + (x_right - x_left) *
               (torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5)
               ).requires_grad_(True)

        y_f = ((y_bottom + y_top) / 2 + (y_top - y_bottom) *
               (torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5)
               ).requires_grad_(True)

        u_f = PINN(torch.cat([x_f, y_f, t_f], dim=1))
        EoM_ = EoM(u_f, x_f, y_f, t_f, model_params)
        mse_EoM = F.mse_loss(EoM_, torch.zeros_like(EoM_))

        # Periodic boundary condition in x
        t_b = ((t_start + t_end) / 2 + (t_end - t_start) *
               (torch.rand(size=(n_b, 1), dtype=torch.float, device=device) - 0.5)
               ).requires_grad_(True)

        y_b = ((y_bottom + y_top) / 2 + (y_top - y_bottom) *
               (torch.rand(size=(n_b, 1), dtype=torch.float, device=device) - 0.5)
               ).requires_grad_(True)

        x_b_l = (x_left * torch.ones_like(t_b)).requires_grad_(True)
        x_b_r = (x_right * torch.ones_like(t_b)).requires_grad_(True)

        u_x_l = PINN(torch.cat([x_b_l, y_b, t_b], dim=1))
        u_x_r = PINN(torch.cat([x_b_r, y_b, t_b], dim=1))
        mse_BC_x = F.mse_loss(u_x_l, u_x_r)

        # Periodic boundary condition in y
        x_b = ((x_left + x_right) / 2 + (x_right - x_left) *
               (torch.rand(size=(n_b, 1), dtype=torch.float, device=device) - 0.5)
               ).requires_grad_(True)

        y_b_bottom = (y_bottom * torch.ones_like(t_b)).requires_grad_(True)
        y_b_top = (y_top * torch.ones_like(t_b)).requires_grad_(True)

        u_y_bottom = PINN(torch.cat([x_b, y_b_bottom, t_b], dim=1))
        u_y_top = PINN(torch.cat([x_b, y_b_top, t_b], dim=1))
        mse_BC_y = F.mse_loss(u_y_bottom, u_y_top)

        mse_BC = mse_BC_x + mse_BC_y

        # Initial condition
        x_i = ((x_left + x_right) / 2 + (x_right - x_left) *
               (torch.rand(size=(n_i, 1), dtype=torch.float, device=device) - 0.5)
               ).requires_grad_(True)

        y_i = ((y_bottom + y_top) / 2 + (y_top - y_bottom) *
               (torch.rand(size=(n_i, 1), dtype=torch.float, device=device) - 0.5)
               ).requires_grad_(True)

        t_i = (t_start * torch.ones_like(x_i)).requires_grad_(True)

        u_i = PINN(torch.cat([x_i, y_i, t_i], dim=1))
        u_i_target = initial_condition(x_i, y_i, model_params)
        mse_IC = F.mse_loss(u_i, u_i_target)

        loss = EoM_panelty * mse_EoM + IC_panelty * mse_IC + BC_panelty * mse_BC

        if i % 10 == 0:
            elapsed = time.time() - start_time
            l2 = L2_difference(PINN)

            time_list.append(elapsed)
            l2_list.append(l2)

            print(
                'epoch:{:05d}, EoM: {:.08e}, IC: {:.08e}, BC: {:.08e}, loss: {:.08e}, L2: {:.08e}'.format(
                    i, mse_EoM.item(), mse_IC.item(), mse_BC.item(), loss.item(), l2
                )
            )
            print('time:', elapsed)

            if loss.item() < min_loss:
                min_loss = loss.item()
                torch.save(PINN, SAVE_MODEL_PATH)

        loss.backward()
        optimizer.step()

    # Save final model also, so plotting will not fail
    torch.save(PINN, SAVE_MODEL_PATH)

    pd.DataFrame({
        'time': time_list,
        'l2': l2_list
    }).to_csv(CONVERGENCE_PATH, index=False)

    print("Saved test model to:", SAVE_MODEL_PATH)
    print("Saved test convergence CSV to:", CONVERGENCE_PATH)


def PINN_show(
    t_start=0.0,
    t_end=0.3,
    x_left=-1.0,
    x_right=1.0,
    y_bottom=-1.0,
    y_top=1.0,
    n_f=10000
):

    device = torch.device('cpu')
    PINN = torch.load(SAVE_MODEL_PATH, map_location=device, weights_only=False)

    with torch.no_grad():
        t_f = ((t_start + t_end) / 2 + (t_end - t_start) *
               (torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5))

        x_f = ((x_left + x_right) / 2 + (x_right - x_left) *
               (torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5))

        y_f = ((y_bottom + y_top) / 2 + (y_top - y_bottom) *
               (torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5))

        u_f = PINN(torch.cat([x_f, y_f, t_f], dim=1))

    print("Minimum random PINN value:", torch.min(u_f).item())

    txyu = torch.cat([t_f, x_f, y_f, u_f], dim=1).detach().cpu().numpy()

    pd.DataFrame(
        txyu,
        columns=['t', 'x', 'y', 'u']
    ).to_csv(RANDOM_PATH, index=False)

    print("Saved random PINN output to:", RANDOM_PATH)


def PINN_show_grid(
    t_fixed=0.1,
    x_left=-1.0,
    x_right=1.0,
    y_bottom=-1.0,
    y_top=1.0,
    space_display_step=100
):

    device = torch.device('cpu')
    PINN = torch.load(SAVE_MODEL_PATH, map_location=device, weights_only=False)

    x = np.linspace(x_left, x_right, space_display_step, endpoint=False)
    y = np.linspace(y_bottom, y_top, space_display_step, endpoint=False)

    X, Y = np.meshgrid(x, y)

    x_f = torch.tensor(X.reshape(-1, 1), dtype=torch.float, device=device)
    y_f = torch.tensor(Y.reshape(-1, 1), dtype=torch.float, device=device)
    t_f = torch.tensor(t_fixed * np.ones_like(X.reshape(-1, 1)), dtype=torch.float, device=device)

    with torch.no_grad():
        u_f = PINN(torch.cat([x_f, y_f, t_f], dim=1))

    print("Minimum grid PINN value:", torch.min(u_f).item())

    txyu = torch.cat([t_f, x_f, y_f, u_f], dim=1).detach().cpu().numpy()

    pd.DataFrame(
        txyu,
        columns=['t', 'x', 'y', 'u']
    ).to_csv(GRID_PATH, index=False)

    print("Saved grid PINN output to:", GRID_PATH)


def heat_plot(space_display_step=100):
    data = pd.read_csv(GRID_PATH)

    x = data['x']
    y = data['y']
    u_p = data['u']

    U = u_p.values.reshape(space_display_step, space_display_step)

    plt.figure()
    plt.imshow(U, extent=[x.min(), x.max(), y.min(), y.max()],
               origin='lower', aspect='auto')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Test 2D PINN heatmap at fixed time')
    plt.colorbar(label='u(x,y,t)')
    plt.savefig(HEATMAP_PATH, dpi=300, bbox_inches='tight')
    plt.show()

    print("Saved heatmap to:", HEATMAP_PATH)


def convergence_plot():
    data = pd.read_csv(CONVERGENCE_PATH)

    time_values = data['time']
    l2_error = data['l2']

    plt.figure()
    plt.plot(time_values, l2_error)
    plt.xlabel('Clock time (s)')
    plt.ylabel('Relative L2 error')
    plt.title('Test 2D PINN relative L2 error vs clock time')
    plt.yscale('log')
    plt.savefig(CONVERGENCE_PLOT_PATH, dpi=300, bbox_inches='tight')
    plt.show()

    print("Saved convergence plot to:", CONVERGENCE_PLOT_PATH)


def surface_plot(space_display_step=100):
    data = pd.read_csv(GRID_PATH)

    x = data['x'].values.reshape(space_display_step, space_display_step)
    y = data['y'].values.reshape(space_display_step, space_display_step)
    u = data['u'].values.reshape(space_display_step, space_display_step)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(x, y, u)

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('u(x,y,t)')
    ax.set_title('Test 3D surface plot of 2D PINN solution')

    plt.savefig(SURFACE_PLOT_PATH, dpi=300, bbox_inches='tight')
    plt.show()

    print("Saved surface plot to:", SURFACE_PLOT_PATH)


def L2_difference(PINN, ref_csv=None):
    device = torch.device('cpu')

    if ref_csv is None:
        ref_csv = get_reference_path()

    data = pd.read_csv(ref_csv)

    t_f = torch.tensor(data['t'].values.reshape(-1, 1), dtype=torch.float, device=device)
    x_f = torch.tensor(data['x'].values.reshape(-1, 1), dtype=torch.float, device=device)
    y_f = torch.tensor(data['y'].values.reshape(-1, 1), dtype=torch.float, device=device)
    u_ref = torch.tensor(data['u'].values.reshape(-1, 1), dtype=torch.float, device=device)

    with torch.no_grad():
        u_pinn = PINN(torch.cat([x_f, y_f, t_f], dim=1))

    numerator = torch.linalg.norm(u_pinn - u_ref)
    denominator = torch.linalg.norm(u_ref)

    if denominator.item() < 1e-12:
        return numerator.item()

    return (numerator / denominator).item()


if __name__ == "__main__":

    PINN_train()
    PINN_show()
    PINN_show_grid(t_fixed=0.1)
    heat_plot()
    convergence_plot()
    surface_plot()
