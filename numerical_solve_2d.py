import numpy as np
from scipy.sparse import dia_matrix, eye
from scipy.sparse.linalg import spsolve
import pandas as pd
import time 
import matplotlib.pyplot as plt
from scipy.sparse import kron
import os
os.makedirs('./result_2d', exist_ok=True)
FIG_DIR = './result_2d/figures'
os.makedirs(FIG_DIR, exist_ok=True)

def Dxx(n):
    offsets = np.array([0, -1, 1, n - 1, 1 - n])
    data = np.array([-2*np.ones(n), np.ones(n), np.ones(n), np.ones(n), np.ones(n)])
    return dia_matrix((data, offsets), shape=(n, n))

def run_fdm(n):
    x_left = -1.0
    x_right = 1.0
    y_bottom = -1.0
    y_top = 1.0
    t_start = 0.0
    t_end = 0.3

    time_display_step = 30
    space_display_step = 30

    kappa = 0.1

    space_cal_step = space_display_step*n
    time_cal_step = time_display_step*n

    idx_display = np.arange(0, space_cal_step, n)

    dx = (x_right-x_left)/space_cal_step
    dt = (t_end-t_start)/time_cal_step

    x = np.linspace(x_left, x_right, space_cal_step, endpoint=False)
    y = np.linspace(y_bottom,y_top,space_cal_step,endpoint=False)
    t = np.linspace(t_start, t_end, time_cal_step + 1)
    X, Y = np.meshgrid(x,y)
    u = np.empty(shape=(time_cal_step + 1, space_cal_step,space_cal_step))

    ep = kappa*dt/(dx*dx*2)
    dxx = Dxx(space_cal_step)
    identity = eye(space_cal_step)
    lap_2d = kron(dxx, identity) + kron(identity, dxx)
    identity_2d = eye(space_cal_step*space_cal_step)
    A_l = identity_2d - ep*lap_2d
    A_r = identity_2d + ep*lap_2d

    # initialization
    u[0, :, :] = np.exp(-((X/0.1)**2 + (Y/0.1)**2))

    display_points = []
    start_time = time.time()

    # solving
    for i in range(0, time_cal_step - 1):
        u_old = u[i, :, :].reshape(-1)
        u_new = spsolve(A=A_l, b=A_r.dot(u_old))
        u[i + 1, :, :] = u_new.reshape(space_cal_step, space_cal_step)

        if i % n == 0:
            print(t[i])

            X_d = X[::n, ::n].reshape(-1,1)
            Y_d = Y[::n, ::n].reshape(-1,1)
            U_d = u[i, ::n, ::n].reshape(-1,1)
            T_d = t[i]*np.ones_like(X_d)

            display_points.append(np.concatenate([T_d, X_d, Y_d, U_d], axis=1))
 
    clock_time = time.time() - start_time
    display_points = np.concatenate(display_points)
    pd.DataFrame(
    display_points,
    columns=['t', 'x', 'y', 'u']).to_csv('./result_2d/txyu_NUMERICAL_2d.csv', index=False)
    return clock_time, display_points

def compute_mse(reference_data, test_data):
    u_ref = reference_data[:, 3]
    u_test = test_data[:, 3]

    return np.mean((u_ref - u_test)**2)

def plot_fdm_heatmap(
    csv_path="./result_2d/txyu_NUMERICAL_2d.csv",
    target_t=0.1,
    save_path="./result_2d/figures/fdm_heatmap.png"
):
    # Load FDM result CSV
    df = pd.read_csv(csv_path)

    # Find nearest available time to target_t
    closest_t = df["t"].iloc[(df["t"] - target_t).abs().argmin()]

    # Select data at that time
    df_t = df[np.isclose(df["t"], closest_t)]

    # Convert x-y-u data into 2D grid
    heatmap_data = df_t.pivot(index="y", columns="x", values="u")

    # Plot heatmap
    plt.figure(figsize=(6, 5))
    plt.imshow(
        heatmap_data.values,
        extent=[
            df_t["x"].min(), df_t["x"].max(),
            df_t["y"].min(), df_t["y"].max()
        ],
        origin="lower",
        aspect="auto"
    )

    plt.colorbar(label="Temperature u(x,y,t)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"FDM Heatmap at t = {closest_t:.3f}")
    plt.tight_layout()

    # Save figure
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"FDM heatmap saved at: {save_path}")

if __name__ == "__main__":

    total_start = time.time()

    n_ref = 10
    n_values = [2, 5]

    ref_time, ref_data = run_fdm(n_ref)
    print(f"Reference FDM time for n_ref={n_ref}: {ref_time:.4f} seconds")
    print(f"Reference FDM time in minutes: {ref_time/60:.2f} minutes")

    times = []
    errors = []

    for n in n_values:
        clock_time, data = run_fdm(n)
        mse = compute_mse(ref_data, data)
        times.append(clock_time)
        errors.append(mse)
        print(f"n = {n}, time = {clock_time:.4f} seconds, time = {clock_time/60:.2f} minutes, MSE = {mse:.8e}")

    total_time = time.time() - total_start
    print(f"Total FDM script time: {total_time:.4f} seconds")
    print(f"Total FDM script time in minutes: {total_time/60:.2f} minutes")
    pd.DataFrame(
        ref_data,
        columns=['t', 'x', 'y', 'u']
    ).to_csv('./result_2d/txyu_NUMERICAL_2d.csv', index=False)
    pd.DataFrame({
    "n": n_values,
    "clock_time": times,
    "mse_error": errors
    }).to_csv("./result_2d/fdm_convergence_2d.csv", index=False)
    plt.figure()
    plt.loglog(times, errors, marker='o')
    plt.xlabel("Clock time (s)")
    plt.ylabel("MSE error")
    plt.title("2D FDM MSE error vs clock time")
    plt.grid(True, which='both')
    save_path = f'{FIG_DIR}/original_2d_fdm_mse_convergence.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("Saved FDM convergence plot to:", save_path)
    plt.show()
    plot_fdm_heatmap(
    csv_path="./result_2d/txyu_NUMERICAL_2d.csv",
    target_t=0.1,
    save_path="./result_2d/figures/fdm_heatmap.png")