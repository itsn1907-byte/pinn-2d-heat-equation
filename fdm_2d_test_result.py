import numpy as np
from scipy.sparse import dia_matrix, eye, kron
from scipy.sparse.linalg import spsolve
import pandas as pd
import time
import matplotlib.pyplot as plt
import os

# ============================================================
# TEST SETTINGS
# Everything from this FDM test run is saved inside ./test_result
# with file names starting with test_2d
# ============================================================

RESULT_DIR = './test_result'
TAG = 'test_2d'

os.makedirs(RESULT_DIR, exist_ok=True)

REFERENCE_PATH = f'{RESULT_DIR}/{TAG}_txyu_NUMERICAL.csv'
CONVERGENCE_PATH = f'{RESULT_DIR}/{TAG}_fdm_convergence.csv'
CONVERGENCE_PLOT_PATH = f'{RESULT_DIR}/{TAG}_fdm_convergence_plot.png'


def Dxx(n):
    offsets = np.array([0, -1, 1, n - 1, 1 - n])
    data = np.array([
        -2 * np.ones(n),
        np.ones(n),
        np.ones(n),
        np.ones(n),
        np.ones(n)
    ])
    return dia_matrix((data, offsets), shape=(n, n))


def run_fdm(n, save_solution=True, save_name=None):
    x_left = -1.0
    x_right = 1.0
    y_bottom = -1.0
    y_top = 1.0
    t_start = 0.0
    t_end = 0.3

    time_display_step = 30
    space_display_step = 30

    kappa = 0.1

    space_cal_step = space_display_step * n
    time_cal_step = time_display_step * n

    dx = (x_right - x_left) / space_cal_step
    dt = (t_end - t_start) / time_cal_step

    x = np.linspace(x_left, x_right, space_cal_step, endpoint=False)
    y = np.linspace(y_bottom, y_top, space_cal_step, endpoint=False)
    t = np.linspace(t_start, t_end, time_cal_step + 1)

    X, Y = np.meshgrid(x, y)

    u = np.empty(shape=(time_cal_step + 1, space_cal_step, space_cal_step))

    ep = kappa * dt / (dx * dx * 2)

    dxx = Dxx(space_cal_step)
    identity = eye(space_cal_step)

    lap_2d = kron(dxx, identity) + kron(identity, dxx)
    identity_2d = eye(space_cal_step * space_cal_step)

    A_l = identity_2d - ep * lap_2d
    A_r = identity_2d + ep * lap_2d

    # Gaussian initial condition
    u[0, :, :] = np.exp(-((X / 0.1) ** 2 + (Y / 0.1) ** 2))

    display_points = []
    start_time = time.time()

    # solving
    for i in range(0, time_cal_step - 1):
        u_old = u[i, :, :].reshape(-1)
        u_new = spsolve(A=A_l, b=A_r.dot(u_old))
        u[i + 1, :, :] = u_new.reshape(space_cal_step, space_cal_step)

        if i % n == 0:
            print(f"n={n}, t={t[i]:.4f}")

            X_d = X[::n, ::n].reshape(-1, 1)
            Y_d = Y[::n, ::n].reshape(-1, 1)
            U_d = u[i, ::n, ::n].reshape(-1, 1)
            T_d = t[i] * np.ones_like(X_d)

            display_points.append(np.concatenate([T_d, X_d, Y_d, U_d], axis=1))

    clock_time = time.time() - start_time

    display_points = np.concatenate(display_points)

    if save_solution:
        if save_name is None:
            save_name = f'{TAG}_fdm_n{n}.csv'

        save_path = f'{RESULT_DIR}/{save_name}'

        pd.DataFrame(
            display_points,
            columns=['t', 'x', 'y', 'u']
        ).to_csv(save_path, index=False)

        print(f"Saved FDM solution n={n} to {save_path}")

    return clock_time, display_points


def compute_l2(reference_data, test_data):
    u_ref = reference_data[:, 3]
    u_test = test_data[:, 3]

    numerator = np.linalg.norm(u_ref - u_test)
    denominator = np.linalg.norm(u_ref)

    if denominator < 1e-14:
        return numerator

    return numerator / denominator


def fdm_convergence_test():
    n_ref = 10
    n_values = [2, 5]

    print("Running fine FDM reference...")
    ref_time, ref_data = run_fdm(
        n_ref,
        save_solution=True,
        save_name=f'{TAG}_fdm_reference_n{n_ref}.csv'
    )

    # Main reference file for test runs
    pd.DataFrame(
        ref_data,
        columns=['t', 'x', 'y', 'u']
    ).to_csv(REFERENCE_PATH, index=False)

    print(f"Saved main test reference to {REFERENCE_PATH}")

    times = []
    errors = []

    for n in n_values:
        print(f"Running FDM n={n}...")

        clock_time, data = run_fdm(
            n,
            save_solution=True,
            save_name=f'{TAG}_fdm_n{n}.csv'
        )

        l2 = compute_l2(ref_data, data)

        times.append(clock_time)
        errors.append(l2)

        print(f"n = {n}, time = {clock_time:.4f}, relative L2 = {l2:.8e}")

    convergence_df = pd.DataFrame({
        "n": n_values,
        "clock_time": times,
        "relative_l2_error": errors
    })

    convergence_df.to_csv(CONVERGENCE_PATH, index=False)

    print(f"Saved FDM convergence csv to {CONVERGENCE_PATH}")
    print(convergence_df)

    plt.figure()
    plt.loglog(times, errors, marker='o')
    plt.xlabel("Clock time (s)")
    plt.ylabel("Relative L2 error")
    plt.title("Test 2D FDM relative L2 error vs clock time")
    plt.grid(True, which='both')
    plt.savefig(CONVERGENCE_PLOT_PATH, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"Saved FDM convergence plot to {CONVERGENCE_PLOT_PATH}")


if __name__ == "__main__":
    fdm_convergence_test()
