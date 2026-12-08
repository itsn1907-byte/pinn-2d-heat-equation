import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
FIG_DIR = './result_2d/figures'
os.makedirs(FIG_DIR, exist_ok=True)
RUN_NAME = '1000epochs_mse'

# Read PINN convergence data
pinn = pd.read_csv('./result_2d/convergence_2d_2k_mse.csv')

# Read FDM convergence data
fdm = pd.read_csv('./result_2d/fdm_convergence_2d.csv')

# PINN data
pinn_compare = pd.DataFrame({
    'method': 'PINN',
    'time': pinn['time'],
    'mse_error': pinn['mse']
})

# FDM data
# This handles both possible column names safely
if 'mse_error' in fdm.columns:
    fdm_error_col = 'mse_error'
else:
    fdm_error_col = 'mse_error'

fdm_compare = pd.DataFrame({
    'method': 'FDM',
    'time': fdm['clock_time'],
    'mse_error': fdm[fdm_error_col]
})

# Combine both into one csv
combined = pd.concat([pinn_compare, fdm_compare], ignore_index=True)

# Remove zero/negative values because log plot cannot show them
combined = combined[
    (combined['time'] > 0) &
    (combined['mse_error'] > 0)
]

combined.to_csv('./result_2d/pinn_fdm_comparison.csv', index=False)

# Plot both in same graph
plt.figure()

pinn_data = combined[combined['method'] == 'PINN']
fdm_data = combined[combined['method'] == 'FDM']

plt.loglog(
    pinn_data['time'],
    pinn_data['mse_error'],
    marker='o',
    label='PINN'
)

plt.loglog(
    fdm_data['time'],
    fdm_data['mse_error'],
    marker='s',
    label='FDM'
)

plt.xlabel('Clock time (s)')
plt.ylabel('MSE error')
plt.title('2D PINN vs FDM: MSE error vs clock time')
plt.legend()
plt.grid(True, which='both')
combined_csv_path = f'./result_2d/pinn_fdm_comparison_{RUN_NAME}.csv'
save_path = f'{FIG_DIR}/original_2d_pinn_vs_fdm_mse_clocktime_{RUN_NAME}.png'

combined.to_csv(combined_csv_path, index=False)

plt.savefig(save_path, dpi=300, bbox_inches='tight')

print("Saved combined CSV to:", combined_csv_path)
print("Saved combined plot to:", save_path)
print(combined)

plt.show()