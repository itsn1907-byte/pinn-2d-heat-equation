from model_2d import EoM, initial_condition
from net_2d import Net
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt 
import time 
from mpl_toolkits.mplot3d import Axes3D
import os

FIG_DIR = './result_2d/figures'
os.makedirs(FIG_DIR, exist_ok=True)

def PINN_train(
    t_start=0.0,
    t_end=0.30,
    x_left=-1.0,
    x_right=1.0,
    y_bottom=-1.0,
    y_top=1.0,
    model_params=(0.1, ),
    is_load=True,
    epoch=2000,
    n_b=2000,
    n_i=5000,
    n_f=20000,
    EoM_panelty=1.0,
    IC_panelty=50.0,
    BC_panelty=5.0,
    lr=0.0001
):


    device = torch.device('cpu')

    min_loss = 100.0

    if not is_load:
        PINN = Net(3, 1, hidden_layers=6, width=32).to(device)
    else:
        PINN = torch.load('./result_2d/PINN.pth', map_location=device,weights_only=False)


    optimizer = optim.Adam(PINN.parameters(), lr=lr)
    # scheducler = optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer, mode='min', factor=0.5, patience=1000, verbose=True, threshold=1e-
    # )

    time_list=[]
    mse_list=[]

    start_time = time.time()

    for i in range(epoch):
        optimizer.zero_grad()

        # inside
        t_f = ((t_start+t_end)/2 + (t_end-t_start)*(torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5)).requires_grad_(True)
        x_f = ((x_left+x_right)/2 + (x_right-x_left)*(torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5)).requires_grad_(True)
        y_f = ((y_bottom+y_top)/2 + (y_top-y_bottom)*(torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5)).requires_grad_(True)
        u_f = PINN(torch.cat([x_f, y_f, t_f], dim=1))
        EoM_ = EoM(u_f, x_f, y_f, t_f, model_params)
        mse_EoM = F.mse_loss(EoM_, torch.zeros_like(EoM_))

        # # boundary
        # t_b = ((t_start+t_end)/2 + (t_end-t_start)*
        #        (torch.rand(size=(n_b, 1), dtype=torch.float, device=device) - 0.5)
        #        ).requires_grad_(True)
        # x_b = ((x_left+x_right)/2 + (x_right-x_left)*
        #        ((torch.rand(size=(n_b, 1), device=device) > 0.5).to(dtype=torch.float))
        #        ).requires_grad_(True)
        # u_b = PINN(torch.cat([x_b, t_b], dim=1))
        # u_b_target = (x_b > 0).to(dtype=torch.float).clone().detach()

        t_b = ((t_start+t_end)/2 + (t_end-t_start)*
       (torch.rand(size=(n_b, 1), dtype=torch.float, device=device) - 0.5)
       ).requires_grad_(True)
        y_b = ((y_bottom+y_top)/2 + (y_top-y_bottom)*
       (torch.rand(size=(n_b, 1), dtype=torch.float, device=device) - 0.5)
       ).requires_grad_(True)
        x_b_l = (x_left*torch.ones_like(t_b)).requires_grad_(True)
        x_b_r = (x_right*torch.ones_like(t_b)).requires_grad_(True)
        u_x_l = PINN(torch.cat([x_b_l, y_b, t_b], dim=1))
        u_x_r = PINN(torch.cat([x_b_r, y_b, t_b], dim=1))
        mse_BC_x = F.mse_loss(u_x_l, u_x_r)
        x_b = ((x_left+x_right)/2 + (x_right-x_left)*
       (torch.rand(size=(n_b, 1), dtype=torch.float, device=device) - 0.5)
       ).requires_grad_(True)
        y_b_bottom = (y_bottom*torch.ones_like(t_b)).requires_grad_(True)
        y_b_top = (y_top*torch.ones_like(t_b)).requires_grad_(True)
        u_y_bottom = PINN(torch.cat([x_b, y_b_bottom, t_b], dim=1))
        u_y_top = PINN(torch.cat([x_b, y_b_top, t_b], dim=1))
        mse_BC_y = F.mse_loss(u_y_bottom, u_y_top)
        mse_BC = mse_BC_x + mse_BC_y
    
        # initial condition
        x_i = ((x_left+x_right)/2 + (x_right-x_left)*
               (torch.rand(size=(n_i, 1), dtype=torch.float, device=device) - 0.5)
               ).requires_grad_(True)
        t_i = (t_start*torch.ones_like(x_i)).requires_grad_(True)
        y_i = ((y_bottom+y_top)/2 + (y_top-y_bottom)*(torch.rand(size=(n_i, 1), dtype=torch.float, device=device) - 0.5)).requires_grad_(True)
        u_i = PINN(torch.cat([x_i, y_i, t_i], dim=1))
        u_i_target = initial_condition(x_i, y_i, model_params)
        mse_IC = F.mse_loss(u_i, u_i_target)

        loss = EoM_panelty*mse_EoM + IC_panelty*mse_IC + BC_panelty*mse_BC

        if i % 100 == 0:
            elapsed = time.time() - start_time
            mse = MSE_difference(PINN)
            time_list.append(elapsed)
            mse_list.append(mse)
            print(
                'epoch:{:05d}, EoM: {:.08e}, IC: {:.08e}, BC: {:.08e}, loss: {:.08e}'.format(
                    i, mse_EoM.item(), mse_IC.item(), mse_BC.item(), loss.item()
                )
            )
            print('time:', elapsed)

            if min_loss > loss.item():
                min_loss = loss.item()
                torch.save(PINN, './result_2d/PINN.pth')

        loss.backward()
        optimizer.step()

    pd.DataFrame({'time': time_list, 'mse': mse_list}).to_csv('./result_2d/convergence_2d.csv', index=False)
        # scheducler.step(loss)


def PINN_show(t_start=0.0, t_end=0.3, x_left=-1.0, x_right=1.0, y_bottom=-1.0, y_top=1.0, n_f=10000):

    # this funcion samples randomly
    device = torch.device('cpu')
    PINN = torch.load('./result_2d/PINN.pth', map_location=device,weights_only=False)

    with torch.no_grad():
        t_f = ((t_start+t_end)/2 + (t_end-t_start)*
               (torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5))
        x_f = ((x_left+x_right)/2 + (x_right-x_left)*
               (torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5))
        y_f = ((y_bottom+y_top)/2 + (y_top-y_bottom)*
               (torch.rand(size=(n_f, 1), dtype=torch.float, device=device) - 0.5))
        u_f = PINN(torch.cat([x_f, y_f, t_f], dim=1))

    print(torch.min(u_f))

    txyu = torch.cat([t_f, x_f, y_f, u_f], dim=1).detach().cpu().numpy()

    pd.DataFrame(txyu).to_csv('./result_2d/txyu_random.csv', index=False)


def PINN_show_grid(
    t_start=0.0, t_end=0.3, t_fixed=0.1, x_left=-1.0, x_right=1.0,y_bottom=-1.0, y_top=1.0, time_display_step=100, space_display_step=100
):

    # this funcion samples randomly
    device = torch.device('cpu')
    PINN = torch.load('./result_2d/PINN.pth', map_location=device,weights_only=False)

    x = np.linspace(x_left, x_right, space_display_step, endpoint=False)
    y = np.linspace(y_bottom, y_top, space_display_step, endpoint=False)
    X,Y =  np.meshgrid(x,y)
    x_f = torch.tensor(X.reshape(-1,1), dtype=torch.float, device=device)
    y_f = torch.tensor(Y.reshape(-1,1), dtype=torch.float, device=device)
    t_f = torch.tensor(t_fixed*np.ones_like(X.reshape(-1,1)), dtype=torch.float, device=device)
    u_f = PINN(torch.cat([x_f, y_f, t_f], dim=1))

    with torch.no_grad():

        u_f = PINN(torch.cat([x_f, y_f, t_f], dim=1))
        # u_e = analytical_soln(x_f,t_f)

    print(torch.min(u_f))
    # print(torch.min(u_e))

    txyu = torch.cat([t_f, x_f, y_f, u_f], dim=1).detach().cpu().numpy()
    pd.DataFrame(txyu).to_csv('./result_2d/txyu_grid.csv', index=False)

# def analytical_soln(x,t):
    # return torch.exp(-1*torch.pi*torch.pi*t)*torch.sin(torch.pi*x)

def heat_plot(space_display_step=100):
    data = pd.read_csv('./result_2d/txyu_grid_1000.csv')
    x = data.iloc[:,1]
    y = data.iloc[:,2]
    u_p = data.iloc[:,3]
    U = u_p.values.reshape(space_display_step,space_display_step)
    plt.figure()
    plt.imshow(U, extent=[x.min(), x.max(), y.min(), y.max()], origin='lower', aspect='auto')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('2D heatmap of the PINN solution at fixed time=0.1')
    plt.colorbar(label='u(x,y,t)')
    save_path = f'{FIG_DIR}/2D_pinn_heatmap_5000.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print('saved heatmap to: ',save_path)
    plt.show()

def convergence_plot():
    data = pd.read_csv('./result_2d/convergence_2d.csv')
    time = data['time']
    mse_error = data['mse']

    plt.figure()
    plt.plot(time, mse_error)
    plt.xlabel('Clock time (s)')
    plt.ylabel('MSE error')
    plt.title('MSE error vs Clock time')
    plt.yscale('log')

    save_path = f'{FIG_DIR}/original_2d_pinn_mse_convergence.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("Saved convergence plot to:", save_path)

    plt.show()

def comparison_plot():
    data = pd.read_csv('./result/txyu_NUMERICAL_2d.csv').values
    # print(np.unique(data[:,0]))
    t_fixed = 0.09
    mask = data[:,0] == t_fixed
    x_num = data[mask,1]
    u_num = data[mask,2]
    device = torch.device('cpu')
    PINN = torch.load('./result_2d/PINN.pth',map_location=device,weights_only=False)
    t_input = t_fixed*np.ones_like(x_num)
    inputs = np.stack([x_num,t_input],axis=1)
    inputs = torch.tensor(inputs,dtype=torch.float,device=device)
    with torch.no_grad():
        u_pinn = PINN(inputs).cpu().numpy()
    plt.plot(x_num,u_num,label='Numerical')
    plt.plot(x_num,u_pinn,'--',label='PINN')
    plt.xlabel('x')
    plt.ylabel('u(x,t)')
    plt.title('PINN vs Numerical solution')
    plt.legend()
    save_path = f'{FIG_DIR}/original_2d_pinn_surface.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("Saved surface plot to:", save_path)
    plt.show()

def surface_plot(time_display_step=100,space_display_step=100):
    data = pd.read_csv('./result_2d/txyu_grid_1000.csv')
    x = data.iloc[:,1].values.reshape(time_display_step, space_display_step)
    y = data.iloc[:,2].values.reshape(time_display_step, space_display_step)
    u = data.iloc[:,3].values.reshape(time_display_step, space_display_step)
    fig = plt.figure()
    ax = fig.add_subplot(111,projection='3d')
    ax.plot_surface(x,y,u)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('u(x,y,t)')
    ax.set_title('3D surface plot of 2D PINN solution')
    plt.show()

def MSE_difference(PINN, fdm_csv='./result_2d/txyu_NUMERICAL_2d.csv'):
    device = torch.device('cpu')

    data = pd.read_csv(fdm_csv)

    t_f = torch.tensor(data['t'].values.reshape(-1, 1), dtype=torch.float, device=device)
    x_f = torch.tensor(data['x'].values.reshape(-1, 1), dtype=torch.float, device=device)
    y_f = torch.tensor(data['y'].values.reshape(-1, 1), dtype=torch.float, device=device)
    u_fdm = torch.tensor(data['u'].values.reshape(-1, 1), dtype=torch.float, device=device)

    with torch.no_grad():
        u_pinn = PINN(torch.cat([x_f, y_f, t_f], dim=1))

    return F.mse_loss(u_pinn, u_fdm).item()

if __name__ == "__main__":

    PINN_train()
    PINN_show()
    PINN_show_grid()
    heat_plot()
    convergence_plot()
    # comparison_plot()
    surface_plot()
    # diff = L2_difference()
    # print(diff)
    # L2 loss is 6.9278192071919875e-09
