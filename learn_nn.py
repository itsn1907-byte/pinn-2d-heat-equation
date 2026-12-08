import torch 
class Net(torch.nn.Module):
    def __init__ (self,indim=2,outdim=1):
        super().__init__()
        self.actf=torch.tanh
        self.lin1=torch.nn.Linear(indim,100)
        self.lin2=torch.nn.Linear(100,outdim)
    def forward(self,x):
        x=self.lin1(x)
        x=self.lin2(self.actf(x))
        return x.squeeze()
from torch.utils.data import Dataset
class Mydataset(Dataset):
    def __init__(self, in_tensor, out_tensor):
        self.inp=in_tensor
        self.outp=out_tensor
    def __len__(self):
        return len(self.inp)
    def __getitem__(self, idx):
        return self.inp[idx],self.outp[idx]
import numpy as np
import matplotlib.pyplot as plt
def u(x,t):
    return np.exp(-2*np.pi*np.pi*t)*np.sin(np.pi*x)
pts=200
ts=np.linspace(0.2,0,pts)
xs=np.linspace(-5,5,pts)
X,T=np.meshgrid(xs,ts)
U=u(X,T)
plt.imshow(U)
plt.colorbar()
plt.show()
from torch.autograd import grad
def phys_loss(inp,outp):
    dudt=grad(outp,inp,grad_outputs=torch.ones_like(outp),create_graph=True,allow_unused=True)[0][:,1]
    dudx=grad(outp,inp,grad_outputs=torch.ones_like(outp),create_graph=True,allow_unused=True)[0][:,0]
    d2udx2=grad(dudx,inp,grad_outputs=torcb  h.ones_like(dudx),create_graph=True,allow_unused=True)[0][:,0]
    return torch.nn.MSELoss()(d2udx2,0.5*dudt)
bdry_pts=200
xs_bdry=np.linspace(-5,5,bdry_pts)
ts_bdry = np.asarray([0 for x in xs_bdry])
us_bdry = u(xs_bdry, ts_bdry)
train_in_bd = torch.tensor([[x, t] for x, t in zip(xs_bdry, ts_bdry)],dtype=torch.float32,requires_grad=True)
train_out_bd = torch.tensor(us_bdry, dtype=torch.float32)
train_in_bd.to(DEVICE)
train_out_bd.to(DEVICE)
model_pinn = Net(indim=2, outdim=1).to(DEVICE)

epochs = 1000
optimizer_pinn = Adam(model_pinn.parameters(), lr=0.1)
loss_fcn = torch.nn.MSELoss()

for epoch in range(0, epochs):
    for batch_in, batch_out in train_dataloader:
        batch_in = Variable(batch_in, requires_grad=True)
        batch_in.to(DEVICE)
        batch_out.to(DEVICE)
        model_pinn.train()
        def closure():
            optimizer_pinn.zero_grad()
            loss = loss_fcn(model_pinn(batch_in), batch_out)
            loss += phys_loss(batch_in, model_pinn(batch_in))
            loss += loss_fcn(model_pinn(train_in_bd), train_out_bd)
            loss.backward()
            return loss
        optimizer_pinn.step(closure)
    model_pinn.eval()
    base_loss = loss_fcn(model_pinn(train_in), train_out)
    phys_loss = phys_loss(train_in, model_pinn(train_in))
    bdry_loss = loss_fcn(model_pinn(train_in_bd), train_out_bd)
    epoch_loss = base + phys + bdry

    print(f'Epoch: {epoch+1} | Loss: {round(float(epoch_loss), 4)} = {round(float(base_loss), 4)} + {round(float(phys_loss), 4)} + {round(float(bdry_loss), 4)}')
def u_model_pinn(xs, ts):
    pts = torch.tensor(np.array([[x, t] for x, t in zip(xs, ts)]), dtype=torch.float32)
    return model_pinn(pts)

pts = 200
ts = torch.linspace(0.2, 0, pts)
xs = torch.linspace(-5, 5, pts)

X, T = torch.meshgrid(xs, ts)
X = X.T
T = T.T

img = []
for x, t in zip(X, T):
    img.append(u_model_pinn(x, t).detach().numpy().tolist())

plt.imshow(img)
plt.colorbar()
plt.show()