import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse
from torch import nn, optim
from stgcn_simple import STGCN

# Load data
X = np.load("dataset/features.npy")
A = np.load("dataset/adjacency.npy")

num_nodes, num_days = X.shape
features = torch.tensor(X, dtype=torch.float).T  # shape (days, nodes)
adj = torch.tensor(A, dtype=torch.float)
edge_index, _ = dense_to_sparse(adj)

# Use last day as target
x_input = features[:-1]
y_target = features[1:]

# Build graph data
data = Data(x=x_input, edge_index=edge_index)

# Model
model = STGCN(num_nodes=num_nodes, in_channels=num_nodes, hidden_channels=32, out_channels=num_nodes)
optimizer = optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

# Training loop
for epoch in range(1, 51):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = loss_fn(out, y_target)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch}/50, Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "stgcn_model.pth")
print("✅ Training complete. Model saved as stgcn_model.pth")
