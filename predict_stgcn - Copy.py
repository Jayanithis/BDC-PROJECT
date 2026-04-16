# predict_try_all.py
import numpy as np
import torch
from torch_geometric.utils import dense_to_sparse
from stgcn_simple import STGCN
import traceback

def main():
    # Load data
    X = np.load("dataset/features.npy")   # expecting shape (nodes, days)
    A = np.load("dataset/adjacency.npy")
    try:
        countries = np.load("dataset/countries.npy", allow_pickle=True)
    except:
        countries = None

    num_nodes, num_days = X.shape
    print("DATA shapes -> nodes, days:", num_nodes, num_days)
    print("Adjacency shape:", A.shape)

    edge_index, _ = dense_to_sparse(torch.tensor(A))
    print("edge_index shape:", edge_index.shape, "min idx:", int(edge_index.min().item()), "max idx:", int(edge_index.max().item()))

    # Inspect model state dict
    sd = torch.load("stgcn_model.pth", map_location='cpu')
    print("\nMODEL state dict keys and shapes:")
    for k,v in sd.items():
        print(" ", k, tuple(v.shape))

    # Try to infer expected in_channels from first gcn weight (if present)
    gcn1_keys = [k for k in sd.keys() if 'gcn1' in k and 'weight' in k]
    if not gcn1_keys:
        gcn1_keys = [k for k in sd.keys() if 'gcn1' in k]
    in_ch = None
    if gcn1_keys:
        w = sd[gcn1_keys[0]]
        if hasattr(w, 'shape'):
            in_ch = w.shape[1]
            out_ch = w.shape[0]
            print("\nInferred gcn1 weight shape -> in_channels:", in_ch, "out_channels:", out_ch)
    if in_ch is None:
        in_ch = min(7, num_days)
        print("\nCould not infer in_channels, defaulting to", in_ch)

    # Create candidate x tensors to try different orientations
    X_torch = torch.tensor(X, dtype=torch.float)   # (nodes, days)
    candidates = []
    # candidate 1: nodes x in_ch (last in_ch days per node) -> expected normal usage
    if in_ch <= num_days:
        cand1 = X_torch[:, -in_ch:]                 # (nodes, in_ch)
        candidates.append(("nodes_last_inch", cand1))
        candidates.append(("nodes_last_inch_T", cand1.T))  # also try transpose
    # candidate 2: days x nodes (like earlier mistaken training)
    cand_days_nodes = X_torch.T                    # (days, nodes)
    if in_ch <= cand_days_nodes.shape[0]:
        candidates.append(("days_last_inch_as_rows", cand_days_nodes[-in_ch:]))
        candidates.append(("days_last_inch_as_rows_T", cand_days_nodes[-in_ch:].T))
    # candidate 3: whole matrix (nodes, days)
    candidates.append(("nodes_whole", X_torch))
    candidates.append(("days_whole", X_torch.T))

    # Build a model instance matching inferred channels (best-effort)
    # Try to infer hidden/out channels from state dict keys for gcn2 if possible
    gcn2_keys = [k for k in sd.keys() if 'gcn2' in k and 'weight' in k]
    if gcn2_keys:
        hidden_ch = sd[gcn2_keys[0]].shape[1]
        out_ch = sd[gcn2_keys[0]].shape[0]
    else:
        hidden_ch = 32
        out_ch = num_nodes

    print("\nAttempting to instantiate STGCN(num_nodes={}, in_ch={}, hidden={}, out={})".format(num_nodes, in_ch, hidden_ch, out_ch))
    model = STGCN(num_nodes=num_nodes, in_channels=in_ch, hidden_channels=hidden_ch, out_channels=out_ch)
    try:
        model.load_state_dict(sd)
        print("Loaded model state dict OK.")
    except Exception as e:
        print("Warning: load_state_dict failed (names/shapes mismatch). Error below:")
        traceback.print_exc()
        print("Still attempting forward passes (may fail).")

    model.eval()

    # Try each candidate input until one forwards successfully
    for name, cand in candidates:
        print("\nTrying candidate:", name, "shape:", cand.shape)
        x_try = cand
        # Ensure we pass a tensor shaped (num_nodes, in_channels) to the GCNConv expectation.
        # If it looks transposed, try transposing.
        tried = []
        possible_versions = []
        if x_try.ndim != 2:
            continue
        # version: as-is
        possible_versions.append(x_try)
        # transposed version
        possible_versions.append(x_try.T)
        # also try adding a batch dimension removal if needed (but keep simple)
        for idx, x_v in enumerate(possible_versions):
            try:
                print("  try variant", idx, "with shape", x_v.shape)
                out = model(x_v, edge_index)
                print("  -> SUCCESS with variant", idx, "output shape:", tuple(out.shape))
                out_np = out.detach().cpu().numpy()
                np.save("pred_output.npy", out_np)
                print("Saved prediction to pred_output.npy")
                if countries is not None and out_np.shape[0] == len(countries):
                    print("\nSample predictions (first 10):")
                    for c,v in zip(countries[:10], out_np[:10]):
                        print(f" {c}: {v}")
                else:
                    print("Output rows:", out_np.shape[0], "Countries:", None if countries is None else len(countries))
                return
            except Exception as e:
                print("   variant", idx, "failed:")
                traceback.print_exc()
                tried.append(idx)
                continue

    print("\nAll tried candidates failed. Please copy the full output from this run and paste it here so I can read it and give the exact fix.")
    return

if __name__ == '__main__':
    main()
