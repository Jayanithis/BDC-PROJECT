#!/usr/bin/env python3
# eqdgn_prototype.py  (modified — SA-QRDGN integrated, code-focused)
import os, math, time
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim

from sa_qrdgn import SelfAdaptiveQuantumResonanceLayer

# -------------------- Config --------------------
CONF_F = "time_series_covid19_confirmed_global.csv"
DEATH_F = "time_series_covid19_deaths_global.csv"
RECOV_F = "time_series_covid19_recovered_global.csv"
COUNTRIES_F = "countries.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN = 7
PRED_HORIZON = 1
HIDDEN_DIM = 64
LR = 1e-3
EPOCHS = 10
BATCH_SIZE = 32
DT = 0.5
CHECKPOINT = "eqdgn_checkpoint.pt"

print("Device:", DEVICE)

# -------------------- Helpers --------------------
def is_date_col(c):
    try:
        pd.to_datetime(c)
        return True
    except Exception:
        return False

def load_jhu_ts(path):
    df = pd.read_csv(path)
    if "Country/Region" in df.columns:
        cc = "Country/Region"
    elif "Country" in df.columns:
        cc = "Country"
    else:
        cc = df.columns[1]
    date_cols = [c for c in df.columns if is_date_col(c)]
    if not date_cols:
        raise RuntimeError(f"No date columns in {path}")
    grp = df.groupby(cc)[date_cols].sum()
    grp.columns = pd.to_datetime(grp.columns, errors="coerce")
    grp.index = grp.index.astype(str)
    return grp, cc, df

def haversine(lon1, lat1, lon2, lat2):
    R = 6371.0
    lon1r, lat1r, lon2r, lat2r = map(math.radians, (lon1, lat1, lon2, lat2))
    dlon = lon2r - lon1r
    dlat = lat2r - lat1r
    a = math.sin(dlat/2)**2 + math.cos(lat1r)*math.cos(lat2r)*math.sin(dlon/2)**2
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R*c

def build_distance_matrix(lons, lats):
    n = len(lons)
    d = np.zeros((n,n), dtype=np.float32)
    for i in range(n):
        for j in range(i+1,n):
            dval = haversine(lons[i], lats[i], lons[j], lats[j])
            d[i,j] = dval; d[j,i] = dval
    return d



# -------------------- Load data (unchanged) --------------------
print("Loading time series...")
conf_grp, conf_cc, raw_conf = load_jhu_ts(CONF_F)
death_grp, _, _ = load_jhu_ts(DEATH_F)
rec_grp, _, _ = load_jhu_ts(RECOV_F)

countries = list(conf_grp.index)
dates = sorted(list(conf_grp.columns))
n_countries = len(countries)
n_dates = len(dates)
print(f"Countries: {n_countries}, Dates: {n_dates}")

# try load coords (best-effort)
coords_df = None
if os.path.exists(COUNTRIES_F):
    try:
        coords_df = pd.read_csv(COUNTRIES_F)
    except Exception:
        coords_df = None

# attempt lat/lon from raw_conf
latlon_map = {}
if "Lat" in raw_conf.columns and ("Long" in raw_conf.columns or "Longitude" in raw_conf.columns):
    long_col = "Long" if "Long" in raw_conf.columns else "Longitude"
    tmp = raw_conf.groupby(conf_cc).agg({"Lat":"first", long_col:"first"}).reset_index()
    latlon_map = dict(zip(tmp[conf_cc].astype(str).str.strip().str.lower(), zip(tmp[long_col], tmp["Lat"])))

# assemble lons/lats aligned to countries
lons,lats = [],[]
for c in countries:
    key = c.strip().lower()
    lon=lat=None
    if coords_df is not None:
        for col in coords_df.columns:
            if col.lower() in ("lon","long","longitude","lng"):
                lon_vals = coords_df.loc[coords_df.iloc[:,0].astype(str).str.strip().str.lower()==key, col].values
                if len(lon_vals) > 0:
                    lon = lon_vals[0]
                    break
        for col in coords_df.columns:
            if col.lower() in ("lat","latitude"):
                lat_vals = coords_df.loc[coords_df.iloc[:,0].astype(str).str.strip().str.lower()==key, col].values
                if len(lat_vals) > 0:
                    lat = lat_vals[0]
                    break
    if lon is None or lat is None:
        if key in latlon_map:
            lon,lat = latlon_map[key]
    if lon is None or lat is None or pd.isna(lon) or pd.isna(lat):
        lons.append(0.0); lats.append(0.0)
    else:
        lons.append(float(lon)); lats.append(float(lat))

# synthesize layout if many coords missing
if sum(1 for x in lons if abs(x) < 1e-8) > len(lons)*0.6:
    for i in range(len(lons)):
        theta = 2*math.pi*(i/len(lons))
        lons[i] = 360.0 * (i/len(lons))
        lats[i] = 30.0 * math.sin(theta)

# compute distance matrix (numpy)
dists = build_distance_matrix(lons, lats) if len(lons) == len(lats) else None

# -------------------- Prepare arrays (same as before) --------------------
conf_arr = conf_grp.reindex(countries).values.T  # (T,N)
death_arr = death_grp.reindex(countries).values.T
rec_arr = rec_grp.reindex(countries).values.T
T = conf_arr.shape[0]; N = conf_arr.shape[1]
feat = np.stack([conf_arr, death_arr, rec_arr], axis=-1)  # (T,N,3)
diff = np.concatenate([np.zeros((1,N,3)), np.diff(feat, axis=0)], axis=0)
X_full = np.concatenate([feat, diff], axis=-1)  # (T,N,6)
Y = np.roll(conf_arr, -1, axis=0); Y[-1,:]=Y[-2,:]

Xs = X_full[:-1]  # (T-1,N,6)
Ys = Y[:-1]       # (T-1,N)

train_idx, val_idx = train_test_split(np.arange(Xs.shape[0]), test_size=0.15, shuffle=True, random_state=42)
X_train, X_val = Xs[train_idx], Xs[val_idx]
Y_train, Y_val = Ys[train_idx], Ys[val_idx]
print("Samples:", Xs.shape[0], "Train:", X_train.shape[0], "Val:", X_val.shape[0])

# -------------------- Build adjacency & Laplacian (optional) --------------------
W = np.exp(- (dists / 3000.0)**2) if dists is not None else np.ones((N,N), dtype=np.float32)
W += 1e-8 * np.eye(N)
row_sums = W.sum(axis=1, keepdims=True); row_sums[row_sums==0]=1.0
W = W / row_sums
W_sym = 0.5*(W + W.T)
deg = np.diag(W_sym.sum(axis=1)); H = deg - W_sym

# precompute eigenpairs (not used directly by SA but kept)
eigvals, eigvecs = np.linalg.eigh(H.astype(np.float32))

# -------------------- Model (encoder, complex map, SA layer, decoder) --------------------
class ComplexLinear(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.real_lin = nn.Linear(in_dim, out_dim)
        self.imag_lin = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        a = self.real_lin(x); b = self.imag_lin(x)
        return a, b

class EQDGN_SA(nn.Module):
    def __init__(self, n_nodes, seq_len=SEQ_LEN, in_feats=6, hidden_dim=HIDDEN_DIM, dists=None, device=DEVICE):
        super().__init__()
        self.n_nodes = n_nodes
        self.seq_len = seq_len
        self.in_feats = in_feats
        self.hidden_dim = hidden_dim
        self.encoder = nn.Sequential(nn.Linear(in_feats, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.complex_map = ComplexLinear(hidden_dim, hidden_dim)
        self.sa_layer = SelfAdaptiveQuantumResonanceLayer(n_nodes=n_nodes, dists=dists, hidden_channels=hidden_dim, dt=DT, attenuation=0.8, device=device)
        self.decoder = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32,1))
    def forward(self, x_seq, H_tensor=None):
        # x_seq: (B,N,F)
        B,N,F = x_seq.shape
        x_flat = x_seq.reshape(B*N, F)
        h = self.encoder(x_flat)                  # (B*N,hidden)
        h = h.reshape(B, N, self.hidden_dim)      # (B,N,hidden)
        real_psi, imag_psi = self.complex_map(h)  # each (B*N,hidden) -> reshape
        # reshape outputs to (B,N,hidden)
        real_psi = real_psi.reshape(B, N, self.hidden_dim)
        imag_psi = imag_psi.reshape(B, N, self.hidden_dim)
        # compute node phases fallback from current amplitudes
        node_phases = torch.atan2(imag_psi.mean(dim=2), real_psi.mean(dim=2))  # (B,N)
        # compute simple vol_scalar: std across nodes of confirmed feature in x_seq
        # confirmed feature assumed at x_seq[...,0]
        conf_vals = x_seq[...,0]  # (B,N)
        vol_scalar = torch.std(conf_vals, dim=1, keepdim=True)  # (B,1)
        # normalize vol to 0..1 (robust min/max)
        vs = vol_scalar
        maxv = max(1.0, float(vs.max().item()))
        vol_scalar = vs / maxv
        # call SA layer
        real_next, imag_next, _, _, _ = self.sa_layer(real_psi, imag_psi, node_phases, vol_scalar=vol_scalar, dists=dists)
        # observable
        obs = real_next**2 + imag_next**2    # (B,N,hidden)
        obs_red = obs.mean(dim=2)            # (B,N)
        y_in = obs_red.reshape(B*N, 1)       # (B*N,1)
        # project to hidden_dim by repeating (compact) then decode
        y_proj = y_in.repeat(1, self.hidden_dim)  # (B*N,hidden)
        y_dec = self.decoder(y_proj)               # (B*N,1)
        y_pred = y_dec.reshape(B, N)               # (B,N)
        return y_pred

# -------------------- Instantiate & training --------------------
model = EQDGN_SA(n_nodes=N, seq_len=SEQ_LEN, in_feats=Xs.shape[2], hidden_dim=HIDDEN_DIM, dists=dists, device=DEVICE).to(DEVICE)
opt = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
criterion = nn.MSELoss()

H_t = torch.tensor(H, dtype=torch.float32, device=DEVICE)

print(model)
print("Start training on device:", DEVICE)
best_val = float("inf")
for epoch in range(1, EPOCHS+1):
    model.train()
    t0 = time.time()
    train_losses = []
    idxs = np.arange(X_train.shape[0]); np.random.shuffle(idxs)
    for i in range(0, len(idxs), BATCH_SIZE):
        batch_idx = idxs[i:i+BATCH_SIZE]
        Xb = torch.tensor(X_train[batch_idx], dtype=torch.float32, device=DEVICE)
        Yb = torch.tensor(Y_train[batch_idx], dtype=torch.float32, device=DEVICE)
        opt.zero_grad()
        y_pred = model(Xb, H_t)
        loss = criterion(y_pred, Yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        train_losses.append(loss.item())
    avg_train = float(np.mean(train_losses)) if train_losses else 0.0
    # val
    model.eval()
    val_losses = []
    with torch.no_grad():
        for i in range(0, len(X_val), BATCH_SIZE):
            Xv = torch.tensor(X_val[i:i+BATCH_SIZE], dtype=torch.float32, device=DEVICE)
            Yv = torch.tensor(Y_val[i:i+BATCH_SIZE], dtype=torch.float32, device=DEVICE)
            yv = model(Xv, H_t)
            val_losses.append(float(criterion(yv, Yv).item()))
    avg_val = float(np.mean(val_losses)) if val_losses else 0.0
    dt = time.time()-t0
    print(f"Epoch {epoch:03d} TrainLoss={avg_train:.6f} ValLoss={avg_val:.6f} time={dt:.1f}s")
    if avg_val < best_val:
        best_val = avg_val
        torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'val_loss': best_val}, CHECKPOINT)
        print("  -> checkpoint saved")

print("Training finished. Best val loss:", best_val)

# load best and demo
ck = torch.load(CHECKPOINT, map_location=DEVICE)
model.load_state_dict(ck['model_state'])
model.eval()
with torch.no_grad():
    idx = 0
    Xsamp = torch.tensor(X_val[idx:idx+1], dtype=torch.float32, device=DEVICE)
    y_true = Y_val[idx]
    y_pred = model(Xsamp, H_t).cpu().numpy()[0]
    top = np.argsort(-y_pred)[:10]
    print("Top predicted (country, pred, true):")
    for i in top:
        print(f"  {countries[i]:40s} {y_pred[i]:10.1f} {y_true[i]:10.1f}")

print("Done. Checkpoint:", CHECKPOINT)
