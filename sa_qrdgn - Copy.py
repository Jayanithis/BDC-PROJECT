# sa_qrdgn_visual.py
"""
Self-Adaptive Quantum Resonance Diffusion Graph Neural Layer (SA-QRDGN)
----------------------------------------------------------------------

Your Novelty Architecture — for spatio-temporal epidemic diffusion modeling.

Core Concept:
-------------
Each node (country/region) carries complex amplitude and phase states.
Edges dynamically adapt using a *resonance coefficient* R_ij(t),
which fuses geography, phase alignment, volatility, and self-attenuation.

Formula (conceptually):
    R_ij(t) = SpatialKernel_ij * PhaseCoherence_ij * VolatilityGate(t) * σ(β)

This makes R(t) a **dynamic adjacency matrix** that evolves over time,
capturing how epidemics resonate and self-stabilize across regions.

Visualization:
--------------
The demo shows 3 heatmaps:
1️⃣ Spatial Kernel (distance influence)
2️⃣ Phase Coherence (temporal alignment)
3️⃣ Final Resonance Matrix R(t) (effective dynamic graph)
"""

import math
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# -------------------------------------------------------------
# Utility: Gaussian spatial kernel
# -------------------------------------------------------------
def default_spatial_kernel(dists, length_scale=3000.0):
    """Converts distance matrix (km) into Gaussian proximity kernel."""
    return np.exp(- (dists / length_scale)**2).astype(np.float32)

# -------------------------------------------------------------
# Core Layer: Self-Adaptive Quantum Resonance Diffusion
# -------------------------------------------------------------
class SelfAdaptiveQuantumResonanceLayer(nn.Module):
    def __init__(self, n_nodes, dists=None, length_scale=3000.0,
                 hidden_channels=32, vol_window=7, dt=0.5,
                 attenuation=0.8, device=None):
        super().__init__()
        self.n = n_nodes
        self.hidden = hidden_channels
        self.dt = float(dt)
        self.vol_window = int(vol_window)
        self.attenuation = float(attenuation)
        self.device = device if device is not None else torch.device('cpu')

        # Spatial kernel (distance-based influence)
        if dists is None:
            self.spatial_kernel = np.ones((n_nodes, n_nodes), dtype=np.float32)
        else:
            self.spatial_kernel = default_spatial_kernel(dists, length_scale=length_scale)

        # Complex coupling (real and imaginary channels)
        self.coupling_real = nn.Linear(self.hidden, self.hidden, bias=True)
        self.coupling_imag = nn.Linear(self.hidden, self.hidden, bias=True)

        # Volatility gate (adapts with spread instability)
        self.vol_net = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

        # Learnable self-stabilization coefficient
        self.beta = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, real_amp, imag_amp, node_phases, vol_scalar=None, dists=None):
        B, N, C = real_amp.shape
        device = real_amp.device

        # 1️⃣ Spatial proximity kernel
        if dists is not None:
            sp = default_spatial_kernel(dists)
        else:
            sp = self.spatial_kernel
        A = torch.tensor(sp, dtype=torch.float32, device=device)

        # 2️⃣ Phase coherence: cos(Δθ_ij)
        theta_i = node_phases.view(B, N, 1)
        theta_j = node_phases.view(B, 1, N)
        delta = theta_i - theta_j
        phase_coherence = torch.cos(delta)

        # 3️⃣ Volatility gate: adaptive gain
        if vol_scalar is None:
            vol = torch.ones((B,1), dtype=torch.float32, device=device)
        else:
            vol = vol_scalar.view(B,1).to(device)
        vol_gate = self.vol_net(vol)

        # 4️⃣ Dynamic resonance coefficient R_ij(t)
        A_batch = A.unsqueeze(0).expand(B, -1, -1)
        R = A_batch * phase_coherence * vol_gate.view(B,1,1) * (self.attenuation * torch.sigmoid(self.beta))

        # 5️⃣ Coupling transformations
        t_real = self.coupling_real(real_amp.reshape(B*N, C)).reshape(B, N, C)
        t_imag = self.coupling_imag(imag_amp.reshape(B*N, C)).reshape(B, N, C)

        # 6️⃣ Propagation
        real_prop = torch.bmm(R, t_real)
        imag_prop = torch.bmm(R, t_imag)

        # 7️⃣ Update + damping
        real_next = real_amp + self.dt * real_prop
        imag_next = imag_amp + self.dt * imag_prop
        real_next *= (1.0 - 0.5 * vol_gate.view(B,1,1))
        imag_next *= (1.0 - 0.5 * vol_gate.view(B,1,1))

        return real_next, imag_next, R, phase_coherence, A

# -------------------------------------------------------------
# DEMO + VISUALIZATION
# -------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)

    N, B, C = 10, 1, 4
    coords = np.linspace(0, 1, N)
    dists = np.abs(coords[:, None] - coords[None, :]) * 4000  # km

    layer = SelfAdaptiveQuantumResonanceLayer(N, dists=dists, hidden_channels=C)

    real_amp = torch.randn(B, N, C)
    imag_amp = torch.randn(B, N, C)
    node_phases = torch.linspace(0, math.pi, N).unsqueeze(0)
    vol_scalar = torch.tensor([[0.7]])

    real_next, imag_next, R, phase_coh, A = layer(real_amp, imag_amp, node_phases, vol_scalar)

    print("\n✅ SA-QRDGN Test Successful!")
    print(f"Nodes: {N}, Hidden Channels: {C}")
    print(f"Resonance matrix shape: {R.shape}")
    print(f"Mean resonance strength: {R.mean().item():.4f}")
    print(f"Mean phase coherence: {phase_coh.mean().item():.4f}")
    print(f"Mean spatial kernel weight: {A.mean().item():.4f}")

    # ---- Static Visualization ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    im0 = axes[0].imshow(A.cpu().numpy(), cmap='viridis')
    axes[0].set_title("Spatial Kernel (Distance Influence)")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(phase_coh[0].detach().cpu().numpy(), cmap='coolwarm', vmin=-1, vmax=1)
    axes[1].set_title("Phase Coherence (Temporal Alignment)")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(R[0].detach().cpu().numpy(), cmap='plasma')
    axes[2].set_title("Final Resonance Matrix R(t)")
    fig.colorbar(im2, ax=axes[2])

    plt.suptitle("Self-Adaptive Quantum Resonance Graph Structure", fontsize=13)
    plt.tight_layout()
    plt.show()

    # ---- Graph Explanation ----
    print("\n📊 Graph Interpretation Summary:")
    print("--------------------------------------------------------------")
    print("1️⃣ Spatial Kernel → Distance influence matrix")
    print("   • Bright areas = regions geographically close → stronger coupling.")
    print("2️⃣ Phase Coherence → Temporal alignment of infection waves")
    print("   • Red = synchronized epidemic phase.")
    print("   • Blue = out of phase (one region rising while another falls).")
    print("3️⃣ Resonance Matrix R(t) → Final adaptive adjacency at time t")
    print("   • High R(t)_{ij} = region i strongly influences region j’s epidemic evolution.")
    print("   • This integrates geography, phase timing, and volatility.")
    print("--------------------------------------------------------------")

    # ---- Optional Animation (Dynamic R(t)) ----
    """
    frames = []
    fig_anim, ax_anim = plt.subplots(figsize=(5, 5))
    img = ax_anim.imshow(R[0].detach().cpu().numpy(), cmap='plasma', animated=True)
    ax_anim.set_title("Evolving R(t) Resonance Graph")

    def update(frame):
        v = torch.tensor([[0.3 + 0.6 * np.sin(frame / 10)]])
        _, _, Rf, _, _ = layer(real_amp, imag_amp, node_phases, v)
        img.set_array(Rf[0].detach().cpu().numpy())
        ax_anim.set_xlabel(f'Volatility={v.item():.2f}')
        return [img]

    ani = animation.FuncAnimation(fig_anim, update, frames=50, interval=150, blit=True)
    plt.show()
    """
