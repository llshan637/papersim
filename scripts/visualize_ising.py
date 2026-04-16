"""Visualize 2D Ising model: spin snapshots + phase transition observables.

Generates a publication-quality figure with:
- Top row: spin configuration snapshots at T < T_c, T ≈ T_c, T > T_c
- Bottom row: E, |M|, C_v, χ vs temperature
"""

import numpy as np
from numba import njit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib import gridspec


# ============================================================
# Simulation functions (from simulation_2d_ising.py)
# ============================================================

def build_lattice(L):
    N = L * L
    neighbors = np.zeros((N, 4), dtype=np.int64)
    for i in range(N):
        row, col = divmod(i, L)
        neighbors[i, 0] = ((row - 1) % L) * L + col
        neighbors[i, 1] = ((row + 1) % L) * L + col
        neighbors[i, 2] = row * L + (col - 1) % L
        neighbors[i, 3] = row * L + (col + 1) % L
    return N, neighbors


@njit
def init_spins(N):
    spins = np.empty(N, dtype=np.int8)
    for i in range(N):
        spins[i] = 1 if np.random.random() < 0.5 else -1
    return spins


@njit
def delta_energy(spins, site, neighbors, J):
    nn_sum = 0
    for k in range(4):
        nn_sum += spins[neighbors[site, k]]
    return 2.0 * J * spins[site] * nn_sum


@njit
def mc_sweep(spins, neighbors, beta, J):
    N = spins.shape[0]
    accepted = 0
    for _ in range(N):
        site = np.random.randint(0, N)
        dE = delta_energy(spins, site, neighbors, J)
        if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
            spins[site] *= -1
            accepted += 1
    return accepted


def equilibrate_and_snapshot(L, T, J, eq_sweeps):
    """Run equilibration and return final spin config as 2D array."""
    np.random.seed(int(T * 10000) % 2**31)
    N, neighbors = build_lattice(L)
    spins = init_spins(N)
    beta = 1.0 / T
    for _ in range(eq_sweeps):
        mc_sweep(spins, neighbors, beta, J)
    return spins.reshape(L, L)


# ============================================================
# Main visualization
# ============================================================

def main():
    L_snap = 64        # lattice size for snapshots
    J = 1.0
    eq_sweeps = 10000
    Tc = 2.0 / np.log(1 + np.sqrt(2))

    # JIT warmup
    _, nb = build_lattice(4)
    s = init_spins(16)
    delta_energy(s, 0, nb, J)
    mc_sweep(s, nb, 1.0, J)

    # Generate snapshots at 3 temperatures
    snap_temps = [1.5, Tc, 3.5]
    snap_labels = [f"T = 1.5  (ordered)", f"T = {Tc:.3f}  (critical)", f"T = 3.5  (disordered)"]
    print("Generating spin snapshots...")
    snapshots = []
    for T in snap_temps:
        print(f"  T = {T:.3f}...", end=" ", flush=True)
        snap = equilibrate_and_snapshot(L_snap, T, J, eq_sweeps)
        snapshots.append(snap)
        print("done")

    # Load observable data
    data = np.load("ising_2d_results.npz")
    T_arr = data["T"]
    E_arr = data["E"]
    M_arr = data["M"]
    Cv_arr = data["Cv"]
    chi_arr = data["chi"]

    # ============================================================
    # Create figure
    # ============================================================
    fig = plt.figure(figsize=(16, 14))
    gs = gridspec.GridSpec(3, 4, height_ratios=[1.2, 0.05, 1],
                           hspace=0.35, wspace=0.35,
                           left=0.06, right=0.97, top=0.93, bottom=0.06)

    # Color scheme
    spin_cmap = ListedColormap(["#2563EB", "#F59E0B"])  # blue = -1, gold = +1
    tc_color = "#DC2626"
    colors = ["#2563EB", "#16A34A", "#EA580C", "#9333EA"]

    fig.suptitle("2D Ising Model — Phase Transition via Metropolis Monte Carlo",
                 fontsize=18, fontweight="bold", y=0.97)

    # --- Top row: spin snapshots ---
    for col, (snap, label) in enumerate(zip(snapshots, snap_labels)):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(snap, cmap=spin_cmap, vmin=-1, vmax=1,
                        interpolation="nearest", aspect="equal")
        ax.set_title(label, fontsize=13, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(left=False, bottom=False)
        # Border color indicates phase
        border_colors = ["#2563EB", "#DC2626", "#F59E0B"]
        for spine in ax.spines.values():
            spine.set_edgecolor(border_colors[col])
            spine.set_linewidth(3)

    # Colorbar for spins
    cbar_ax = fig.add_subplot(gs[1, 0:3])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal", ticks=[-1, 1])
    cbar.ax.set_xticklabels(["σ = −1 (down)", "σ = +1 (up)"], fontsize=11)

    # Info panel (top right)
    info_ax = fig.add_subplot(gs[0, 3])
    info_ax.axis("off")
    info_text = (
        f"$H = -J \\sum_{{\\langle ij \\rangle}} \\sigma_i \\sigma_j$\n\n"
        f"$T_c = \\frac{{2}}{{\\ln(1+\\sqrt{{2}})}} \\approx {Tc:.4f}$\n\n"
        f"Lattice: {L_snap}×{L_snap} (snapshots)\n"
        f"              32×32 (observables)\n\n"
        f"Algorithm: Metropolis\n"
        f"Equilibration: {eq_sweeps} sweeps\n"
        f"Measurement: 20000 sweeps\n"
        f"Bins: 10 (error analysis)"
    )
    info_ax.text(0.1, 0.95, info_text, transform=info_ax.transAxes,
                 fontsize=12, verticalalignment="top", fontfamily="monospace",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8FAFC",
                           edgecolor="#CBD5E1", linewidth=1.5))

    # --- Bottom row: observables ---
    obs_data = [
        (E_arr, "Energy / site", "$E/N$", colors[0]),
        (M_arr, "Magnetization / site", "$|M|/N$", colors[1]),
        (Cv_arr, "Specific Heat", "$C_v$", colors[2]),
        (chi_arr, "Susceptibility", "$\\chi$", colors[3]),
    ]

    for col, (y_arr, title, ylabel, color) in enumerate(obs_data):
        ax = fig.add_subplot(gs[2, col])
        ax.plot(T_arr, y_arr, "o-", color=color, ms=5, lw=1.8, markeredgecolor="white",
                markeredgewidth=0.5, zorder=3)
        ax.axvline(Tc, color=tc_color, ls="--", lw=1.5, alpha=0.8, zorder=2)

        # Shade the phases
        ax.axvspan(T_arr.min(), Tc, alpha=0.04, color="#2563EB", zorder=0)
        ax.axvspan(Tc, T_arr.max(), alpha=0.04, color="#F59E0B", zorder=0)

        # T_c label
        ylo, yhi = ax.get_ylim()
        ax.text(Tc + 0.08, ylo + 0.92 * (yhi - ylo), f"$T_c$",
                fontsize=10, color=tc_color, fontweight="bold")

        ax.set_xlabel("Temperature $T$", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=13, pad=8)
        ax.grid(True, alpha=0.2, zorder=0)

    plt.savefig("ising_2d_visualization.png", dpi=180, facecolor="white")
    print("\nSaved: ising_2d_visualization.png")


if __name__ == "__main__":
    main()
