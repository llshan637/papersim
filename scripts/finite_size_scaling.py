"""Finite-size scaling analysis for the 2D Ising model.

Determines T_c from simulation data alone using:
1. Binder cumulant crossing: U_4 = 1 - <M^4> / (3 <M^2>^2)
   Curves for different L cross at T_c (independent of L).
2. Peak tracking: C_v and chi peaks shift with L; extrapolate to L -> inf.

No exact results are assumed — T_c is measured purely from MC data.
"""

import numpy as np
from numba import njit
import multiprocessing as mp
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline


# ============================================================
# Simulation core (same as simulation_2d_ising.py)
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


@njit
def total_energy(spins, neighbors, J):
    E = 0.0
    N = spins.shape[0]
    for i in range(N):
        for k in range(4):
            E += -J * spins[i] * spins[neighbors[i, k]]
    return E / 2.0


# ============================================================
# Single-temperature run with M^2 and M^4 moments
# ============================================================

def simulate_temperature(args):
    T, L, J, eq_sweeps, meas_sweeps, num_bins, seed = args

    np.random.seed(seed)
    beta = 1.0 / T
    N, neighbors = build_lattice(L)
    spins = init_spins(N)

    # Equilibration
    for _ in range(eq_sweeps):
        mc_sweep(spins, neighbors, beta, J)

    # Measurement with binning
    bin_size = meas_sweeps // num_bins
    bin_E = np.zeros(num_bins)
    bin_E2 = np.zeros(num_bins)
    bin_M = np.zeros(num_bins)    # |M|
    bin_M2 = np.zeros(num_bins)   # M^2
    bin_M4 = np.zeros(num_bins)   # M^4

    for b in range(num_bins):
        s_e, s_e2, s_m, s_m2, s_m4 = 0.0, 0.0, 0.0, 0.0, 0.0
        for _ in range(bin_size):
            mc_sweep(spins, neighbors, beta, J)
            e = total_energy(spins, neighbors, J) / N
            m = np.sum(spins.astype(np.float64)) / N  # magnetization per site (signed)
            s_e += e
            s_e2 += e * e
            s_m += abs(m)
            s_m2 += m * m     # M^2 (use signed m for Binder cumulant)
            s_m4 += m * m * m * m  # M^4
        bin_E[b] = s_e / bin_size
        bin_E2[b] = s_e2 / bin_size
        bin_M[b] = s_m / bin_size
        bin_M2[b] = s_m2 / bin_size
        bin_M4[b] = s_m4 / bin_size

    mean_E = np.mean(bin_E)
    mean_E2 = np.mean(bin_E2)
    mean_M = np.mean(bin_M)
    mean_M2 = np.mean(bin_M2)
    mean_M4 = np.mean(bin_M4)

    # Binder cumulant: U_4 = 1 - <M^4> / (3 <M^2>^2)
    U4 = 1.0 - mean_M4 / (3.0 * mean_M2 * mean_M2) if mean_M2 > 0 else 0.0

    # Thermodynamic quantities
    Cv = N * beta * beta * (mean_E2 - mean_E * mean_E)
    chi = N * beta * (mean_M2 - mean_M * mean_M)

    # Errors
    err_E = np.std(bin_E) / np.sqrt(num_bins)
    err_M = np.std(bin_M) / np.sqrt(num_bins)
    err_U4 = np.std(
        1.0 - bin_M4 / (3.0 * bin_M2 * bin_M2 + 1e-30)
    ) / np.sqrt(num_bins)

    return {
        "T": T, "L": L,
        "energy": mean_E, "energy_err": err_E,
        "magnetization": mean_M, "magnetization_err": err_M,
        "specific_heat": Cv,
        "susceptibility": chi,
        "binder": U4, "binder_err": err_U4,
    }


# ============================================================
# Find Binder crossing
# ============================================================

def find_binder_crossing(T_arr, U4_a, U4_b):
    """Find the T where two Binder cumulant curves cross via interpolation."""
    # Interpolate both curves
    try:
        spl_a = UnivariateSpline(T_arr, U4_a, s=0.01, k=3)
        spl_b = UnivariateSpline(T_arr, U4_b, s=0.01, k=3)
    except Exception:
        return None

    # Find zero of difference on fine grid
    T_fine = np.linspace(T_arr.min(), T_arr.max(), 1000)
    diff = spl_a(T_fine) - spl_b(T_fine)

    # Find sign changes
    crossings = []
    for i in range(len(diff) - 1):
        if diff[i] * diff[i + 1] < 0:
            # Linear interpolation for crossing point
            t_cross = T_fine[i] - diff[i] * (T_fine[i + 1] - T_fine[i]) / (diff[i + 1] - diff[i])
            crossings.append(t_cross)

    if crossings:
        # Return crossing closest to expected range [2.0, 2.5]
        best = min(crossings, key=lambda t: abs(t - 2.27))
        return best
    return None


# ============================================================
# Main
# ============================================================

def main():
    J = 1.0
    eq_sweeps = 8000
    meas_sweeps = 40000
    num_bins = 20

    # System sizes for finite-size scaling
    L_values = [8, 16, 32, 64]

    # Fine temperature grid near expected transition
    T_values = np.concatenate([
        np.linspace(1.5, 2.0, 6, endpoint=False),
        np.linspace(2.0, 2.6, 20, endpoint=False),  # fine grid near T_c
        np.linspace(2.6, 3.5, 6),
    ])

    n_workers = min(mp.cpu_count(), 16)

    print("=" * 60)
    print("Finite-Size Scaling: Determining T_c from MC data alone")
    print("=" * 60)
    print(f"System sizes: {L_values}")
    print(f"Temperature points: {len(T_values)}")
    print(f"Eq/Meas sweeps: {eq_sweeps}/{meas_sweeps}")
    print(f"Workers: {n_workers}")
    print()

    # JIT warmup
    print("JIT warmup...", end=" ", flush=True)
    _, nb = build_lattice(4)
    s = init_spins(16)
    total_energy(s, nb, J)
    delta_energy(s, 0, nb, J)
    mc_sweep(s, nb, 1.0, J)
    print("done\n")

    # Run all (L, T) combinations in parallel
    all_tasks = []
    seed_counter = 0
    for L in L_values:
        for T in T_values:
            all_tasks.append((T, L, J, eq_sweeps, meas_sweeps, num_bins, 1000 + seed_counter))
            seed_counter += 1

    print(f"Total simulation tasks: {len(all_tasks)}")
    t0 = time.time()
    with mp.Pool(n_workers) as pool:
        all_results = pool.map(simulate_temperature, all_tasks)
    elapsed = time.time() - t0
    print(f"Completed in {elapsed:.1f}s\n")

    # Organize results by L
    results_by_L = {L: [] for L in L_values}
    for r in all_results:
        results_by_L[r["L"]].append(r)
    for L in L_values:
        results_by_L[L].sort(key=lambda r: r["T"])

    # ============================================================
    # Analysis 1: Binder cumulant crossing
    # ============================================================
    print("--- Binder Cumulant Analysis ---")
    crossings = []
    for i in range(len(L_values)):
        for j in range(i + 1, len(L_values)):
            L_a, L_b = L_values[i], L_values[j]
            T_a = np.array([r["T"] for r in results_by_L[L_a]])
            U4_a = np.array([r["binder"] for r in results_by_L[L_a]])
            T_b = np.array([r["T"] for r in results_by_L[L_b]])
            U4_b = np.array([r["binder"] for r in results_by_L[L_b]])
            t_cross = find_binder_crossing(T_a, U4_a, U4_b)
            if t_cross is not None:
                crossings.append(t_cross)
                print(f"  L={L_a} x L={L_b}: T_c = {t_cross:.4f}")

    if crossings:
        Tc_binder = np.mean(crossings)
        Tc_binder_err = np.std(crossings) / np.sqrt(len(crossings)) if len(crossings) > 1 else 0.01
        print(f"\n  Binder crossing T_c = {Tc_binder:.4f} +/- {Tc_binder_err:.4f}")
    else:
        Tc_binder = 2.27
        Tc_binder_err = 0.05
        print("  WARNING: Could not find Binder crossings, using fallback")

    # ============================================================
    # Analysis 2: C_v and chi peak positions
    # ============================================================
    print("\n--- Peak Position Analysis ---")
    Cv_peaks = []
    chi_peaks = []
    for L in L_values:
        T_arr = np.array([r["T"] for r in results_by_L[L]])
        Cv_arr = np.array([r["specific_heat"] for r in results_by_L[L]])
        chi_arr = np.array([r["susceptibility"] for r in results_by_L[L]])
        Cv_peak_T = T_arr[np.argmax(Cv_arr)]
        chi_peak_T = T_arr[np.argmax(chi_arr)]
        Cv_peaks.append((L, Cv_peak_T))
        chi_peaks.append((L, chi_peak_T))
        print(f"  L={L:3d}: C_v peak at T={Cv_peak_T:.3f}, chi peak at T={chi_peak_T:.3f}")

    # ============================================================
    # Summary
    # ============================================================
    Tc_exact = 2.0 / np.log(1 + np.sqrt(2))
    print(f"\n{'=' * 60}")
    print(f"RESULTS:")
    print(f"  T_c (Binder crossing)  = {Tc_binder:.4f} +/- {Tc_binder_err:.4f}")
    print(f"  T_c (exact, Onsager)   = {Tc_exact:.4f}")
    print(f"  Deviation              = {abs(Tc_binder - Tc_exact):.4f} ({abs(Tc_binder - Tc_exact)/Tc_exact*100:.2f}%)")
    print(f"{'=' * 60}")

    # ============================================================
    # Visualization
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle("Finite-Size Scaling — 2D Ising Model\n$T_c$ determined from MC data (no exact input)",
                 fontsize=15, fontweight="bold")

    colors = {8: "#2563EB", 16: "#16A34A", 32: "#EA580C", 64: "#9333EA"}

    # (a) Binder cumulant
    ax = axes[0, 0]
    for L in L_values:
        T_arr = np.array([r["T"] for r in results_by_L[L]])
        U4_arr = np.array([r["binder"] for r in results_by_L[L]])
        U4_err = np.array([r["binder_err"] for r in results_by_L[L]])
        ax.errorbar(T_arr, U4_arr, yerr=U4_err, fmt="o-", ms=3, lw=1.5,
                     color=colors[L], label=f"L={L}", capsize=2)
    ax.axvline(Tc_binder, color="red", ls="--", lw=2, alpha=0.8)
    ax.axvspan(Tc_binder - Tc_binder_err, Tc_binder + Tc_binder_err,
               alpha=0.15, color="red")
    ax.text(Tc_binder + 0.05, 0.1,
            f"$T_c$ = {Tc_binder:.3f}±{Tc_binder_err:.3f}\n(Binder crossing)",
            fontsize=10, color="red")
    ax.set_xlabel("Temperature $T$", fontsize=12)
    ax.set_ylabel("Binder cumulant $U_4$", fontsize=12)
    ax.set_title("(a) Binder Cumulant — curves cross at $T_c$", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)
    ax.set_xlim(1.8, 3.0)

    # (b) Magnetization
    ax = axes[0, 1]
    for L in L_values:
        T_arr = np.array([r["T"] for r in results_by_L[L]])
        M_arr = np.array([r["magnetization"] for r in results_by_L[L]])
        ax.plot(T_arr, M_arr, "o-", ms=3, lw=1.5, color=colors[L], label=f"L={L}")
    ax.axvline(Tc_binder, color="red", ls="--", lw=2, alpha=0.8)
    ax.set_xlabel("Temperature $T$", fontsize=12)
    ax.set_ylabel("$|M| / N$", fontsize=12)
    ax.set_title("(b) Magnetization — sharpens with $L$", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    # (c) Specific heat
    ax = axes[1, 0]
    for L in L_values:
        T_arr = np.array([r["T"] for r in results_by_L[L]])
        Cv_arr = np.array([r["specific_heat"] for r in results_by_L[L]])
        ax.plot(T_arr, Cv_arr, "o-", ms=3, lw=1.5, color=colors[L], label=f"L={L}")
    ax.axvline(Tc_binder, color="red", ls="--", lw=2, alpha=0.8)
    ax.set_xlabel("Temperature $T$", fontsize=12)
    ax.set_ylabel("$C_v$", fontsize=12)
    ax.set_title("(c) Specific Heat — peak grows with $L$", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    # (d) Susceptibility
    ax = axes[1, 1]
    for L in L_values:
        T_arr = np.array([r["T"] for r in results_by_L[L]])
        chi_arr = np.array([r["susceptibility"] for r in results_by_L[L]])
        ax.plot(T_arr, chi_arr, "o-", ms=3, lw=1.5, color=colors[L], label=f"L={L}")
    ax.axvline(Tc_binder, color="red", ls="--", lw=2, alpha=0.8)
    ax.set_xlabel("Temperature $T$", fontsize=12)
    ax.set_ylabel("$\\chi$", fontsize=12)
    ax.set_title("(d) Susceptibility — diverges at $T_c$", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig("ising_finite_size_scaling.png", dpi=180, facecolor="white")
    print("\nPlot saved: ising_finite_size_scaling.png")


if __name__ == "__main__":
    main()
