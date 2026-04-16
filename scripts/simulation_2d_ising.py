"""2D Ising Model Monte Carlo Simulation — Metropolis Algorithm.

H = -J * sum_{<ij>} sigma_i * sigma_j

Parallelized temperature sweep using multiprocessing for M4 Max.
Hot loops JIT-compiled with numba for near-C++ performance.
"""

import numpy as np
from numba import njit
import multiprocessing as mp
import time
import sys


# ============================================================
# Lattice construction
# ============================================================

def build_lattice(L):
    """Build a 2D square lattice with periodic boundary conditions.

    Returns:
        num_sites: L*L
        neighbors: (num_sites, 4) array of neighbor indices
    """
    N = L * L
    neighbors = np.zeros((N, 4), dtype=np.int64)
    for i in range(N):
        row, col = divmod(i, L)
        neighbors[i, 0] = ((row - 1) % L) * L + col   # up
        neighbors[i, 1] = ((row + 1) % L) * L + col   # down
        neighbors[i, 2] = row * L + (col - 1) % L      # left
        neighbors[i, 3] = row * L + (col + 1) % L      # right
    return N, neighbors


# ============================================================
# Spin initialization
# ============================================================

@njit
def init_spins(N):
    """Random +/-1 Ising spins."""
    spins = np.empty(N, dtype=np.int8)
    for i in range(N):
        if np.random.random() < 0.5:
            spins[i] = 1
        else:
            spins[i] = -1
    return spins


# ============================================================
# Energy functions
# ============================================================

@njit
def total_energy(spins, neighbors, J):
    """Compute total energy H = -J * sum_{<ij>} sigma_i * sigma_j.
    Each bond counted once (divide by 2 at end)."""
    E = 0.0
    N = spins.shape[0]
    for i in range(N):
        for k in range(4):
            E += -J * spins[i] * spins[neighbors[i, k]]
    return E / 2.0


@njit
def delta_energy(spins, site, neighbors, J):
    """Energy change from flipping spin at site.
    dE = 2 * J * sigma_i * sum_nn(sigma_j)."""
    nn_sum = 0
    for k in range(4):
        nn_sum += spins[neighbors[site, k]]
    return 2.0 * J * spins[site] * nn_sum


# ============================================================
# MC sweep — Metropolis single-spin flip
# ============================================================

@njit
def mc_sweep(spins, neighbors, beta, J):
    """One full MC sweep: N attempted single-spin flips.
    Returns number of accepted moves."""
    N = spins.shape[0]
    accepted = 0
    for _ in range(N):
        site = np.random.randint(0, N)
        dE = delta_energy(spins, site, neighbors, J)
        if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
            spins[site] *= -1
            accepted += 1
    return accepted


# ============================================================
# Measurement (pure Python — returns dict)
# ============================================================

def measure(spins, neighbors, J):
    """Measure energy/site and magnetization/site."""
    N = spins.shape[0]
    E = total_energy(spins, neighbors, J)
    M = np.sum(spins.astype(np.float64))
    return {
        "energy": E / N,
        "magnetization": M / N,
    }


# ============================================================
# Single-temperature simulation
# ============================================================

def simulate_temperature(args):
    """Run MC simulation at a single temperature. Designed for multiprocessing."""
    T, L, J, eq_sweeps, meas_sweeps, num_bins, seed = args

    np.random.seed(seed)
    beta = 1.0 / T
    N, neighbors = build_lattice(L)
    spins = init_spins(N)

    # Equilibration
    for _ in range(eq_sweeps):
        mc_sweep(spins, neighbors, beta, J)

    # Measurement with binning for error analysis
    bin_size = meas_sweeps // num_bins
    bin_E = np.zeros(num_bins)
    bin_M = np.zeros(num_bins)
    bin_E2 = np.zeros(num_bins)
    bin_M2 = np.zeros(num_bins)

    for b in range(num_bins):
        sum_e = 0.0
        sum_m = 0.0
        sum_e2 = 0.0
        sum_m2 = 0.0
        for _ in range(bin_size):
            mc_sweep(spins, neighbors, beta, J)
            obs = measure(spins, neighbors, J)
            e = obs["energy"]
            m = abs(obs["magnetization"])
            sum_e += e
            sum_m += m
            sum_e2 += e * e
            sum_m2 += m * m
        bin_E[b] = sum_e / bin_size
        bin_M[b] = sum_m / bin_size
        bin_E2[b] = sum_e2 / bin_size
        bin_M2[b] = sum_m2 / bin_size

    # Averages
    mean_E = np.mean(bin_E)
    mean_M = np.mean(bin_M)
    mean_E2 = np.mean(bin_E2)
    mean_M2 = np.mean(bin_M2)

    # Derived quantities
    Cv = N * beta * beta * (mean_E2 - mean_E * mean_E)  # specific heat per site
    chi = N * beta * (mean_M2 - mean_M * mean_M)         # susceptibility per site

    # Errors (std of bin means)
    err_E = np.std(bin_E) / np.sqrt(num_bins)
    err_M = np.std(bin_M) / np.sqrt(num_bins)

    return {
        "T": T,
        "energy": mean_E,
        "energy_err": err_E,
        "magnetization": mean_M,
        "magnetization_err": err_M,
        "specific_heat": Cv,
        "susceptibility": chi,
    }


# ============================================================
# Main — parallel temperature sweep
# ============================================================

def main():
    # Simulation parameters
    L = 32                   # system size
    J = 1.0                  # coupling constant
    eq_sweeps = 5000         # equilibration
    meas_sweeps = 20000      # measurement
    num_bins = 10            # for error analysis

    # Temperature sweep centered on T_c = 2/ln(1+sqrt(2)) ≈ 2.269
    T_values = np.concatenate([
        np.linspace(1.0, 2.0, 8, endpoint=False),
        np.linspace(2.0, 2.6, 12, endpoint=False),   # fine grid near T_c
        np.linspace(2.6, 4.0, 8),
    ])

    # Number of parallel workers — use all performance cores on M4 Max
    n_workers = min(mp.cpu_count(), len(T_values))

    print(f"2D Ising Model MC Simulation")
    print(f"  L = {L}, N = {L*L}, J = {J}")
    print(f"  Equilibration: {eq_sweeps} sweeps, Measurement: {meas_sweeps} sweeps")
    print(f"  Temperature points: {len(T_values)}")
    print(f"  Parallel workers: {n_workers}")
    print(f"  T_c (exact) = {2.0 / np.log(1 + np.sqrt(2)):.4f}")
    print()

    # JIT warmup — run one short simulation to compile numba functions
    print("JIT compiling numba functions...", end=" ", flush=True)
    t0 = time.time()
    _, nb = build_lattice(4)
    s = init_spins(16)
    total_energy(s, nb, J)
    delta_energy(s, 0, nb, J)
    mc_sweep(s, nb, 1.0, J)
    print(f"done ({time.time() - t0:.1f}s)")

    # Build task list
    base_seed = 42
    tasks = [
        (T, L, J, eq_sweeps, meas_sweeps, num_bins, base_seed + i)
        for i, T in enumerate(T_values)
    ]

    # Run parallel
    print(f"Running {len(tasks)} temperature points in parallel...")
    t0 = time.time()
    with mp.Pool(n_workers) as pool:
        results = pool.map(simulate_temperature, tasks)
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s ({elapsed / len(tasks):.1f}s per temperature)\n")

    # Sort by temperature
    results.sort(key=lambda r: r["T"])

    # Print results table
    print(f"{'T':>8s} {'E/site':>10s} {'|M|/site':>10s} {'Cv':>10s} {'chi':>10s}")
    print("-" * 52)
    for r in results:
        print(f"{r['T']:8.3f} {r['energy']:10.4f} {r['magnetization']:10.4f} "
              f"{r['specific_heat']:10.4f} {r['susceptibility']:10.4f}")

    # Save data
    np.savez("ising_2d_results.npz",
             T=[r["T"] for r in results],
             E=[r["energy"] for r in results],
             M=[r["magnetization"] for r in results],
             Cv=[r["specific_heat"] for r in results],
             chi=[r["susceptibility"] for r in results])
    print("\nData saved to ising_2d_results.npz")

    # Plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        T_arr = [r["T"] for r in results]
        Tc = 2.0 / np.log(1 + np.sqrt(2))

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        fig.suptitle(f"2D Ising Model  L={L}  Metropolis MC", fontsize=14)

        # Energy
        ax = axes[0, 0]
        ax.errorbar(T_arr, [r["energy"] for r in results],
                     yerr=[r["energy_err"] for r in results], fmt="o-", ms=4)
        ax.axvline(Tc, color="red", ls="--", alpha=0.7, label=f"$T_c$={Tc:.3f}")
        ax.set_xlabel("T")
        ax.set_ylabel("E / site")
        ax.legend()

        # Magnetization
        ax = axes[0, 1]
        ax.errorbar(T_arr, [r["magnetization"] for r in results],
                     yerr=[r["magnetization_err"] for r in results], fmt="o-", ms=4, color="green")
        ax.axvline(Tc, color="red", ls="--", alpha=0.7, label=f"$T_c$={Tc:.3f}")
        ax.set_xlabel("T")
        ax.set_ylabel("|M| / site")
        ax.legend()

        # Specific heat
        ax = axes[1, 0]
        ax.plot(T_arr, [r["specific_heat"] for r in results], "o-", ms=4, color="orange")
        ax.axvline(Tc, color="red", ls="--", alpha=0.7, label=f"$T_c$={Tc:.3f}")
        ax.set_xlabel("T")
        ax.set_ylabel("$C_v$")
        ax.legend()

        # Susceptibility
        ax = axes[1, 1]
        ax.plot(T_arr, [r["susceptibility"] for r in results], "o-", ms=4, color="purple")
        ax.axvline(Tc, color="red", ls="--", alpha=0.7, label=f"$T_c$={Tc:.3f}")
        ax.set_xlabel("T")
        ax.set_ylabel("$\\chi$")
        ax.legend()

        plt.tight_layout()
        plt.savefig("ising_2d_phase_transition.png", dpi=150)
        print("Plot saved to ising_2d_phase_transition.png")
    except ImportError:
        print("matplotlib not available — skipping plots")


if __name__ == "__main__":
    main()
