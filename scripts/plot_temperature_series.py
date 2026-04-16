"""Plot the full temperature series from the finite-size scaling data.

Reads the raw results and plots E/site, |M|/site, C_v, chi vs T
for all system sizes L=8, 16, 32, 64.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from finite_size_scaling import (
    build_lattice, init_spins, delta_energy, mc_sweep, total_energy,
    simulate_temperature,
)
import multiprocessing as mp
import time


def main():
    J = 1.0
    eq_sweeps = 8000
    meas_sweeps = 40000
    num_bins = 20

    L_values = [8, 16, 32, 64]

    # Dense temperature grid from 1.0 to 4.0
    T_values = np.concatenate([
        np.linspace(1.0, 1.8, 6, endpoint=False),
        np.linspace(1.8, 2.6, 30, endpoint=False),   # fine near T_c
        np.linspace(2.6, 4.0, 8),
    ])

    n_workers = min(mp.cpu_count(), 16)

    print(f"Temperature series: {len(T_values)} points, L = {L_values}")
    print(f"Workers: {n_workers}")

    # JIT warmup
    _, nb = build_lattice(4)
    s = init_spins(16)
    total_energy(s, nb, J)
    delta_energy(s, 0, nb, J)
    mc_sweep(s, nb, 1.0, J)

    # Build tasks
    all_tasks = []
    seed = 7000
    for L in L_values:
        for T in T_values:
            all_tasks.append((T, L, J, eq_sweeps, meas_sweeps, num_bins, seed))
            seed += 1

    print(f"Total tasks: {len(all_tasks)}")
    t0 = time.time()
    with mp.Pool(n_workers) as pool:
        all_results = pool.map(simulate_temperature, all_tasks)
    print(f"Done in {time.time() - t0:.1f}s\n")

    # Organize by L
    data = {L: {"T": [], "E": [], "E_err": [], "M": [], "M_err": [],
                 "Cv": [], "chi": [], "U4": []}
            for L in L_values}

    for r in all_results:
        L = r["L"]
        data[L]["T"].append(r["T"])
        data[L]["E"].append(r["energy"])
        data[L]["E_err"].append(r["energy_err"])
        data[L]["M"].append(r["magnetization"])
        data[L]["M_err"].append(r["magnetization_err"])
        data[L]["Cv"].append(r["specific_heat"])
        data[L]["chi"].append(r["susceptibility"])
        data[L]["U4"].append(r["binder"])

    # Sort by T
    for L in L_values:
        idx = np.argsort(data[L]["T"])
        for key in data[L]:
            data[L][key] = np.array(data[L][key])[idx]

    # Print table for L=32
    print(f"{'T':>6s} {'E/N (L=32)':>12s} {'|M|/N':>10s} {'Cv':>10s} {'chi':>10s}")
    print("-" * 52)
    for i in range(len(data[32]["T"])):
        print(f"{data[32]['T'][i]:6.3f} {data[32]['E'][i]:12.4f} "
              f"{data[32]['M'][i]:10.4f} {data[32]['Cv'][i]:10.4f} {data[32]['chi'][i]:10.4f}")

    # ============================================================
    # Plot
    # ============================================================
    Tc = 2.0 / np.log(1 + np.sqrt(2))
    colors = {8: "#2563EB", 16: "#16A34A", 32: "#EA580C", 64: "#9333EA"}
    markers = {8: "s", 16: "D", 32: "o", 64: "^"}

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("2D Ising Model — Temperature Series (Metropolis MC)",
                 fontsize=16, fontweight="bold", y=0.98)

    panels = [
        ("E", "E_err", "Energy per site  $E/N$", "(a)"),
        ("M", "M_err", "Magnetization per site  $|M|/N$", "(b)"),
        ("Cv", None, "Specific heat  $C_v$", "(c)"),
        ("chi", None, "Susceptibility  $\\chi$", "(d)"),
    ]

    for idx, (key, err_key, ylabel, panel_label) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]

        for L in L_values:
            T_arr = data[L]["T"]
            y_arr = data[L][key]

            if err_key:
                yerr = data[L][err_key]
                ax.errorbar(T_arr, y_arr, yerr=yerr, fmt=f"{markers[L]}-",
                            ms=4, lw=1.5, color=colors[L], label=f"L={L}",
                            capsize=1.5, markeredgecolor="white", markeredgewidth=0.3)
            else:
                ax.plot(T_arr, y_arr, f"{markers[L]}-", ms=4, lw=1.5,
                        color=colors[L], label=f"L={L}",
                        markeredgecolor="white", markeredgewidth=0.3)

        # T_c line
        ax.axvline(Tc, color="#DC2626", ls="--", lw=1.8, alpha=0.7, zorder=1)

        # Phase shading
        ax.axvspan(T_arr.min(), Tc, alpha=0.03, color="#2563EB", zorder=0)
        ax.axvspan(Tc, T_arr.max(), alpha=0.03, color="#F59E0B", zorder=0)

        # T_c label
        ylo, yhi = ax.get_ylim()
        ax.text(Tc + 0.05, ylo + 0.93 * (yhi - ylo),
                f"$T_c$ = {Tc:.3f}", fontsize=9, color="#DC2626", fontweight="bold")

        ax.set_xlabel("Temperature  $T / J$", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{panel_label} {ylabel.split('$')[0].strip()}", fontsize=13, pad=8)
        ax.legend(fontsize=10, loc="best")
        ax.grid(True, alpha=0.15, zorder=0)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("ising_temperature_series.png", dpi=180, facecolor="white")
    print("\nPlot saved: ising_temperature_series.png")


if __name__ == "__main__":
    main()
