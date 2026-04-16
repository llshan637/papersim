#!/usr/bin/env python
"""Test 1: Loop length vs weight x on L=10 honeycomb.
   Test 2: FPL limit acceptance ratio on L=10 honeycomb.

Fully parallel across x values using ProcessPoolExecutor (M4 Max, 16 cores).
Thermalization: 5000 sweeps.  Production: 30000 samples.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from papersim.lattice.honeycomb import build_honeycomb
from papersim.lattice.topology import count_components, component_sizes
from papersim.simulation.state import init_state, compute_degree
from papersim.algorithms.simple_worm import seed_rng, worm_sweep_with_stats

# ── Global constants ──────────────────────────────────────────────────
L = 10
N_MODEL = 1.0            # O(n) parameter
THERMALIZE = 5_000
NUM_SAMPLES = 30_000
MAX_STEPS = 1_000_000     # per sweep
NUM_WORKERS = 14          # leave 2 cores for OS / plotting


# ── Worker: single x-value scan ──────────────────────────────────────

def _run_single_x(args):
    """Run thermalization + production for one x value.

    Returns a dict with all observables.
    Called in a child process — reimports Numba-compiled code from cache.
    """
    x, seed, mode = args

    lat = build_honeycomb(L)
    edge_config, degree, du, dv, _ = init_state(lat.num_sites, lat.num_edges)
    queue = np.zeros(lat.num_sites, dtype=np.int32)
    visited = np.zeros(lat.num_sites, dtype=np.int8)
    rng = seed_rng(seed)

    total_accepted = 0
    total_steps = 0
    bond_arr = []
    loop_arr = []
    len_arr = []
    rt_arr = []
    sizes_buf = np.zeros(lat.num_sites, dtype=np.int32)

    for i in range(THERMALIZE + NUM_SAMPLES):
        du, dv, nb, rt, acc, tot = worm_sweep_with_stats(
            edge_config, degree, du, dv,
            lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
            N_MODEL, x, MAX_STEPS, queue, visited, rng,
        )
        if du != dv:
            continue  # didn't close — rare at moderate x

        if i < THERMALIZE:
            continue

        total_bonds = int(np.sum(edge_config))
        total_accepted += acc
        total_steps += tot
        bond_arr.append(total_bonds)
        rt_arr.append(rt)

        if mode == "loops" and total_bonds > 0:
            nl = count_components(
                edge_config, lat.neighbors, lat.num_neighbors,
                lat.edge_of, degree, queue, visited,
            )
            loop_arr.append(nl)
            len_arr.append(total_bonds / nl if nl > 0 else 0.0)
        elif mode == "loops":
            loop_arr.append(0)
            len_arr.append(0.0)

    result = {
        "x": x,
        "mode": mode,
        "collected": len(bond_arr),
        "mean_bonds": np.mean(bond_arr) if bond_arr else 0.0,
        "std_bonds": np.std(bond_arr) / np.sqrt(max(len(bond_arr), 1)) if bond_arr else 0.0,
        "bond_density": np.mean(bond_arr) / lat.num_edges if bond_arr else 0.0,
    }

    if mode == "loops":
        result["mean_loops"] = np.mean(loop_arr) if loop_arr else 0.0
        result["mean_len"] = np.mean(len_arr) if len_arr else 0.0
        result["std_len"] = np.std(len_arr) / np.sqrt(max(len(len_arr), 1)) if len_arr else 0.0

    if mode == "fpl":
        result["accept_ratio"] = total_accepted / total_steps if total_steps > 0 else 0.0
        result["mean_rt"] = np.mean(rt_arr) if rt_arr else 0.0
        result["std_rt"] = np.std(rt_arr) / np.sqrt(max(len(rt_arr), 1)) if rt_arr else 0.0

    return result


# ── Warmup: trigger Numba compilation in main process ─────────────────

def _numba_warmup():
    """JIT-compile all Numba kernels before forking workers."""
    lat = build_honeycomb(4)
    ec, deg, du, dv, _ = init_state(lat.num_sites, lat.num_edges)
    q = np.zeros(lat.num_sites, dtype=np.int32)
    v = np.zeros(lat.num_sites, dtype=np.int8)
    rng = seed_rng(0)
    for _ in range(5):
        du, dv, _, _, _, _ = worm_sweep_with_stats(
            ec, deg, du, dv,
            lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
            1.0, 1.0, 1000, q, v, rng,
        )
    if du == dv:
        count_components(ec, lat.neighbors, lat.num_neighbors, lat.edge_of, deg, q, v)


# ── Main ──────────────────────────────────────────────────────────────

def main():
    print("Warming up Numba JIT cache ...", end=" ", flush=True)
    t0 = time.perf_counter()
    _numba_warmup()
    print(f"done ({time.perf_counter() - t0:.1f}s)")

    lat = build_honeycomb(L)
    print(f"\nLattice: honeycomb L={L}  ({lat.num_sites} sites, {lat.num_edges} edges)")
    print(f"O(n) parameter: n={N_MODEL}")
    print(f"Thermalization: {THERMALIZE}  |  Production samples: {NUM_SAMPLES}")
    print(f"Workers: {NUM_WORKERS} (M4 Max)\n")

    # ── Build job list ────────────────────────────────────────────────
    # Test 1: loop length scan
    x_loop = [0.1, 0.2, 0.3, 0.4, 0.577, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0]
    jobs_loop = [(x, 1000 + i, "loops") for i, x in enumerate(x_loop)]

    # Test 2: FPL acceptance
    x_fpl = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
    jobs_fpl = [(x, 2000 + i, "fpl") for i, x in enumerate(x_fpl)]

    all_jobs = jobs_loop + jobs_fpl
    print(f"Dispatching {len(all_jobs)} jobs ({len(jobs_loop)} loop-scan + {len(jobs_fpl)} FPL) ...")
    t_start = time.perf_counter()

    results_loop = {}
    results_fpl = {}
    done_count = 0

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as pool:
        futures = {pool.submit(_run_single_x, job): job for job in all_jobs}
        for future in as_completed(futures):
            done_count += 1
            r = future.result()
            tag = "loop" if r["mode"] == "loops" else "fpl"
            if r["mode"] == "loops":
                results_loop[r["x"]] = r
            else:
                results_fpl[r["x"]] = r
            elapsed = time.perf_counter() - t_start
            print(f"  [{done_count:2d}/{len(all_jobs)}] {tag:>4s} x={r['x']:<8.3f}  "
                  f"collected={r['collected']:>5d}  elapsed={elapsed:.0f}s")

    total_time = time.perf_counter() - t_start
    print(f"\nAll jobs complete in {total_time:.1f}s\n")

    # ── Print Test 1 results ──────────────────────────────────────────
    print("=" * 75)
    print(f"  TEST 1: Loop Length vs Weight x   (L={L}, n={N_MODEL})")
    print("=" * 75)
    print(f"  {'x':>8s} | {'<bonds>':>10s} | {'<loops>':>8s} | {'<loop_len>':>12s} | {'bond_dens':>10s}")
    print("  " + "-" * 62)

    sorted_loop = sorted(results_loop.items())
    loop_table = []
    for x, r in sorted_loop:
        ml = r.get("mean_len", 0)
        sl = r.get("std_len", 0)
        print(f"  {x:8.3f} | {r['mean_bonds']:10.2f} | {r['mean_loops']:8.2f} "
              f"| {ml:7.2f}+/-{sl:.2f} | {r['bond_density']:10.4f}")
        loop_table.append((x, r["mean_bonds"], r.get("mean_loops", 0),
                           ml, r["bond_density"]))

    print(f"\n  FPL prediction: bond density -> 2/3 = {2/3:.4f}")

    # ── Print Test 2 results ──────────────────────────────────────────
    print()
    print("=" * 80)
    print(f"  TEST 2: FPL Acceptance Ratio   (L={L}, n={N_MODEL})")
    print("=" * 80)
    print(f"  {'x':>8s} | {'accept_ratio':>12s} | {'<bonds>':>10s} | {'bond_dens':>10s} | {'<return_T>':>14s}")
    print("  " + "-" * 68)

    sorted_fpl = sorted(results_fpl.items())
    fpl_table = []
    for x, r in sorted_fpl:
        ar = r.get("accept_ratio", 0)
        mrt = r.get("mean_rt", 0)
        srt = r.get("std_rt", 0)
        print(f"  {x:8.1f} | {ar:12.6f} | {r['mean_bonds']:10.1f} "
              f"| {r['bond_density']:10.4f} | {mrt:9.1f}+/-{srt:.1f}")
        fpl_table.append((x, ar, r["mean_bonds"], r["bond_density"], mrt))

    print(f"\n  As x -> inf:")
    print(f"    bond density -> 2/3  |  acceptance -> 0  |  return time -> inf")
    print(f"    => Algorithm 2 (rejection-free FPL worm) needed for x=inf")

    # ── Save data ─────────────────────────────────────────────────────
    _save_results(loop_table, fpl_table, sorted_loop, sorted_fpl)

    # ── Plots ─────────────────────────────────────────────────────────
    _plot(loop_table, fpl_table)


def _save_results(loop_table, fpl_table, sorted_loop, sorted_fpl):
    """Save raw results to .npz and human-readable .csv."""
    outdir = os.path.join(os.path.dirname(__file__), "..", "output_dir")
    os.makedirs(outdir, exist_ok=True)

    # ── NPZ (full precision, machine-readable) ───────────────────────
    loop_arr = np.array(loop_table, dtype=np.float64)  # (N, 5): x, bonds, loops, len, dens
    fpl_arr = np.array(fpl_table, dtype=np.float64)    # (N, 5): x, acc, bonds, dens, rt

    # Also save per-point error bars from the raw dicts
    loop_std_len = np.array([r.get("std_len", 0) for _, r in sorted_loop])
    loop_std_bonds = np.array([r.get("std_bonds", 0) for _, r in sorted_loop])
    fpl_std_rt = np.array([r.get("std_rt", 0) for _, r in sorted_fpl])
    fpl_collected = np.array([r.get("collected", 0) for _, r in sorted_fpl])

    npz_path = os.path.join(outdir, "worm_mc_results.npz")
    np.savez(
        npz_path,
        # metadata
        L=L, n=N_MODEL, thermalize=THERMALIZE, num_samples=NUM_SAMPLES,
        # test 1
        loop_data=loop_arr,
        loop_columns=np.array(["x", "mean_bonds", "mean_loops", "mean_loop_len", "bond_density"]),
        loop_std_len=loop_std_len,
        loop_std_bonds=loop_std_bonds,
        # test 2
        fpl_data=fpl_arr,
        fpl_columns=np.array(["x", "accept_ratio", "mean_bonds", "bond_density", "mean_return_time"]),
        fpl_std_rt=fpl_std_rt,
        fpl_collected=fpl_collected,
    )
    print(f"\n  Data saved to {npz_path}")

    # ── CSV (human-readable) ─────────────────────────────────────────
    csv1 = os.path.join(outdir, "test1_loop_length.csv")
    with open(csv1, "w") as f:
        f.write(f"# Worm MC Test 1: Loop length vs x  (L={L}, n={N_MODEL}, therm={THERMALIZE}, samples={NUM_SAMPLES})\n")
        f.write("x,mean_bonds,std_bonds,mean_loops,mean_loop_len,std_loop_len,bond_density\n")
        for (x, r), sl, sb in zip(sorted_loop, loop_std_len, loop_std_bonds):
            f.write(f"{x},{r['mean_bonds']:.4f},{sb:.4f},{r.get('mean_loops',0):.4f},"
                    f"{r.get('mean_len',0):.4f},{sl:.4f},{r['bond_density']:.6f}\n")
    print(f"  Data saved to {csv1}")

    csv2 = os.path.join(outdir, "test2_fpl_acceptance.csv")
    with open(csv2, "w") as f:
        f.write(f"# Worm MC Test 2: FPL acceptance  (L={L}, n={N_MODEL}, therm={THERMALIZE}, samples={NUM_SAMPLES})\n")
        f.write("x,accept_ratio,mean_bonds,bond_density,mean_return_time,std_return_time,collected\n")
        for (x, r), srt, col in zip(sorted_fpl, fpl_std_rt, fpl_collected):
            f.write(f"{x},{r.get('accept_ratio',0):.8f},{r['mean_bonds']:.4f},"
                    f"{r['bond_density']:.6f},{r.get('mean_rt',0):.2f},{srt:.2f},{col}\n")
    print(f"  Data saved to {csv2}")


def _plot(loop_table, fpl_table):
    """Generate publication-quality 4-panel figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Worm MC on Honeycomb  L={L},  n={N_MODEL}\n"
                 f"({THERMALIZE} therm + {NUM_SAMPLES} samples per point)",
                 fontsize=14, fontweight="bold")

    x1 = [r[0] for r in loop_table]
    bonds1 = [r[1] for r in loop_table]
    loops1 = [r[2] for r in loop_table]
    lens1 = [r[3] for r in loop_table]
    dens1 = [r[4] for r in loop_table]

    x2 = [r[0] for r in fpl_table]
    acc2 = [r[1] for r in fpl_table]
    rt2 = [r[4] for r in fpl_table]
    dens2 = [r[3] for r in fpl_table]

    # (a) Average loop length
    ax = axes[0, 0]
    ax.plot(x1, lens1, "o-", color="#2166ac", markersize=5, linewidth=1.5)
    ax.set_xlabel("Bond weight  x", fontsize=11)
    ax.set_ylabel("Average loop length  (edges)", fontsize=11)
    ax.set_title("(a) Loop Length vs Weight", fontsize=12)
    ax.set_xscale("log")
    ax.grid(True, alpha=0.25)
    ax.axvline(x=1/3**0.5, color="gray", ls=":", alpha=0.6, label=f"$x_c$ = 1/$\\sqrt{{3}}$")
    ax.legend(fontsize=9)

    # (b) Bond density
    ax = axes[0, 1]
    ax.plot(x1, dens1, "s-", color="#b2182b", markersize=5, linewidth=1.5)
    ax.axhline(y=2/3, color="gray", ls="--", alpha=0.6, label="FPL limit  2/3")
    ax.axvline(x=1/3**0.5, color="gray", ls=":", alpha=0.6, label=f"$x_c$ = 1/$\\sqrt{{3}}$")
    ax.set_xlabel("Bond weight  x", fontsize=11)
    ax.set_ylabel("Bond density  |A|/E", fontsize=11)
    ax.set_title("(b) Bond Density vs Weight", fontsize=12)
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 0.72)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    # (c) Acceptance ratio
    ax = axes[1, 0]
    # Filter out zeros for log scale
    x2f = [xi for xi, a in zip(x2, acc2) if a > 0]
    a2f = [a for a in acc2 if a > 0]
    ax.plot(x2f, a2f, "D-", color="#e66101", markersize=5, linewidth=1.5)
    ax.set_xlabel("Bond weight  x", fontsize=11)
    ax.set_ylabel("Acceptance ratio", fontsize=11)
    ax.set_title("(c) Acceptance Ratio", fontsize=12)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25, which="both")
    # Fit power law a ~ 1/x for large x
    if len(x2f) >= 4:
        large = [(xi, ai) for xi, ai in zip(x2f, a2f) if xi >= 5]
        if len(large) >= 2:
            xfit = np.array([p[0] for p in large])
            afit = np.array([p[1] for p in large])
            slope = np.polyfit(np.log(xfit), np.log(afit), 1)[0]
            ax.text(0.05, 0.05, f"slope ~ {slope:.2f}",
                    transform=ax.transAxes, fontsize=10, color="#e66101")

    # (d) Return time
    ax = axes[1, 1]
    ax.plot(x2, rt2, "^-", color="#1b7837", markersize=5, linewidth=1.5)
    ax.set_xlabel("Bond weight  x", fontsize=11)
    ax.set_ylabel("Mean return time  (steps)", fontsize=11)
    ax.set_title("(d) Worm Return Time", fontsize=12)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25, which="both")
    # Fit power law
    if len(x2) >= 4:
        large = [(xi, ti) for xi, ti in zip(x2, rt2) if xi >= 5]
        if len(large) >= 2:
            xfit = np.array([p[0] for p in large])
            tfit = np.array([p[1] for p in large])
            slope = np.polyfit(np.log(xfit), np.log(tfit), 1)[0]
            ax.text(0.05, 0.90, f"slope ~ {slope:.2f}",
                    transform=ax.transAxes, fontsize=10, color="#1b7837")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    outpath = "worm_mc_tests.png"
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    print(f"\n  Plot saved to {outpath}")


if __name__ == "__main__":
    main()
