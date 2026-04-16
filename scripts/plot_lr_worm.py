#!/usr/bin/env python
"""Long-range worm MC results: 4-panel figure.

  (a) Bond density vs sigma — crossover from mean-field to SR
  (b) Loop visualization on L=6 lattice with LR bonds
  (c) Bond density vs x — LR (sigma=1.5) vs SR comparison
  (d) Return time vs system size L — scaling
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from papersim.lattice.honeycomb import build_honeycomb
from papersim.lattice.long_range import build_long_range_lattice, build_alias_tables
from papersim.simulation.state import init_state, compute_degree
from papersim.algorithms.simple_worm import seed_rng, worm_sweep_with_stats
from papersim.algorithms.long_range_worm import lr_worm_sweep_until_eulerian

N_MODEL = 1.0
THERMALIZE = 2_000
NUM_SAMPLES = 10_000
MAX_STEPS = 1_000_000
NUM_WORKERS = 14


def _run_lr_point(args):
    """Run LR worm at one (L, sigma, x) point."""
    L, sigma, x, seed = args

    base = build_honeycomb(L)
    lr = build_long_range_lattice(base, sigma=sigma)
    alias_prob, alias_idx, prop_weight = build_alias_tables(lr)

    ec, deg, du, dv, _ = init_state(lr.num_sites, lr.num_edges)
    q = np.zeros(lr.num_sites, dtype=np.int32)
    v = np.zeros(lr.num_sites, dtype=np.int8)
    rng = seed_rng(seed)

    # Thermalize
    for _ in range(THERMALIZE):
        du, dv, _, _, _, _ = lr_worm_sweep_until_eulerian(
            ec, deg, du, dv,
            lr.neighbors, lr.num_neighbors, lr.edge_of, lr.edge_sites, lr.edge_weight,
            alias_prob, alias_idx, prop_weight,
            N_MODEL, x, MAX_STEPS, q, v, rng, 2,
        )

    # Measure
    bond_arr = []
    rt_arr = []
    total_acc = 0
    total_tot = 0
    for _ in range(NUM_SAMPLES):
        du, dv, nb, rt, acc, tot = lr_worm_sweep_until_eulerian(
            ec, deg, du, dv,
            lr.neighbors, lr.num_neighbors, lr.edge_of, lr.edge_sites, lr.edge_weight,
            alias_prob, alias_idx, prop_weight,
            N_MODEL, x, MAX_STEPS, q, v, rng, 2,
        )
        if du == dv:
            bond_arr.append(nb)
            rt_arr.append(rt)
        total_acc += acc
        total_tot += tot

    collected = len(bond_arr)
    result = {
        "L": L, "sigma": sigma, "x": x,
        "num_edges": lr.num_edges,
        "collected": collected,
        "mean_bonds": np.mean(bond_arr) if bond_arr else 0.0,
        "bond_density": np.mean(bond_arr) / lr.num_edges if bond_arr else 0.0,
        "mean_rt": np.mean(rt_arr) if rt_arr else 0.0,
        "accept_ratio": total_acc / total_tot if total_tot > 0 else 0.0,
    }
    return result


def _run_sr_point(args):
    """Run SR worm at one (L, x) point for comparison."""
    L, x, seed = args

    lat = build_honeycomb(L)
    ec, deg, du, dv, _ = init_state(lat.num_sites, lat.num_edges)
    q = np.zeros(lat.num_sites, dtype=np.int32)
    v = np.zeros(lat.num_sites, dtype=np.int8)
    rng = seed_rng(seed)

    for _ in range(THERMALIZE):
        du, dv, _, _, _, _ = worm_sweep_with_stats(
            ec, deg, du, dv,
            lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
            N_MODEL, x, MAX_STEPS, q, v, rng,
        )

    bond_arr = []
    for _ in range(NUM_SAMPLES):
        du, dv, nb, _, _, _ = worm_sweep_with_stats(
            ec, deg, du, dv,
            lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
            N_MODEL, x, MAX_STEPS, q, v, rng,
        )
        if du == dv:
            bond_arr.append(nb)

    return {
        "L": L, "x": x,
        "collected": len(bond_arr),
        "bond_density": np.mean(bond_arr) / lat.num_edges if bond_arr else 0.0,
    }


def _get_snapshot(L, sigma, x, seed):
    """Get a single Eulerian loop config for visualization."""
    base = build_honeycomb(L)
    lr = build_long_range_lattice(base, sigma=sigma)
    alias_prob, alias_idx, prop_weight = build_alias_tables(lr)

    ec, deg, du, dv, _ = init_state(lr.num_sites, lr.num_edges)
    q = np.zeros(lr.num_sites, dtype=np.int32)
    v = np.zeros(lr.num_sites, dtype=np.int8)
    rng = seed_rng(seed)

    # Run until we get a non-trivial Eulerian config
    for _ in range(5000):
        du, dv, nb, _, _, _ = lr_worm_sweep_until_eulerian(
            ec, deg, du, dv,
            lr.neighbors, lr.num_neighbors, lr.edge_of, lr.edge_sites, lr.edge_weight,
            alias_prob, alias_idx, prop_weight,
            N_MODEL, x, MAX_STEPS, q, v, rng, 2,
        )
        if du == dv and nb > 5:
            break

    return lr, base, ec.copy(), deg.copy()


def _numba_warmup():
    """Pre-compile all JIT kernels."""
    base = build_honeycomb(4)
    lr = build_long_range_lattice(base, sigma=1.5)
    ap, ai, pw = build_alias_tables(lr)
    ec, deg, du, dv, _ = init_state(lr.num_sites, lr.num_edges)
    q = np.zeros(lr.num_sites, dtype=np.int32)
    v = np.zeros(lr.num_sites, dtype=np.int8)
    rng = seed_rng(0)
    for _ in range(3):
        du, dv, _, _, _, _ = lr_worm_sweep_until_eulerian(
            ec, deg, du, dv,
            lr.neighbors, lr.num_neighbors, lr.edge_of, lr.edge_sites, lr.edge_weight,
            ap, ai, pw, 1.0, 1.0, 1000, q, v, rng, 2,
        )
    # SR warmup
    lat = build_honeycomb(4)
    ec2, deg2, du2, dv2, _ = init_state(lat.num_sites, lat.num_edges)
    rng2 = seed_rng(0)
    for _ in range(3):
        du2, dv2, _, _, _, _ = worm_sweep_with_stats(
            ec2, deg2, du2, dv2,
            lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
            1.0, 1.0, 1000, q, v, rng2,
        )


def main():
    print("Warming up Numba JIT ...", end=" ", flush=True)
    t0 = time.perf_counter()
    _numba_warmup()
    print(f"done ({time.perf_counter() - t0:.1f}s)")

    # ── Panel (a): Bond density vs sigma ─────────────────────────────
    print("\n[Panel a] Bond density vs sigma (L=8, x=1.0)")
    sigmas = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    jobs_a = [(8, s, 1.0, 3000 + i) for i, s in enumerate(sigmas)]

    # ── Panel (c): Bond density vs x (LR vs SR) ─────────────────────
    print("[Panel c] Bond density vs x (LR sigma=1.5 vs SR, L=8)")
    x_vals = [0.1, 0.2, 0.4, 0.577, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    jobs_c_lr = [(8, 1.5, xv, 4000 + i) for i, xv in enumerate(x_vals)]
    jobs_c_sr = [(8, xv, 5000 + i) for i, xv in enumerate(x_vals)]

    # ── Panel (d): Return time vs L ──────────────────────────────────
    print("[Panel d] Return time vs L (sigma=1.5, x=1.0)")
    L_vals = [4, 6, 8, 10]
    jobs_d = [(Lv, 1.5, 1.0, 6000 + i) for i, Lv in enumerate(L_vals)]

    # ── Dispatch all LR jobs ─────────────────────────────────────────
    all_lr_jobs = jobs_a + jobs_c_lr + jobs_d
    all_sr_jobs = jobs_c_sr
    total = len(all_lr_jobs) + len(all_sr_jobs)
    print(f"\nDispatching {total} jobs ({len(all_lr_jobs)} LR + {len(all_sr_jobs)} SR) ...")
    t_start = time.perf_counter()

    results_a = {}
    results_c_lr = {}
    results_c_sr = {}
    results_d = {}
    done = 0

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as pool:
        lr_futures = {}
        for job in all_lr_jobs:
            f = pool.submit(_run_lr_point, job)
            lr_futures[f] = job

        sr_futures = {}
        for job in all_sr_jobs:
            f = pool.submit(_run_sr_point, job)
            sr_futures[f] = job

        for future in as_completed(list(lr_futures) + list(sr_futures)):
            done += 1
            r = future.result()
            elapsed = time.perf_counter() - t_start

            if future in lr_futures:
                job = lr_futures[future]
                L, sigma, x, _ = job
                if job in jobs_a:
                    results_a[sigma] = r
                    tag = f"a: sigma={sigma}"
                elif job in jobs_c_lr:
                    results_c_lr[x] = r
                    tag = f"c-LR: x={x}"
                else:
                    results_d[L] = r
                    tag = f"d: L={L}"
            else:
                job = sr_futures[future]
                L, x, _ = job
                results_c_sr[x] = r
                tag = f"c-SR: x={x}"

            print(f"  [{done:2d}/{total}] {tag:<20s}  "
                  f"collected={r['collected']:>5d}  {elapsed:.0f}s")

    print(f"\nAll done in {time.perf_counter() - t_start:.1f}s")

    # ── Get snapshot for panel (b) ───────────────────────────────────
    print("\nGetting loop snapshot for panel (b) ...")
    lr, base, ec_snap, deg_snap = _get_snapshot(6, 1.5, 2.0, 7777)
    nb_snap = int(np.sum(ec_snap))
    print(f"  Snapshot: {nb_snap} bonds on {lr.num_sites} sites")

    # ── Plot ─────────────────────────────────────────────────────────
    _plot(results_a, results_c_lr, results_c_sr, results_d,
          lr, base, ec_snap, deg_snap)


def _plot(results_a, results_c_lr, results_c_sr, results_d,
          lr, base, ec_snap, deg_snap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle("Long-Range Worm MC  |  O(1) Loop Model with $J(r) \\sim 1/r^{2+\\sigma}$\n"
                 f"Non-intersecting loops (degree $\\leq$ 2)  |  n={N_MODEL}",
                 fontsize=13, fontweight="bold")

    # ── (a) Bond density vs sigma ────────────────────────────────────
    ax = axes[0, 0]
    sigs = sorted(results_a.keys())
    dens_a = [results_a[s]["bond_density"] for s in sigs]
    ax.plot(sigs, dens_a, "o-", color="#2166ac", markersize=6, linewidth=1.8)
    ax.set_xlabel("Power-law exponent  $\\sigma$", fontsize=11)
    ax.set_ylabel("Bond density  $|A|/E_{\\mathrm{total}}$", fontsize=11)
    ax.set_title("(a) Bond Density vs $\\sigma$  (L=8, x=1.0)", fontsize=12)
    ax.grid(True, alpha=0.25)

    # ── (b) Loop visualization ───────────────────────────────────────
    ax = axes[0, 1]
    pos = lr.positions
    n_sr = base.num_edges

    # Draw all lattice sites
    sub0 = lr.sublattice == 0
    sub1 = lr.sublattice == 1
    ax.scatter(pos[sub0, 0], pos[sub0, 1], c="lightgray", s=20, zorder=1)
    ax.scatter(pos[sub1, 0], pos[sub1, 1], c="lightgray", s=20, zorder=1,
               marker="s")

    # Draw occupied SR bonds
    sr_lines = []
    for e in range(n_sr):
        if ec_snap[e] == 1:
            a, b = lr.edge_sites[e]
            sr_lines.append([(pos[a, 0], pos[a, 1]), (pos[b, 0], pos[b, 1])])
    if sr_lines:
        lc_sr = LineCollection(sr_lines, colors="#2166ac", linewidths=2.0, zorder=2)
        ax.add_collection(lc_sr)

    # Draw occupied LR bonds (curved arcs)
    lr_lines = []
    for e in range(n_sr, lr.num_edges):
        if ec_snap[e] == 1:
            a, b = lr.edge_sites[e]
            lr_lines.append([(pos[a, 0], pos[a, 1]), (pos[b, 0], pos[b, 1])])
    if lr_lines:
        lc_lr = LineCollection(lr_lines, colors="#d6604d", linewidths=1.2,
                               linestyle="--", alpha=0.7, zorder=2)
        ax.add_collection(lc_lr)

    # Highlight occupied sites
    occ_sites = set()
    for e in range(lr.num_edges):
        if ec_snap[e] == 1:
            occ_sites.add(int(lr.edge_sites[e, 0]))
            occ_sites.add(int(lr.edge_sites[e, 1]))
    if occ_sites:
        occ_idx = list(occ_sites)
        ax.scatter(pos[occ_idx, 0], pos[occ_idx, 1], c="black", s=30, zorder=3)

    nb_snap = int(np.sum(ec_snap))
    n_sr_occ = int(np.sum(ec_snap[:n_sr]))
    n_lr_occ = nb_snap - n_sr_occ
    ax.set_title(f"(b) Loop Config (L=6, $\\sigma$=1.5)\n"
                 f"{nb_snap} bonds ({n_sr_occ} SR + {n_lr_occ} LR)",
                 fontsize=11)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="#2166ac", linewidth=2, label="SR bond"),
        Line2D([0], [0], color="#d6604d", linewidth=1.2, linestyle="--",
               label="LR bond"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=9)

    # ── (c) Bond density vs x: LR vs SR ─────────────────────────────
    ax = axes[1, 0]
    x_lr = sorted(results_c_lr.keys())
    dens_lr = [results_c_lr[xv]["bond_density"] for xv in x_lr]
    x_sr = sorted(results_c_sr.keys())
    dens_sr = [results_c_sr[xv]["bond_density"] for xv in x_sr]

    ax.plot(x_lr, dens_lr, "o-", color="#d6604d", markersize=5, linewidth=1.5,
            label="LR ($\\sigma$=1.5)")
    ax.plot(x_sr, dens_sr, "s--", color="#2166ac", markersize=5, linewidth=1.5,
            label="SR only")
    ax.axhline(y=2/3, color="gray", ls=":", alpha=0.5, label="FPL 2/3")
    ax.set_xlabel("Bond weight  x", fontsize=11)
    ax.set_ylabel("Bond density  $|A|/E$", fontsize=11)
    ax.set_title("(c) Bond Density: LR vs SR  (L=8)", fontsize=12)
    ax.set_xscale("log")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    # ── (d) Return time vs L ─────────────────────────────────────────
    ax = axes[1, 1]
    Ls = sorted(results_d.keys())
    rts = [results_d[Lv]["mean_rt"] for Lv in Ls]
    ax.plot(Ls, rts, "^-", color="#1b7837", markersize=7, linewidth=1.8)
    ax.set_xlabel("System size  L", fontsize=11)
    ax.set_ylabel("Mean return time  (steps)", fontsize=11)
    ax.set_title("(d) Return Time Scaling ($\\sigma$=1.5, x=1.0)", fontsize=12)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    # Annotate points
    for Lv, rt in zip(Ls, rts):
        ax.annotate(f"L={Lv}\nrt={rt:.0f}",
                    (Lv, rt), textcoords="offset points",
                    xytext=(10, 5), fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    outdir = os.path.join(os.path.dirname(__file__), "..", "output_dir")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "lr_worm_results.png")
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    print(f"\nPlot saved to {outpath}")


if __name__ == "__main__":
    main()
