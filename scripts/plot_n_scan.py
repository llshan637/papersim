#!/usr/bin/env python
"""O(n) loop model: results across n = 0, 0.5, 1.0, 1.5, 2.0

Runs SR and LR worm in parallel for each n value.
Produces a 6-panel figure:
  (a) Bond density vs n  (SR, L=8, x=1.0)
  (b) Bond density vs n  (LR sigma=1.5, L=8, x=1.0)
  (c) Bond density vs x  for each n  (SR, L=8)
  (d) Bond density vs x  for each n  (LR sigma=1.5, L=8)
  (e) Mean return time vs n  (SR and LR)
  (f) Loop snapshot comparison: n=0.5 vs n=2.0  (SR, L=6)
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from papersim.lattice.honeycomb import build_honeycomb
from papersim.lattice.long_range import build_long_range_lattice, build_alias_tables
from papersim.simulation.state import init_state
from papersim.algorithms.simple_worm import seed_rng, run_worm_sampling
from papersim.algorithms.long_range_worm import lr_run_sampling

THERMALIZE = 2_000
NUM_SAMPLES = 10_000
MAX_STEPS = 1_000_000
NUM_WORKERS = 14


def _run_sr(args):
    """SR worm at one (L, n, x) point."""
    L, n, x, seed = args
    lat = build_honeycomb(L)
    ec, deg, du, dv, _ = init_state(lat.num_sites, lat.num_edges)
    q = np.zeros(lat.num_sites, dtype=np.int32)
    v = np.zeros(lat.num_sites, dtype=np.int8)
    rng = seed_rng(seed)

    # Thermalize
    bc_th = np.zeros(THERMALIZE, dtype=np.int32)
    rt_th = np.zeros(THERMALIZE, dtype=np.int32)
    run_worm_sampling(
        ec, deg,
        lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
        n, x, THERMALIZE, MAX_STEPS, q, v, rng, bc_th, rt_th,
    )

    # Measure
    bc = np.zeros(NUM_SAMPLES, dtype=np.int32)
    rt = np.zeros(NUM_SAMPLES, dtype=np.int32)
    collected = run_worm_sampling(
        ec, deg,
        lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
        n, x, NUM_SAMPLES, MAX_STEPS, q, v, rng, bc, rt,
    )
    return {
        "L": L, "n": n, "x": x, "type": "SR",
        "num_edges": lat.num_edges,
        "collected": collected,
        "mean_bonds": float(np.mean(bc[:collected])) if collected > 0 else 0.0,
        "bond_density": float(np.mean(bc[:collected])) / lat.num_edges if collected > 0 else 0.0,
        "mean_rt": float(np.mean(rt[:collected])) if collected > 0 else 0.0,
    }


def _run_lr(args):
    """LR worm at one (L, n, x, sigma) point."""
    L, n, x, sigma, seed = args
    base = build_honeycomb(L)
    lr = build_long_range_lattice(base, sigma=sigma)
    ap, ai, pw = build_alias_tables(lr)
    ec, deg, du, dv, _ = init_state(lr.num_sites, lr.num_edges)
    q = np.zeros(lr.num_sites, dtype=np.int32)
    v = np.zeros(lr.num_sites, dtype=np.int8)
    rng = seed_rng(seed)

    # Thermalize
    bc_th = np.zeros(THERMALIZE, dtype=np.int32)
    rt_th = np.zeros(THERMALIZE, dtype=np.int32)
    lr_run_sampling(
        ec, deg,
        lr.neighbors, lr.num_neighbors, lr.edge_of, lr.edge_sites, lr.edge_weight,
        ap, ai, pw,
        n, x, THERMALIZE, MAX_STEPS, q, v, rng, 2, bc_th, rt_th,
    )

    # Measure
    bc = np.zeros(NUM_SAMPLES, dtype=np.int32)
    rt = np.zeros(NUM_SAMPLES, dtype=np.int32)
    collected = lr_run_sampling(
        ec, deg,
        lr.neighbors, lr.num_neighbors, lr.edge_of, lr.edge_sites, lr.edge_weight,
        ap, ai, pw,
        n, x, NUM_SAMPLES, MAX_STEPS, q, v, rng, 2, bc, rt,
    )
    return {
        "L": L, "n": n, "x": x, "sigma": sigma, "type": "LR",
        "num_edges": lr.num_edges,
        "collected": collected,
        "mean_bonds": float(np.mean(bc[:collected])) if collected > 0 else 0.0,
        "bond_density": float(np.mean(bc[:collected])) / lr.num_edges if collected > 0 else 0.0,
        "mean_rt": float(np.mean(rt[:collected])) if collected > 0 else 0.0,
    }


def _get_sr_snapshot(L, n, x, seed):
    """Get an Eulerian config for visualization."""
    lat = build_honeycomb(L)
    ec, deg, du, dv, _ = init_state(lat.num_sites, lat.num_edges)
    q = np.zeros(lat.num_sites, dtype=np.int32)
    v = np.zeros(lat.num_sites, dtype=np.int8)
    rng = seed_rng(seed)

    bc = np.zeros(5000, dtype=np.int32)
    rt = np.zeros(5000, dtype=np.int32)
    run_worm_sampling(
        ec, deg,
        lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
        n, x, 5000, MAX_STEPS, q, v, rng, bc, rt,
    )
    return lat, ec.copy()


def _numba_warmup():
    """Pre-compile all JIT kernels."""
    base = build_honeycomb(4)
    lr = build_long_range_lattice(base, sigma=1.5)
    ap, ai, pw = build_alias_tables(lr)
    ec, deg, du, dv, _ = init_state(lr.num_sites, lr.num_edges)
    q = np.zeros(lr.num_sites, dtype=np.int32)
    v = np.zeros(lr.num_sites, dtype=np.int8)
    rng = seed_rng(0)
    bc = np.zeros(10, dtype=np.int32)
    rt = np.zeros(10, dtype=np.int32)
    lr_run_sampling(
        ec, deg,
        lr.neighbors, lr.num_neighbors, lr.edge_of, lr.edge_sites, lr.edge_weight,
        ap, ai, pw, 1.0, 1.0, 10, 1000, q, v, rng, 2, bc, rt,
    )
    lat = build_honeycomb(4)
    ec2, deg2, du2, dv2, _ = init_state(lat.num_sites, lat.num_edges)
    rng2 = seed_rng(0)
    bc2 = np.zeros(10, dtype=np.int32)
    rt2 = np.zeros(10, dtype=np.int32)
    run_worm_sampling(
        ec2, deg2,
        lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
        1.0, 1.0, 10, 1000, q, v, rng2, bc2, rt2,
    )


def main():
    print("Warming up Numba JIT ...", end=" ", flush=True)
    t0 = time.perf_counter()
    _numba_warmup()
    print(f"done ({time.perf_counter() - t0:.1f}s)")

    n_vals = [0.5, 1.0, 1.5, 2.0]
    x_scan = [0.1, 0.3, 0.577, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    L = 8
    sigma = 1.5
    seed_base = 10000

    # ── Build all jobs ──────────────────────────────────────────────
    sr_jobs = []
    lr_jobs = []
    job_tags = {}

    # Panel (a)/(b)/(e): one point per n at x=1.0
    for i, n in enumerate(n_vals):
        sr_j = (L, n, 1.0, seed_base + i)
        lr_j = (L, n, 1.0, sigma, seed_base + 100 + i)
        sr_jobs.append(sr_j)
        lr_jobs.append(lr_j)
        job_tags[id(sr_j)] = f"SR n={n}"
        job_tags[id(lr_j)] = f"LR n={n}"

    # Panel (c)/(d): x-scan for each n
    for i, n in enumerate(n_vals):
        for j, xv in enumerate(x_scan):
            if xv == 1.0:
                continue  # already have this from above
            sr_j = (L, n, xv, seed_base + 200 + i * 20 + j)
            lr_j = (L, n, xv, sigma, seed_base + 400 + i * 20 + j)
            sr_jobs.append(sr_j)
            lr_jobs.append(lr_j)
            job_tags[id(sr_j)] = f"SR n={n} x={xv}"
            job_tags[id(lr_j)] = f"LR n={n} x={xv}"

    total = len(sr_jobs) + len(lr_jobs)
    print(f"\nDispatching {total} jobs ({len(sr_jobs)} SR + {len(lr_jobs)} LR) "
          f"across {NUM_WORKERS} workers ...")
    t_start = time.perf_counter()

    all_results = []
    done = 0

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as pool:
        futures = {}
        for j in sr_jobs:
            f = pool.submit(_run_sr, j)
            futures[f] = job_tags.get(id(j), f"SR n={j[1]} x={j[2]}")
        for j in lr_jobs:
            f = pool.submit(_run_lr, j)
            futures[f] = job_tags.get(id(j), f"LR n={j[1]} x={j[2]}")

        for future in as_completed(futures):
            done += 1
            r = future.result()
            all_results.append(r)
            tag = futures[future]
            elapsed = time.perf_counter() - t_start
            print(f"  [{done:3d}/{total}] {tag:<22s}  "
                  f"collected={r['collected']:>5d}  {elapsed:.0f}s")

    print(f"\nAll {total} jobs done in {time.perf_counter() - t_start:.1f}s")

    # Get snapshots for panel (f)
    print("\nGetting loop snapshots ...")
    lat_05, ec_05 = _get_sr_snapshot(6, 0.5, 1.0, 8888)
    lat_20, ec_20 = _get_sr_snapshot(6, 2.0, 1.0, 9999)
    print(f"  n=0.5: {int(np.sum(ec_05))} bonds   n=2.0: {int(np.sum(ec_20))} bonds")

    _plot(all_results, n_vals, x_scan, lat_05, ec_05, lat_20, ec_20)


def _plot(results, n_vals, x_scan, lat_05, ec_05, lat_20, ec_20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    # Organize results
    sr = [r for r in results if r["type"] == "SR"]
    lr = [r for r in results if r["type"] == "LR"]

    def lookup(data, n, x):
        for r in data:
            if abs(r["n"] - n) < 0.01 and abs(r["x"] - x) < 0.01:
                return r
        return None

    colors_n = {0.0: "#e41a1c", 0.5: "#ff7f00", 1.0: "#4daf4a",
                1.5: "#377eb8", 2.0: "#984ea3"}
    labels_n = {0.0: "n=0 (SAW)", 0.5: "n=0.5", 1.0: "n=1 (perc)",
                1.5: "n=1.5", 2.0: "n=2 (Ising)"}

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("O(n) Loop Model: Worm Monte Carlo across n = 0, 0.5, 1.0, 1.5, 2.0\n"
                 "Honeycomb lattice L=8  |  Non-intersecting loops (degree $\\leq$ 2)",
                 fontsize=14, fontweight="bold")

    # ── (a) Bond density vs n — SR ──────────────────────────────────
    ax = axes[0, 0]
    ns = sorted(n_vals)
    dens_sr = []
    for n in ns:
        r = lookup(sr, n, 1.0)
        dens_sr.append(r["bond_density"] if r and r["collected"] > 0 else np.nan)
    ax.plot(ns, dens_sr, "o-", color="#2166ac", markersize=7, linewidth=2)
    for n, d in zip(ns, dens_sr):
        if not np.isnan(d):
            ax.annotate(f"{d:.3f}", (n, d), textcoords="offset points",
                        xytext=(8, 5), fontsize=8)
    ax.set_xlabel("Loop fugacity  n", fontsize=11)
    ax.set_ylabel("Bond density  $|A|/E$", fontsize=11)
    ax.set_title("(a) SR Bond Density vs n  (x=1.0)", fontsize=12)
    ax.grid(True, alpha=0.25)

    # ── (b) Bond density vs n — LR ─────────────────────────────────
    ax = axes[0, 1]
    dens_lr = []
    for n in ns:
        r = lookup(lr, n, 1.0)
        dens_lr.append(r["bond_density"] if r and r["collected"] > 0 else np.nan)
    ax.plot(ns, dens_lr, "s-", color="#d6604d", markersize=7, linewidth=2)
    for n, d in zip(ns, dens_lr):
        if not np.isnan(d):
            ax.annotate(f"{d:.4f}", (n, d), textcoords="offset points",
                        xytext=(8, 5), fontsize=8)
    ax.set_xlabel("Loop fugacity  n", fontsize=11)
    ax.set_ylabel("Bond density  $|A|/E_{\\mathrm{total}}$", fontsize=11)
    ax.set_title("(b) LR Bond Density vs n  ($\\sigma$=1.5, x=1.0)", fontsize=12)
    ax.grid(True, alpha=0.25)

    # ── (c) Bond density vs x — SR, all n ──────────────────────────
    ax = axes[1, 0]
    for n in n_vals:
        xs = sorted(x_scan)
        ds = []
        for xv in xs:
            r = lookup(sr, n, xv)
            ds.append(r["bond_density"] if r and r["collected"] > 0 else np.nan)
        ax.plot(xs, ds, "o-", color=colors_n[n], markersize=4, linewidth=1.5,
                label=labels_n[n])
    ax.axhline(y=2/3, color="gray", ls=":", alpha=0.4, label="FPL 2/3")
    ax.set_xscale("log")
    ax.set_xlabel("Bond weight  x", fontsize=11)
    ax.set_ylabel("Bond density  $|A|/E$", fontsize=11)
    ax.set_title("(c) SR: Bond Density vs x", fontsize=12)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.25)

    # ── (d) Bond density vs x — LR, all n ──────────────────────────
    ax = axes[1, 1]
    for n in n_vals:
        xs = sorted(x_scan)
        ds = []
        for xv in xs:
            r = lookup(lr, n, xv)
            ds.append(r["bond_density"] if r and r["collected"] > 0 else np.nan)
        ax.plot(xs, ds, "s-", color=colors_n[n], markersize=4, linewidth=1.5,
                label=labels_n[n])
    ax.set_xscale("log")
    ax.set_xlabel("Bond weight  x", fontsize=11)
    ax.set_ylabel("Bond density  $|A|/E_{\\mathrm{total}}$", fontsize=11)
    ax.set_title("(d) LR ($\\sigma$=1.5): Bond Density vs x", fontsize=12)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.25)

    # ── (e) Return time vs n — SR and LR ───────────────────────────
    ax = axes[0, 2]
    rt_sr = []
    rt_lr = []
    for n in ns:
        r_s = lookup(sr, n, 1.0)
        r_l = lookup(lr, n, 1.0)
        rt_sr.append(r_s["mean_rt"] if r_s and r_s["collected"] > 0 else np.nan)
        rt_lr.append(r_l["mean_rt"] if r_l and r_l["collected"] > 0 else np.nan)
    ax.plot(ns, rt_sr, "o-", color="#2166ac", markersize=7, linewidth=2, label="SR")
    ax.plot(ns, rt_lr, "s-", color="#d6604d", markersize=7, linewidth=2, label="LR ($\\sigma$=1.5)")
    ax.set_xlabel("Loop fugacity  n", fontsize=11)
    ax.set_ylabel("Mean return time  (steps)", fontsize=11)
    ax.set_title("(e) Return Time vs n  (x=1.0, L=8)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    # ── (f) Snapshots: n=0.5 vs n=2.0 ──────────────────────────────
    ax = axes[1, 2]
    pos = lat_05.positions
    ns_e = lat_05.num_edges

    # Draw n=0.5 bonds (left half)
    offset_x = 0.0
    sub0 = lat_05.sublattice == 0
    sub1 = lat_05.sublattice == 1
    ax.scatter(pos[sub0, 0] + offset_x, pos[sub0, 1], c="lightgray", s=12, zorder=1)
    ax.scatter(pos[sub1, 0] + offset_x, pos[sub1, 1], c="lightgray", s=12, zorder=1, marker="s")

    lines_05 = []
    for e in range(ns_e):
        if ec_05[e] == 1:
            a, b = lat_05.edge_sites[e]
            lines_05.append([(pos[a, 0] + offset_x, pos[a, 1]),
                             (pos[b, 0] + offset_x, pos[b, 1])])
    if lines_05:
        lc = LineCollection(lines_05, colors="#ff7f00", linewidths=1.8, zorder=2)
        ax.add_collection(lc)

    # Draw n=2.0 bonds (right half)
    gap = np.ptp(pos[:, 0]) + 2.0
    pos2 = lat_20.positions
    ax.scatter(pos2[sub0, 0] + gap, pos2[sub0, 1], c="lightgray", s=12, zorder=1)
    ax.scatter(pos2[sub1, 0] + gap, pos2[sub1, 1], c="lightgray", s=12, zorder=1, marker="s")

    lines_20 = []
    for e in range(lat_20.num_edges):
        if ec_20[e] == 1:
            a, b = lat_20.edge_sites[e]
            lines_20.append([(pos2[a, 0] + gap, pos2[a, 1]),
                             (pos2[b, 0] + gap, pos2[b, 1])])
    if lines_20:
        lc2 = LineCollection(lines_20, colors="#984ea3", linewidths=1.8, zorder=2)
        ax.add_collection(lc2)

    nb_05 = int(np.sum(ec_05))
    nb_20 = int(np.sum(ec_20))
    mid1 = np.mean(pos[:, 0]) + offset_x
    mid2 = np.mean(pos2[:, 0]) + gap
    y_top = np.max(pos[:, 1]) + 1.0
    ax.text(mid1, y_top, f"n=0.5\n{nb_05} bonds", ha="center", fontsize=9,
            color="#ff7f00", fontweight="bold")
    ax.text(mid2, y_top, f"n=2.0\n{nb_20} bonds", ha="center", fontsize=9,
            color="#984ea3", fontweight="bold")

    ax.set_title("(f) Loop Snapshots (SR, L=6, x=1.0)", fontsize=12)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.autoscale_view()

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    outdir = os.path.join(os.path.dirname(__file__), "..", "output_dir")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "n_scan_results.png")
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    print(f"\nPlot saved to {outpath}")


if __name__ == "__main__":
    main()
