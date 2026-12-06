#!/usr/bin/env python3
"""
GRANDMA Iterative Depth (-m full) Engine Benchmark Verification & Reporting Script
==================================================================================

Parses `-m full` (serial) experiment runs across all 7 `-e` engines
(`grampa`, `pw`, `sw-pw`, `dp`, `sw-dp`, `routed`, `mswdp`), extracts per-depth timings,
single- vs multi-target (`c >= 3`) MUL-tree counts, routing splits, memory,
and exact score parity across depths d = 0, 1, 2, ...
(Legacy `<dataset>/auto/` folders from older runs are automatically read as `routed`.)

Outputs (in `--out`):
  - `depth_verification.md`: Parity checks, per-depth engine rankings, and confirmation
    of whether default `-e mswdp` stays best at depths d >= 1 (exponent > 2 / c >= 3 regimes).
  - `depth_summary.csv`: Per-(dataset, engine, depth) metrics and phase breakdowns.
  - `engine_totals.csv`: Run-level totals (wall time, max depth, final score, peak RSS).
  - `plots/depth_runtime_4bins.png`: 2x2 grid (Taxa Low, Taxa High, GT Low, GT High)
    plotting per-depth runtime vs depth for all engines.
  - `plots/depth_cumulative_and_multimt.png`: Cumulative runtime vs depth + single-MT
    vs multi-MT (`c >= 3`) growth across depths.
  - `plots/depth_phase_breakdown_and_ratio.png`: Stacked per-depth phase breakdown
    and runtime ratio relative to `-e mswdp` (fallback `-e routed`; >1 = faster).

Usage:
  python scripts/depth_benchmark_report.py \
      --runs runs/depth_engine_benchmark \
      --toml scripts/examples/depth_engine_benchmark.toml \
      --out depth_benchmark_report --strict
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import tomllib
except ImportError:
    tomllib = None  # type: ignore

ENGINE_SPECS = [
    # (config_name, display_label, color, linestyle, marker, lw)
    ("grampa", "-e grampa (const pw)",      "#8c564b", "--", "^", 2.0),
    ("pw",     "-e pw (exact pw)",          "#ff7f0e", "-.", "s", 2.0),
    ("sw-pw",  "-e sw-pw (sweep + pw)",     "#1f77b4", "-",  "o", 2.2),
    ("dp",     "-e dp (exact DP)",          "#9467bd", ":",  "P", 2.1),
    ("sw-dp",  "-e sw-dp (sweep + DP)",     "#17becf", "-.", "D", 2.2),
    ("routed", "-e routed (2-step)",        "#2ca02c", "-",  "*", 2.5),
    ("mswdp",  "-e mswdp (default TS-DP)",  "#e31a1c", "-",  "X", 2.8),
]
EXACT_ENGINES = ("pw", "sw-pw", "dp", "sw-dp", "routed", "mswdp")
ENGINE_DIR_ALIASES = {"routed": ("routed", "auto")}


def load_toml_datasets(toml_path: Optional[Path]) -> Tuple[List[str], List[str]]:
    if not toml_path or not toml_path.is_file() or tomllib is None:
        return [], []
    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    ds: List[str] = []
    for entry in data.get("datasets", []):
        for p in entry.get("paths", []):
            name = Path(p.replace("\\", "/")).name
            if name and name not in ds:
                ds.append(name)
    cfgs = ["routed" if c == "auto" else c for c in data.get("configs", {}).keys()]
    return ds, cfgs


def parse_ds_meta(ds_name: str) -> Tuple[str, int, int]:
    m = re.match(r"^([a-zA-Z0-9]+)_(\d+)_gts_(\d+)_lvs$", ds_name)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3))
    return ds_name, 0, 0


def assign_bin(ds_name: str) -> str:
    """Map dataset names into the 4 standard depth-benchmark bins (2 taxa bins, 2 GT-volume bins),
    with a graceful fallback for custom/toy datasets."""
    fam, gts, taxa = parse_ds_meta(ds_name)
    if fam in ("kall", "mb") and taxa > 0:
        return "Taxa Low (~15 taxa, 250 GTs)" if taxa < 25 else "Taxa High (~40+ taxa, 250 GTs)"
    if fam in ("ding", "keon", "wise", "zhao") and gts > 0:
        return "GT-Volume Low (250 GTs, <20 taxa)" if gts < 1000 else "GT-Volume High (2000+ GTs, <20 taxa)"
    if taxa >= 25:
        return "Taxa High (~40+ taxa, 250 GTs)"
    if gts >= 1000:
        return "GT-Volume High (2000+ GTs, <20 taxa)"
    return ds_name


def parse_benchmarks_tsv(path: Path) -> Dict[str, float]:
    steps: Dict[str, float] = {}
    if not path.is_file():
        return steps
    for line in path.read_text(errors="replace").splitlines()[1:]:
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 2:
            try:
                steps[parts[0].strip()] = float(parts[1].strip())
            except ValueError:
                pass
    return steps


def bucket_steps(steps: Dict[str, float]) -> Dict[str, float]:
    build = (
        steps.get("Building MUL-trees", 0.0)
        + steps.get("Building eager MUL-trees", 0.0)
        + steps.get("Building selected MUL-trees", 0.0)
        + steps.get("Building heavy MUL-trees", 0.0)
        + steps.get("Building auto MUL-trees", 0.0)
        + steps.get("Building routed MUL-trees", 0.0)
    )
    coll_filt_route = (
        steps.get("Indexing MUL-tree components", 0.0)
        + steps.get("Collapsing gene tree groupings", 0.0)
        + steps.get("Filtering gene trees over group cap", 0.0)
        + steps.get("Collapsing selected gene tree groupings", 0.0)
        + steps.get("Collapsing heavy gene tree groupings", 0.0)
        + steps.get("Collapsing auto gene tree groupings", 0.0)
        + steps.get("Collapsing routed gene tree groupings", 0.0)
        + steps.get("Routing gene trees (sweep or DP)", 0.0)
    )
    sweep = steps.get("Sweeping candidate placements", 0.0)
    recon = steps.get("Reconciliation", 0.0)
    maps_io = (
        steps.get("Getting maps for relevant trees", 0.0)
        + steps.get("Writing filtered gene trees to file", 0.0)
        + steps.get("Writing detailed output file", 0.0)
        + steps.get("Writing main output files", 0.0)
        + steps.get("Plotting score distribution", 0.0)
        + steps.get("Archiving pickle directory", 0.0)
        + steps.get("Relabeling top non-input species tree", 0.0)
        + steps.get("Relabeling gene trees", 0.0)
        + steps.get("Writing handoff files", 0.0)
        + steps.get("Reading species tree", 0.0)
        + steps.get("Reading gene trees", 0.0)
    )
    return {
        "build_s": build,
        "coll_filt_route_s": coll_filt_route,
        "sweep_s": sweep,
        "recon_s": recon,
        "maps_io_s": maps_io,
    }


def parse_depth_task(task_out_dir: Path) -> dict:
    """Parse one depth task's `output/` folder (`grandma.log` + `grandma-benchmarks.txt`)."""
    steps = parse_benchmarks_tsv(task_out_dir / "grandma-benchmarks.txt")
    bk = bucket_steps(steps)
    log_path = task_out_dir / "grandma.log"
    rec = {
        "task_total_s": np.nan,
        "n_single_mts": 0,
        "n_multi_mts": 0,
        "n_total_mts": 0,
        "gts_filtered": 0,
        "auto_sweep_gts": np.nan,
        "auto_dp_gts": np.nan,
        "best_score": np.nan,
        "events_accepted": 0,
        "peak_rss_mb": np.nan,
        **bk,
    }
    if not log_path.is_file():
        return rec

    txt = log_path.read_text(errors="replace")
    m = re.findall(r"Total execution time:\s+([\d.]+)\s+seconds", txt)
    if m:
        rec["task_total_s"] = float(m[-1])
    elif steps:
        rec["task_total_s"] = sum(steps.values())

    m_sm = re.search(r"Success:\s+(\d+)\s+single-\s*&\s*(\d+)\s+multi-MTs", txt)
    if not m_sm:
        m_sm = re.search(r"scoring\s+(\d+)\s+single-target\s+and\s+(\d+)\s+multi-target\s+candidates", txt)
    if m_sm:
        rec["n_single_mts"] = int(m_sm.group(1))
        rec["n_multi_mts"] = int(m_sm.group(2))
        rec["n_total_mts"] = rec["n_single_mts"] + rec["n_multi_mts"]
    else:
        m_tot = re.search(r"Success:\s+(\d+)\s+(?:total|single)\s+MUL-trees", txt)
        if m_tot:
            rec["n_total_mts"] = int(m_tot.group(1))
            rec["n_single_mts"] = rec["n_total_mts"]

    m_filt = re.findall(r"Success:\s+(\d+)\s+gts over cap", txt)
    if m_filt:
        rec["gts_filtered"] = int(m_filt[-1])

    m_rt = re.findall(r"Success:\s+(\d+)\s+by sweep,\s+(\d+)\s+by DP", txt)
    if m_rt:
        rec["auto_sweep_gts"] = int(m_rt[-1][0])
        rec["auto_dp_gts"] = int(m_rt[-1][1])

    m_sc = re.findall(r"# Score = (-?[\d.]+)", txt)
    if m_sc:
        rec["best_score"] = float(m_sc[-1])

    m_ev = re.findall(r"Success:\s+(\d+)\s+events? accepted", txt)
    if m_ev:
        rec["events_accepted"] = int(m_ev[-1])

    rss_vals = [float(x) for x in re.findall(r"\b(\d+\.\d+)\s+\d+\.\d+\s*$", txt, re.M)]
    if rss_vals:
        rec["peak_rss_mb"] = max(rss_vals)
    return rec


def parse_full_run(run_dir: Path, dataset: str, engine: str) -> Tuple[dict, List[dict]]:
    """Parse a complete `-m full` run folder and all its per-depth subfolders (`0.0`, `1.0`, ...)."""
    bin_label = assign_bin(dataset)
    fam, gts, taxa = parse_ds_meta(dataset)
    run_info = {
        "dataset": dataset,
        "bin": bin_label,
        "family": fam,
        "gts": gts,
        "taxa": taxa,
        "engine": engine,
        "complete": False,
        "status": "missing",
        "wall_s": np.nan,
        "sum_depth_s": np.nan,
        "max_depth": -1,
        "n_depths": 0,
        "final_score": np.nan,
        "peak_rss_mb": np.nan,
    }
    depth_rows: List[dict] = []
    if not run_dir.is_dir():
        return run_info, depth_rows

    rjson = run_dir / "runner.json"
    if rjson.is_file():
        try:
            rj = json.loads(rjson.read_text())
            run_info["wall_s"] = rj.get("wall_s", np.nan)
            run_info["status"] = rj.get("status", "unknown")
            if rj.get("max_rss_mb") is not None:
                run_info["peak_rss_mb"] = float(rj["max_rss_mb"])
        except Exception:
            pass

    root_log = run_dir / "grandma.log"
    if root_log.is_file():
        rtxt = root_log.read_text(errors="replace")
        if "FATAL EXCEPTION" in rtxt or "Traceback (most recent call last)" in rtxt:
            run_info["status"] = "crash"
        elif (run_dir / "final_multree.tre").is_file():
            run_info["complete"] = True
            if run_info["status"] in ("missing", "unknown"):
                run_info["status"] = "ok"

    # Discover all `<depth>.<subidx>/output` task directories (e.g. 0.0, 1.0, 1.1, 2.0, ...)
    by_depth: Dict[int, List[Path]] = {}
    for child in sorted(run_dir.iterdir()):
        if not child.is_dir():
            continue
        m = re.fullmatch(r"(\d+)\.(\d+)", child.name)
        if m:
            d = int(m.group(1))
            out_sub = child / "output"
            if out_sub.is_dir():
                by_depth.setdefault(d, []).append(out_sub)

    for d in sorted(by_depth):
        sub_recs = [parse_depth_task(p) for p in by_depth[d]]
        # Primary task is d.0; sum any nested-fix subtasks d.1, d.2 into depth d's total time
        p0 = sub_recs[0]
        tot_s = float(np.nansum([r["task_total_s"] for r in sub_recs]))
        depth_rows.append({
            "dataset": dataset,
            "bin": bin_label,
            "family": fam,
            "gts": gts,
            "taxa": taxa,
            "engine": engine,
            "depth": d,
            "n_subtasks": len(sub_recs),
            "depth_s": tot_s,
            "build_s": sum(r["build_s"] for r in sub_recs),
            "coll_filt_route_s": sum(r["coll_filt_route_s"] for r in sub_recs),
            "sweep_s": sum(r["sweep_s"] for r in sub_recs),
            "recon_s": sum(r["recon_s"] for r in sub_recs),
            "maps_io_s": sum(r["maps_io_s"] for r in sub_recs),
            "n_single_mts": p0["n_single_mts"],
            "n_multi_mts": p0["n_multi_mts"],
            "n_total_mts": p0["n_total_mts"],
            "gts_filtered": p0["gts_filtered"],
            "auto_sweep_gts": p0["auto_sweep_gts"],
            "auto_dp_gts": p0["auto_dp_gts"],
            "best_score": sub_recs[-1]["best_score"],
            "events_accepted": p0["events_accepted"],
            "peak_rss_mb": float(np.nanmax([r["peak_rss_mb"] for r in sub_recs]))
                           if any(pd.notna(r["peak_rss_mb"]) for r in sub_recs) else np.nan,
        })

    if depth_rows:
        run_info["n_depths"] = len(depth_rows)
        run_info["max_depth"] = max(r["depth"] for r in depth_rows)
        run_info["sum_depth_s"] = sum(r["depth_s"] for r in depth_rows)
        if np.isnan(run_info["wall_s"]):
            run_info["wall_s"] = run_info["sum_depth_s"]
        valid_sc = [r["best_score"] for r in depth_rows if pd.notna(r["best_score"])]
        if valid_sc:
            run_info["final_score"] = valid_sc[-1]
        if np.isnan(run_info["peak_rss_mb"]):
            rss_d = [r["peak_rss_mb"] for r in depth_rows if pd.notna(r["peak_rss_mb"])]
            if rss_d:
                run_info["peak_rss_mb"] = max(rss_d)

    return run_info, depth_rows


def _make_plots(df_depth: pd.DataFrame, df_runs: pd.DataFrame, plots_dir: Path) -> None:
    if df_depth.empty:
        return
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    spec_map = {k: (lbl, col, ls, mk, lw) for k, lbl, col, ls, mk, lw in ENGINE_SPECS}
    engines_present = [k for k, *_ in ENGINE_SPECS if k in df_depth["engine"].unique()]

    # ------------------------------------------------------------------
    # Plot 1: Per-Depth Runtime Across the 4 Dataset Bins (2x2 or 1xN)
    # ------------------------------------------------------------------
    preferred_order = [
        "Taxa Low (~15 taxa, 250 GTs)",
        "Taxa High (~40+ taxa, 250 GTs)",
        "GT-Volume Low (250 GTs, <20 taxa)",
        "GT-Volume High (2000+ GTs, <20 taxa)",
    ]
    bins_found = [b for b in preferred_order if b in df_depth["bin"].unique()]
    for b in sorted(df_depth["bin"].unique()):
        if b not in bins_found:
            bins_found.append(b)

    n_bins = len(bins_found)
    if n_bins <= 2:
        nrows, ncols = 1, max(1, n_bins)
        fig, axes = plt.subplots(nrows, ncols, figsize=(7.2 * ncols, 5.2), squeeze=False)
    else:
        nrows, ncols = 2, (n_bins + 1) // 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(7.2 * ncols, 5.0 * nrows), squeeze=False)
    axes_flat = axes.ravel()

    for idx, bname in enumerate(bins_found):
        ax = axes_flat[idx]
        sub_b = df_depth[df_depth["bin"] == bname]
        for eng in engines_present:
            se = sub_b[sub_b["engine"] == eng]
            if se.empty:
                continue
            grp = se.groupby("depth")["depth_s"].agg(["mean", "std"]).reset_index()
            lbl, col, ls, mk, lw = spec_map[eng]
            ax.plot(grp["depth"], grp["mean"], label=lbl, color=col, linestyle=ls,
                    marker=mk, linewidth=lw, markersize=6.8 if eng in ("mswdp", "routed") else 5.0,
                    zorder=11 if eng == "mswdp" else (10 if eng == "routed" else 4))
            if grp["std"].notna().any() and (grp["std"].fillna(0) > 0).any():
                lo = np.maximum(1e-3, grp["mean"] - grp["std"].fillna(0))
                hi = grp["mean"] + grp["std"].fillna(0)
                ax.fill_between(grp["depth"], lo, hi, color=col, alpha=0.10)
        ax.set_yscale("log")
        ax.set_xticks(sorted(sub_b["depth"].unique()))
        ax.set_xlabel("Iteration Depth d (-m full)", fontweight="bold")
        ax.set_ylabel("Mean Depth Runtime [s, log scale]", fontweight="bold")
        ax.set_title(bname)
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.legend(fontsize=8, loc="upper left")

    for j in range(n_bins, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("GRANDMA (-m full): Engine Runtime Scaling Across Iteration Depths", fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "depth_runtime_4bins.png", dpi=240, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # Plot 2: Cumulative Runtime vs Depth + Single vs Multi-MT (c >= 3) Growth
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5))
    for eng in engines_present:
        se = df_depth[df_depth["engine"] == eng].sort_values(["dataset", "depth"]).copy()
        if se.empty:
            continue
        se["cum_s"] = se.groupby("dataset")["depth_s"].cumsum()
        grp = se.groupby("depth")["cum_s"].mean().reset_index()
        lbl, col, ls, mk, lw = spec_map[eng]
        ax1.plot(grp["depth"], grp["cum_s"], label=lbl, color=col, linestyle=ls,
                 marker=mk, linewidth=lw, markersize=7.2 if eng == "mswdp" else (6.5 if eng == "routed" else 5.2),
                 zorder=11 if eng == "mswdp" else (10 if eng == "routed" else 4))
    ax1.set_yscale("log")
    ax1.set_xticks(sorted(df_depth["depth"].unique()))
    ax1.set_xlabel("Iteration Depth d", fontweight="bold")
    ax1.set_ylabel("Mean Cumulative Runtime [s, log scale]", fontweight="bold")
    ax1.set_title("Cumulative Runtime Across Search Depths (All Bins)")
    ax1.grid(True, which="both", ls="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Right: Single-target vs Multi-target (c >= 3) candidate MTs from `-e mswdp` (or `routed` / first engine)
    ref_eng = "mswdp" if "mswdp" in engines_present else ("routed" if "routed" in engines_present else engines_present[0])
    s_ref = df_depth[df_depth["engine"] == ref_eng]
    mt_grp = s_ref.groupby("depth")[["n_single_mts", "n_multi_mts"]].mean().reset_index()
    xd = np.arange(len(mt_grp))
    w = 0.38
    ax2.bar(xd - w / 2, mt_grp["n_single_mts"], width=w, label="Single-target MTs (c = 2)", color="#1f77b4")
    ax2.bar(xd + w / 2, mt_grp["n_multi_mts"], width=w, label="Multi-target MTs (c >= 3, unpinned)", color="#d62728")
    ax2.set_xticks(xd)
    ax2.set_xticklabels([f"Depth {int(d)}" for d in mt_grp["depth"]])
    ax2.set_ylabel("Mean Candidate MUL-Trees per Depth", fontweight="bold")
    ax2.set_title("Growth of Multi-Copy Candidates (Exponent > 2 Regime) by Depth")
    ax2.grid(axis="y", ls="--", alpha=0.4)
    ax2.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(plots_dir / "depth_cumulative_and_multimt.png", dpi=240, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # Plot 3: Phase Breakdown at Depth >= 1 + Runtime Ratio vs `-e auto`
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.5))
    deep = df_depth[df_depth["depth"] >= 1]
    if deep.empty:
        deep = df_depth
    bar_engs = [e for e in engines_present]
    phases = [
        ("build_s", "Build MTs", "#8c564b"),
        ("coll_filt_route_s", "Collapse / Filter / Route", "#ff7f0e"),
        ("sweep_s", "Target Sweep", "#17becf"),
        ("recon_s", "Pairwise / DP Recon", "#9467bd"),
        ("maps_io_s", "Maps / Relabel / I/O", "#7f7f7f"),
    ]
    xb = np.arange(len(bar_engs))
    bottoms = np.zeros(len(bar_engs))
    for col_k, plbl, pcol in phases:
        vals = np.array([deep[deep["engine"] == e][col_k].mean() for e in bar_engs])
        vals = np.nan_to_num(vals, nan=0.0)
        ax1.bar(xb, vals, bottom=bottoms, label=plbl, color=pcol)
        bottoms += vals
    ax1.set_xticks(xb)
    ax1.set_xticklabels([f"-e {e}" for e in bar_engs], rotation=20, ha="right")
    ax1.set_ylabel("Mean Depth Time at Depth >= 1 [s]", fontweight="bold")
    ax1.set_title("Phase Breakdown at Deep Iterations (Depth >= 1, Multi-MTs Active)")
    ax1.grid(axis="y", ls="--", alpha=0.4)
    ax1.legend(fontsize=8)

    prim = "mswdp" if "mswdp" in engines_present else ("routed" if "routed" in engines_present else None)
    if prim is not None:
        piv = df_depth.pivot_table(index=["dataset", "depth"], columns="engine", values="depth_s", aggfunc="mean")
        if prim in piv.columns:
            for eng in engines_present:
                if eng == prim or eng not in piv.columns:
                    continue
                ratio = (piv[eng] / piv[prim].replace(0, np.nan)).dropna()
                by_d = ratio.groupby("depth").median().reset_index(name="ratio")
                lbl, col, ls, mk, lw = spec_map[eng]
                ax2.plot(by_d["depth"], by_d["ratio"], label=f"{eng} / {prim}", color=col,
                         linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
            ax2.axhline(1.0, color="#111111", linestyle="--", linewidth=1.3, label=f"Parity with -e {prim} (1.0x)")
            ax2.set_xticks(sorted(df_depth["depth"].unique()))
            ax2.set_xlabel("Iteration Depth d", fontweight="bold")
            ax2.set_ylabel(f"Median Speedup of -e {prim} (Engine / {prim})", fontweight="bold")
            ax2.set_title(f"Runtime Ratio Relative to -e {prim} Across Depths (>1 = {prim} Faster)")
            ax2.grid(True, which="both", ls="--", alpha=0.4)
            ax2.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(plots_dir / "depth_phase_breakdown_and_ratio.png", dpi=240, bbox_inches="tight")
    plt.close()


def generate_depth_report(runs_root: Path, out_dir: Path, toml_path: Optional[Path] = None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    toml_ds, toml_cfgs = load_toml_datasets(toml_path)
    ds_list = list(toml_ds) if toml_ds else sorted(p.name for p in runs_root.iterdir() if p.is_dir())
    eng_list = toml_cfgs if toml_cfgs else [k for k, *_ in ENGINE_SPECS]

    run_rows: List[dict] = []
    depth_rows: List[dict] = []
    for ds in ds_list:
        for eng in eng_list:
            cand_dir = runs_root / ds / eng
            if not cand_dir.is_dir():
                for alias in ENGINE_DIR_ALIASES.get(eng, ()):
                    if (runs_root / ds / alias).is_dir():
                        cand_dir = runs_root / ds / alias
                        break
            rinfo, drows = parse_full_run(cand_dir, ds, eng)
            if rinfo["status"] != "missing" or toml_ds:
                run_rows.append(rinfo)
                depth_rows.extend(drows)

    df_runs = pd.DataFrame(run_rows)
    df_depth = pd.DataFrame(depth_rows)
    df_runs.to_csv(out_dir / "engine_totals.csv", index=False)
    df_depth.to_csv(out_dir / "depth_summary.csv", index=False)

    lines: List[str] = ["# GRANDMA Iterative Depth (-m full) Engine Benchmark Report", ""]
    n_ok = int(df_runs["complete"].sum()) if not df_runs.empty else 0
    lines.append(f"- Runs complete: **{n_ok} / {len(df_runs)}** across **{len(ds_list)}** dataset(s) and **{len(eng_list)}** engines (`{', '.join(eng_list)}`)")

    # Exact score parity check across exact engines (on identical gene-tree sets, i.e., when gts_filtered == 0)
    mismatches = 0
    checked_pairs = 0
    if not df_depth.empty:
        for (ds, d), grp in df_depth.groupby(["dataset", "depth"]):
            ex = grp[grp["engine"].isin(EXACT_ENGINES) & (grp["gts_filtered"] == 0) & grp["best_score"].notna()]
            if len(ex) >= 2:
                ref_sc = ex.iloc[0]["best_score"]
                for _, r in ex.iloc[1:].iterrows():
                    checked_pairs += 1
                    if abs(float(r["best_score"]) - float(ref_sc)) > 1e-3:
                        mismatches += 1
                        lines.append(f"  - MISMATCH at `{ds}` depth {d}: `{r['engine']}`={r['best_score']} vs `{ex.iloc[0]['engine']}`={ref_sc}")
    lines.append(f"- Exact-engine per-depth score parity (uncapped / 0-filtered depths): **{checked_pairs}** checks, **{mismatches}** mismatches")

    # Per-depth mean runtime table across engines
    if not df_depth.empty:
        piv = df_depth.pivot_table(index="depth", columns="engine", values="depth_s", aggfunc="mean")
        ref_col = "mswdp" if "mswdp" in piv.columns else ("routed" if "routed" in piv.columns else piv.columns[0])
        mt_piv = df_depth[df_depth["engine"] == ref_col].groupby("depth")[["n_single_mts", "n_multi_mts"]].mean()
        ordered_cols = [k for k, *_ in ENGINE_SPECS if k in piv.columns]
        lines.append("\n## Mean Per-Depth Runtime (s) & Multi-Copy MT Counts")
        hdr = "| Depth | Single MTs | Multi MTs (c>=3) | " + " | ".join(f"`-e {c}`" for c in ordered_cols) + " | Fastest Exact |"
        sep = "| ---: | ---: | ---: | " + " | ".join("---:" for _ in ordered_cols) + " | :--- |"
        lines.extend([hdr, sep])
        for d in sorted(piv.index):
            sm = mt_piv.loc[d, "n_single_mts"] if d in mt_piv.index else 0.0
            mm = mt_piv.loc[d, "n_multi_mts"] if d in mt_piv.index else 0.0
            vals = [f"{piv.loc[d, c]:.3f}" if pd.notna(piv.loc[d, c]) else "—" for c in ordered_cols]
            ex_cols = [c for c in ordered_cols if c in EXACT_ENGINES and pd.notna(piv.loc[d, c])]
            fastest = min(ex_cols, key=lambda c: piv.loc[d, c]) if ex_cols else "—"
            lines.append(f"| {int(d)} | {sm:.0f} | {mm:.0f} | " + " | ".join(vals) + f" | `{fastest}` |")

        lines.append("\n## Total Wall Time by Engine (Mean Across Datasets)")
        lines.append("| Engine | Complete | Mean Wall (s) | Mean Sum-of-Depths (s) | Mean Peak RSS (MB) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for c in ordered_cols:
            sr = df_runs[df_runs["engine"] == c]
            lines.append(
                f"| `-e {c}` | {int(sr['complete'].sum())}/{len(sr)} | "
                f"{sr['wall_s'].mean():.2f} | {sr['sum_depth_s'].mean():.2f} | {sr['peak_rss_mb'].mean():.1f} |"
            )

    _make_plots(df_depth, df_runs, plots_dir)
    md = "\n".join(lines) + "\n"
    (out_dir / "depth_verification.md").write_text(md, encoding="utf-8")
    print(md)
    return mismatches


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify and plot GRANDMA -m full per-depth engine scaling.")
    ap.add_argument("--runs", required=True, type=Path, help="Root folder containing <dataset>/<engine>/ runs")
    ap.add_argument("--toml", default=None, type=Path, help="Optional experiment TOML specifying datasets/configs")
    ap.add_argument("--out", default=Path("depth_benchmark_report"), type=Path, help="Output directory")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any exact-engine score mismatch occurs")
    args = ap.parse_args(argv)
    mismatches = generate_depth_report(args.runs, args.out, args.toml)
    if args.strict and mismatches > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
