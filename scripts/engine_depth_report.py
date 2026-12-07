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
  - `plots/depth_ratio_and_rank_heatmap.png`: Left: median per-dataset `Engine / mswdp`
    runtime ratio at each depth (fallback `-e routed`; >1 = primary engine faster);
    Right: Depth x Exact-Engine rank & relative-time heatmap.
  - `plots/depth_phase_breakdown.png`: Stacked phase breakdown for every engine, one panel
    per depth plus a panel with the mean over depths d >= 1.

Every plotted value is a mean (or median) over a group of runs, e.g. the datasets of a bin
for one engine. A depth is plotted for a group only when every run of the group finished
that depth; otherwise a run that stopped early (time limit, crash, earlier convergence)
would drop out of the mean and make the curve dip. The per-depth table follows the same
rule; `depth_summary.csv` keeps every depth, with `depth_complete` = False for depth tasks
that did not finish.

Engine styles, phase buckets & colors, and the ratio/heatmap and phase-breakdown figures
come from `engine_report_common.py` (shared with the regime and regression reports).

Usage:
  python scripts/engine_depth_report.py \
      --runs runs/depth_engine_benchmark \
      --toml scripts/examples/engine_depth_report.toml \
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_report_common as rc  # noqa: E402

ENGINE_SPECS = [
    # (config_name, display_label, color, linestyle, marker, lw)
    (e.key, rc.engine_label(e.key), e.color, e.ls, e.marker, e.lw) for e in rc.ENGINES
]
EXACT_ENGINES = rc.EXACT_ENGINES
ENGINE_DIR_ALIASES = rc.ENGINE_DIR_ALIASES
# Phase key (engine_report_common.PHASES) -> column name in depth_summary.csv
PHASE_COLS = {"build": "build_s", "coll_filt_route": "coll_filt_route_s", "sweep": "sweep_s",
              "recon": "recon_s", "maps_io": "maps_io_s"}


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


parse_benchmarks_tsv = rc.parse_benchmarks_tsv


def bucket_steps(steps: Dict[str, float]) -> Dict[str, float]:
    return {PHASE_COLS[k]: v for k, v in rc.bucket_steps(steps).items()}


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
        "n_gts_kept": np.nan,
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

    m_kept = re.findall(r"Success:\s+(\d+)\s+gene trees written", txt)
    if m_kept:
        rec["n_gts_kept"] = int(m_kept[-1])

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
        "exists": run_dir.is_dir(),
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

    cum_filtered = 0
    for d in sorted(by_depth):
        sub_recs = [parse_depth_task(p) for p in by_depth[d]]
        # Primary task is d.0; sum any nested-fix subtasks d.1, d.2 into depth d's total time
        p0 = sub_recs[0]
        cum_filtered += int(p0["gts_filtered"])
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
            # a task killed mid-depth (time limit, crash) has no "Total execution time"
            "depth_complete": all(pd.notna(r["task_total_s"]) for r in sub_recs),
            "depth_s": tot_s,
            "build_s": sum(r["build_s"] for r in sub_recs),
            "coll_filt_route_s": sum(r["coll_filt_route_s"] for r in sub_recs),
            "sweep_s": sum(r["sweep_s"] for r in sub_recs),
            "recon_s": sum(r["recon_s"] for r in sub_recs),
            "maps_io_s": sum(r["maps_io_s"] for r in sub_recs),
            "n_single_mts": p0["n_single_mts"],
            "n_multi_mts": p0["n_multi_mts"],
            "n_total_mts": p0["n_total_mts"],
            "n_gts_kept": p0["n_gts_kept"],
            "gts_filtered": p0["gts_filtered"],
            "cum_gts_filtered": cum_filtered,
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


def depths_reached_by_all(df_depth: pd.DataFrame, df_runs: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    """Rows of `df_depth` at depths that every run of their group finished. A run is one
    existing `<dataset>/<engine>` folder; a group is the set of runs one plotted value
    averages over (`group_cols`, e.g. ["bin", "engine"] or ["engine"]). A depth that only
    part of a group reached is dropped for the whole group."""
    if df_depth.empty:
        return df_depth
    done = df_depth[df_depth["depth_complete"]]
    runs = df_runs[df_runs["exists"]]
    n_runs = runs.groupby(group_cols)["dataset"].nunique()
    n_done = done.groupby(group_cols + ["depth"])["dataset"].nunique()
    if n_done.empty:
        return done
    need = n_runs.reindex(n_done.index.droplevel("depth")).to_numpy()
    full = set(n_done.index[n_done.to_numpy() == need])
    keys = done[group_cols + ["depth"]].itertuples(index=False, name=None)
    return done[[k in full for k in keys]]


ALL_RUNS_NOTE = "Each depth is shown only for groups in which every run finished that depth."


def _make_plots(df_depth: pd.DataFrame, df_runs: pd.DataFrame, plots_dir: Path) -> None:
    if df_depth.empty:
        return
    rc.apply_style()
    spec_map = {k: (lbl, col, ls, mk, lw) for k, lbl, col, ls, mk, lw in ENGINE_SPECS}
    engines_present = [k for k, *_ in ENGINE_SPECS if k in df_depth["engine"].unique()]
    # A point averages the runs of one bin (Plot 1) or of all datasets (other plots) for one
    # engine: keep only the depths every one of those runs finished.
    by_bin = depths_reached_by_all(df_depth, df_runs, ["bin", "engine"])
    by_eng = depths_reached_by_all(df_depth, df_runs, ["engine"])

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
        sub_b = by_bin[by_bin["bin"] == bname]
        n_ds = df_runs[df_runs["exists"] & (df_runs["bin"] == bname)]["dataset"].nunique()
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
        ax.set_xlabel("Iteration Depth d (-m full)")
        ax.set_ylabel("Mean Depth Runtime [s, log scale]")
        ax.set_title(f"{bname}  (n={n_ds} ds)")
        ax.grid(True, which="both")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, loc="upper left")

    for j in range(n_bins, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("GRANDMA (-m full): Engine Runtime Scaling Across Iteration Depths")
    fig.text(0.5, 0.005, ALL_RUNS_NOTE, ha="center", va="bottom", fontsize=8.8, color="#555555", style="italic")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rc.save(fig, plots_dir / "depth_runtime_4bins.png")

    # ------------------------------------------------------------------
    # Plot 2: Cumulative Runtime vs Depth + Single vs Multi-MT (c >= 3) Growth
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5))
    for eng in engines_present:
        se = by_eng[by_eng["engine"] == eng].sort_values(["dataset", "depth"]).copy()
        if se.empty:
            continue
        se["cum_s"] = se.groupby("dataset")["depth_s"].cumsum()
        grp = se.groupby("depth")["cum_s"].mean().reset_index()
        lbl, col, ls, mk, lw = spec_map[eng]
        ax1.plot(grp["depth"], grp["cum_s"], label=lbl, color=col, linestyle=ls,
                 marker=mk, linewidth=lw, markersize=7.2 if eng == "mswdp" else (6.5 if eng == "routed" else 5.2),
                 zorder=11 if eng == "mswdp" else (10 if eng == "routed" else 4))
    ax1.set_yscale("log")
    ax1.set_xticks(sorted(by_eng["depth"].unique()))
    ax1.set_xlabel("Iteration Depth d")
    ax1.set_ylabel("Mean Cumulative Runtime [s, log scale]")
    ax1.set_title("Cumulative Runtime Across Search Depths (All Bins)")
    ax1.grid(True, which="both")
    ax1.legend(fontsize=8.5, loc="upper left")

    # Right: Single-target vs Multi-target (c >= 3) candidate MTs from `-e mswdp` (or `routed` / first engine)
    prim = rc.primary_engine(engines_present, default=engines_present[0])
    s_ref = by_eng[by_eng["engine"] == prim]
    mt_grp = s_ref.groupby("depth")[["n_single_mts", "n_multi_mts"]].mean().reset_index()
    xd = np.arange(len(mt_grp))
    w = 0.38
    ax2.bar(xd - w / 2, mt_grp["n_single_mts"], width=w, label="Single-target MTs (c = 2)",
            color=rc.BAR_BLUE, zorder=3)
    ax2.bar(xd + w / 2, mt_grp["n_multi_mts"], width=w, label="Multi-target MTs (c >= 3, unpinned)",
            color=rc.BAR_RED, zorder=3)
    ax2.set_xticks(xd)
    ax2.set_xticklabels([f"Depth {int(d)}" for d in mt_grp["depth"]])
    ax2.set_ylabel(f"Mean Candidate MUL-Trees per Depth (-e {prim})")
    ax2.set_title("Growth of Multi-Copy Candidates (Exponent > 2 Regime) by Depth")
    ax2.grid(axis="y", zorder=0)
    ax2.legend(fontsize=8.5)
    fig.text(0.5, 0.005, ALL_RUNS_NOTE, ha="center", va="bottom", fontsize=8.8, color="#555555", style="italic")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    rc.save(fig, plots_dir / "depth_cumulative_and_multimt.png")

    # ------------------------------------------------------------------
    # Plot 3: `Engine / primary` ratio per depth + Depth x Exact-Engine rank heatmap
    # ------------------------------------------------------------------
    depths = sorted(int(d) for d in by_eng["depth"].unique())
    depth_labels = [f"Depth {d}" for d in depths]
    times = (by_eng.pivot_table(index="depth", columns="engine", values="depth_s", aggfunc="mean")
             .reindex(index=depths, columns=engines_present))
    # Cells of engines that reached a depth in only some of their runs
    status = pd.DataFrame("", index=depths, columns=engines_present)
    for (d, eng), _ in df_depth[df_depth["depth"].isin(depths)].groupby(["depth", "engine"]):
        if pd.isna(times.loc[d, eng]):
            status.loc[d, eng] = "incomplete"
    # Median over datasets of the per-dataset ratio (robust to the mix of small and large datasets)
    piv = by_eng.pivot_table(index=["dataset", "depth"], columns="engine", values="depth_s", aggfunc="mean")
    ratio = pd.DataFrame(np.nan, index=depths, columns=engines_present)
    if prim in piv.columns:
        for eng in engines_present:
            if eng in piv.columns:
                r = (piv[eng] / piv[prim].replace(0, np.nan)).dropna()
                if not r.empty:
                    ratio[eng] = r.groupby(level="depth").median().reindex(depths)
    rc.plot_ratio_and_heatmap(
        times, plots_dir / "depth_ratio_and_rank_heatmap.png", prim=prim,
        suptitle=f"Does `-e {prim}` Stay Optimal Across Iteration Depths (-m full)?",
        group_labels=depth_labels, ratio=ratio, ratio_stat="Median per-Dataset Ratio", status=status,
        heat_title="Exact-Engine Rank & Slowdown vs Depth Best (Mean Depth Time)", xrot=0,
        note=ALL_RUNS_NOTE + " INCOMPLETE = some runs of that engine did not finish the depth.",
    )

    # ------------------------------------------------------------------
    # Plot 4: Phase breakdown per depth + mean over deep iterations (d >= 1)
    # ------------------------------------------------------------------
    panels = []
    for d, dlbl in zip(depths, depth_labels):
        sub = by_eng[by_eng["depth"] == d]
        ps = sub[sub["engine"] == prim]
        note = (f"{prim}: {ps['n_single_mts'].mean():.0f} single + {ps['n_multi_mts'].mean():.0f} multi MTs"
                if not ps.empty else "")
        panels.append((f"{dlbl}\n{note}" if note else dlbl, rc.phase_means(sub, PHASE_COLS, engines_present), False))
    # Mean panel: only depths every engine finished in every run, so all bars average the same depths
    common = [d for d in depths if set(by_eng[by_eng["depth"] == d]["engine"]) >= set(engines_present)]
    deep = [d for d in common if d >= 1] or common
    if deep:
        span = f"Depth {deep[0]}" if len(deep) == 1 else f"Depths {deep[0]}-{deep[-1]}"
        mean_title = f"Mean Over {span}\n(finished by every engine & run)"
        panels.append((mean_title, rc.phase_means(by_eng[by_eng["depth"].isin(deep)], PHASE_COLS, engines_present), True))
    rc.plot_phase_breakdown(
        panels, plots_dir / "depth_phase_breakdown.png", prim=prim,
        suptitle="Engine Phase Breakdown Across Iteration Depths (-m full)",
        ylabel="Mean Depth Phase Time (s)", missing_text="incomplete", note=ALL_RUNS_NOTE,
    )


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
            if rinfo["exists"] or toml_ds:
                run_rows.append(rinfo)
                depth_rows.extend(drows)

    df_runs = pd.DataFrame(run_rows)
    df_depth = pd.DataFrame(depth_rows)
    df_runs.to_csv(out_dir / "engine_totals.csv", index=False)
    df_depth.to_csv(out_dir / "depth_summary.csv", index=False)

    lines: List[str] = ["# GRANDMA Iterative Depth (-m full) Engine Benchmark Report", ""]
    n_ok = int(df_runs["complete"].sum()) if not df_runs.empty else 0
    lines.append(f"- Runs complete: **{n_ok} / {len(df_runs)}** across **{len(ds_list)}** dataset(s) and **{len(eng_list)}** engines (`{', '.join(eng_list)}`)")

    # Exact score parity check across exact engines grouped by cumulative gene-tree cohort.
    # In `-m full`, capped engines (`pw`, `sw-pw`, `sw-dp`, default cap=15) filter over-cap GTs
    # at depth 0 and hand off the reduced GT set to depths d >= 1 (where `gts_filtered == 0`
    # locally even though fewer GTs are active than in uncapped `dp`, `routed`, `mswdp`).
    # Therefore parity is checked strictly WITHIN each `(cum_gts_filtered, n_gts_kept)` cohort;
    # cross-cohort differences are reported below as informational cap-induced splits, not errors.
    mismatches = 0
    checked_pairs = 0
    mismatch_lines: List[str] = []
    cohort_split_rows: List[Tuple[str, int, str]] = []
    if not df_depth.empty:
        has_cum = "cum_gts_filtered" in df_depth.columns
        has_kept = "n_gts_kept" in df_depth.columns
        for (ds, d), grp in df_depth.groupby(["dataset", "depth"], sort=False):
            ex = grp[grp["engine"].isin(EXACT_ENGINES) & grp["best_score"].notna()]
            if ex.empty:
                continue
            cohorts: Dict[Tuple[int, int], List[pd.Series]] = {}
            for _, r in ex.iterrows():
                cum_f = int(r["cum_gts_filtered"]) if has_cum and pd.notna(r["cum_gts_filtered"]) else int(r["gts_filtered"])
                kept_n = int(r["n_gts_kept"]) if has_kept and pd.notna(r["n_gts_kept"]) else -1
                cohorts.setdefault((cum_f, kept_n), []).append(r)

            for (cum_f, kept_n), members in sorted(cohorts.items()):
                if len(members) >= 2:
                    ref = members[0]
                    ref_sc = float(ref["best_score"])
                    for r in members[1:]:
                        checked_pairs += 1
                        if abs(float(r["best_score"]) - ref_sc) > 1e-3:
                            mismatches += 1
                            mismatch_lines.append(
                                f"  - MISMATCH at `{ds}` depth {int(d)} (cohort cum_filtered={cum_f}): "
                                f"`{r['engine']}`={r['best_score']} vs `{ref['engine']}`={ref_sc}"
                            )

            if len(cohorts) > 1:
                parts = []
                for (cum_f, kept_n), members in sorted(cohorts.items()):
                    engs_str = ", ".join(str(m["engine"]) for m in members)
                    sc_vals = sorted({float(m["best_score"]) for m in members})
                    sc_str = f"{sc_vals[0]:.1f}" if len(sc_vals) == 1 else "/".join(f"{v:.1f}" for v in sc_vals)
                    kept_tag = f", kept={kept_n}" if kept_n >= 0 else ""
                    parts.append(f"cum_filt={cum_f}{kept_tag}: `{engs_str}` (score={sc_str})")
                cohort_split_rows.append((str(ds), int(d), " vs ".join(parts)))

    lines.extend(mismatch_lines)
    lines.append(
        f"- Exact-engine per-depth score parity (within identical cumulative-GT cohorts): "
        f"**{checked_pairs}** checks, **{mismatches}** mismatches"
    )
    if cohort_split_rows:
        lines.append(
            f"- Cap-induced gene-tree cohort splits (informational, not errors): "
            f"**{len(cohort_split_rows)}** (dataset, depth) pair(s) where capped (`-c 15`) and uncapped "
            f"exact engines ran on different cumulative GT sets"
        )

    # Per-depth mean runtime table across engines
    if not df_depth.empty:
        # Same rule as the plots: an engine's mean at a depth only if all its runs finished that depth
        ordered_cols = [k for k, *_ in ENGINE_SPECS if k in set(df_depth["engine"])]
        by_eng = depths_reached_by_all(df_depth, df_runs, ["engine"])
        piv = (by_eng.pivot_table(index="depth", columns="engine", values="depth_s", aggfunc="mean")
               .reindex(index=sorted(df_depth["depth"].unique()), columns=ordered_cols))
        ref_col = rc.primary_engine(ordered_cols, default=ordered_cols[0])
        mt_piv = by_eng[by_eng["engine"] == ref_col].groupby("depth")[["n_single_mts", "n_multi_mts"]].mean()
        lines.append("\n## Mean Per-Depth Runtime (s) & Multi-Copy MT Counts")
        lines.append(f"MT counts are from `-e {ref_col}`. `—` = not every run of that engine finished the depth "
                     "(time limit, crash or earlier convergence), so no mean is given.\n")
        hdr = "| Depth | Single MTs | Multi MTs (c>=3) | " + " | ".join(f"`-e {c}`" for c in ordered_cols) + " | Fastest Exact |"
        sep = "| ---: | ---: | ---: | " + " | ".join("---:" for _ in ordered_cols) + " | :--- |"
        lines.extend([hdr, sep])
        for d in sorted(piv.index):
            sm = f"{mt_piv.loc[d, 'n_single_mts']:.0f}" if d in mt_piv.index else "—"
            mm = f"{mt_piv.loc[d, 'n_multi_mts']:.0f}" if d in mt_piv.index else "—"
            vals = [f"{piv.loc[d, c]:.3f}" if pd.notna(piv.loc[d, c]) else "—" for c in ordered_cols]
            ex_cols = [c for c in ordered_cols if c in EXACT_ENGINES and pd.notna(piv.loc[d, c])]
            fastest = min(ex_cols, key=lambda c: piv.loc[d, c]) if ex_cols else "—"
            lines.append(f"| {int(d)} | {sm} | {mm} | " + " | ".join(vals) + f" | `{fastest}` |")

        lines.append("\n## Total Wall Time by Engine (Mean Across Datasets)")
        lines.append("| Engine | Complete | Mean Wall (s) | Mean Sum-of-Depths (s) | Mean Peak RSS (MB) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for c in ordered_cols:
            sr = df_runs[df_runs["engine"] == c]
            lines.append(
                f"| `-e {c}` | {int(sr['complete'].sum())}/{len(sr)} | "
                f"{sr['wall_s'].mean():.2f} | {sr['sum_depth_s'].mean():.2f} | {sr['peak_rss_mb'].mean():.1f} |"
            )

    if cohort_split_rows:
        lines.append("\n## Cap-Induced Cohort Splits (Informational — Not Errors)")
        lines.append(
            "In `-m full`, capped engines (`pw`, `sw-pw`, `sw-dp`, default `-c 15`) filter over-cap gene trees "
            "at earlier depths and hand off the reduced GT set to subsequent depths, whereas uncapped engines "
            "(`dp`, `routed`, `mswdp`) retain all gene trees. Exact parity is verified strictly within each cohort.\n"
        )
        lines.append("| Dataset | Depth | Exact-Engine Cohorts (Cumulative Filtered GTs & Best Score) |")
        lines.append("| :--- | ---: | :--- |")
        for ds_name, d_num, desc in cohort_split_rows:
            lines.append(f"| `{ds_name}` | {d_num} | {desc} |")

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
