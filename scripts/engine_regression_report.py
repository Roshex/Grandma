#!/usr/bin/env python3
"""
GRANDMA benchmark verification, comparison, summary table, and plotting tool.

Compares a new GRANDMA scaling benchmark tree (`<new>/<dataset>/<config>/`) across
all 32 `--optim` bitmasks (`optim_0`..`optim_31`) plus `auto` (or any subset of
configs present), optionally against a previous GRANDMA benchmark directory and/or
legacy GRAMPA runs (`<old>/<dataset>/grampa/`).

Compatibility & Aggregation Rules:
  - Old vs. New comparability: bit 4 (`+16`, i.e., `optim_16..31`) only denotes
    pairwise DP in the NEW runs; in older scale tests bit 4 had a different meaning.
    Therefore, all old-vs-new parity checks, speedups, and comparison plots strictly
    restrict old GRANDMA configs to `optim_0..15` (plus legacy `grampa`).
  - Dataset aggregation matches `scripts/graph_scaling_grandma.py` identically:
      * Taxa scaling (fixed GTs): `200 <= GTs <= 300`, binned into
        `{(10,14): 11, (15,19): 16, (20,29): 20, (30,39): 30, (40,49): 40,
          (60,69): 60, (80,89): 84}` (mean & std across datasets per bin).
      * Gene-tree volume scaling: `Taxa < 20`, grouped by exact `GTs` count
        (mean & std across datasets per GT volume).
      * Empirical complexity classification via MSLE (`determine_complexity_class`).

Outputs (written to `--out`):
  - Verification summary (`verification_summary.md`) + CSV tables:
      * `all_runs_summary.csv`
      * `exact_vs_const_scores.csv`
      * `speedup_comparison.csv`
      * `bit_ablation.csv`, `micro_bits_ablation.csv`
      * `complexity_and_rankings.csv`
      * `runtime_matrix_total_s.csv`, `runtime_matrix_recon_s.csv`
  - Diagnostic plots (`plots/`):
      1. `new_scaling_all_optims.png`: New runs only — all 32 `optim` bitmasks + `auto`
         with structured 8-color (DP/Exact/Sweep) x 4-linestyle (Gray/Dedup) encoding
         and `graph_scaling_grandma.py` binning.
     1b. `new_scaling_gray_dedup_only.png`: Exact counterpart isolating Bits [Gray, Dedup] = 3
         (`optim_3, 7, 11, 15, 19, 23, 27, 31`) + `auto`.
      2. `new_scaling_engines_vs_grampa.png`: Original GRAMPA 1.4 (from `--old`) + all 6
         `-e` engine presets (`grampa`, `pw`, `sw-pw`, `dp`, `sw-dp`, `auto`) with mean +/- SD
         ribbons and `graph_scaling_grandma.py` binning.
      3. `new_engines_step_breakdown_and_memory.png`: New-runs-only phase breakdown and
         peak RSS memory scaling across the 6 `-e` engines.
      4. `new_family_comparison_and_speedup_vs_grampa.png`: New-runs-only speedup over
         GRAMPA across binned taxa/GTs and per-family runtime comparison across all
         dataset families (`ding`, `keon`, `wise`, `zhao`, `kall`, `mb`, ...).
      5. `optim_32_heatmap_and_ablation.png`: 33-config runtime heatmap + 5-bit ablation
         (bit 4 = Pairwise DP in new runs).
      6. `exact_vs_const_score_diff.png`: Proposition 2.1(b) constant-state over-counts.
      7. `scaling_old_vs_new_binned.png` (when `--old` is given): Binned scaling comparing
         old GRANDMA (`optim_0..15` only) vs new GRANDMA + legacy GRAMPA.
      8. `speedup_new_vs_old_and_grampa.png` (when `--old` is given): Speedup bars/curves
         for comparable `optim_0..15` and GRAMPA vs `-e auto`.
      9. `step_breakdown_old_vs_new.png` (when `--old` is given): Phase breakdown on
         representative datasets (old `optim_0..15` vs new).

Usage:
  python scripts/benchmark_report.py --new scale_test_new --old scale_test_old --out analysis/
  python scripts/benchmark_report.py --new scale_regression_test --old scale_test --toml scale.toml --out analysis/
  python scripts/benchmark_report.py --new scale_test_new --out analysis/ --strict
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd
from ete3 import Tree

ALL_OPTIM_CONFIGS = [f"optim_{i}" for i in range(32)] + ["routed", "mswdp"]
OLD_COMPARABLE_MAX_OPTIM = 15  # Only optim_0..15 are comparable to old scale tests (bit 4 != DP in old)
CONST_CONFIGS = [f"optim_{i}" for i in range(32) if not (i & 8)]
EXACT_CONFIGS = [f"optim_{i}" for i in range(32) if (i & 8)] + ["routed", "mswdp"]
ENGINE_DIR_ALIASES = {"routed": ("routed", "auto")}

# Exact dataset binning from scripts/graph_scaling_grandma.py
TAXA_RANGES: Dict[Tuple[int, int], int] = {
    (10, 14): 11,  # 12 (ding), 10 (kall, mb)
    (15, 19): 16,  # 15 (kall, mb, wise), 16 (zhao), 18 (keon)
    (20, 29): 20,
    (30, 39): 30,
    (40, 49): 40,
    (60, 69): 60,
    (80, 89): 84,  # 82 (mb), 86 (kall)
}
TAXA_SCALING_GT_WINDOW = (200, 300)  # Fixed ~250 GTs buffer
GT_SCALING_MAX_TAXA = 20             # Keep taxa < 20 (10-19 range) for GT volume averaging

# Mapping of the 7 `-e` engine presets to their exact `--optim` bitmasks (config.py ENGINES)
ENGINE_SPECS = [
    # (engine_key, fallback_optim_cfg, display_label, color, linestyle, marker, lw)
    ("grampa", "optim_3",  "-e grampa (const pw, o3)",       "#8c564b", "--", "^", 2.0),
    ("pw",     "optim_11", "-e pw (exact pw, o11)",          "#ff7f0e", "-.", "s", 2.0),
    ("sw-pw",  "optim_15", "-e sw-pw (exact sweep+pw, o15)", "#1f77b4", "-",  "o", 2.2),
    ("dp",     "optim_27", "-e dp (exact DP, o27)",          "#9467bd", ":",  "P", 2.1),
    ("sw-dp",  "optim_31", "-e sw-dp (exact sweep+DP, o31)", "#17becf", "-.", "D", 2.1),
    ("routed", "routed",   "-e routed (exact sweep + DP)",   "#2ca02c", "-",  "*", 2.5),
    ("mswdp",  "mswdp",    "-e mswdp (default TS-DP)",       "#e31a1c", "-",  "X", 2.7),
]

# Structured 32-optim visual encoding:
#   Color      <- macro regime (bit4=DP, bit3=Exact, bit2=Sweep) [8 distinct colors]
#   Line style <- micro bits   (bit1=Gray, bit0=Dedup)           [4 distinct dash patterns]
MACRO_FAMILY_STYLE: Dict[Tuple[int, int, int], Tuple[str, str]] = {
    # (dp, exact, sweep): (hex_color, legend_label)
    (0, 0, 0): ("#8c564b", "o0..3   Const PW"),
    (0, 0, 1): ("#1f77b4", "o4..7   Const Sweep"),
    (0, 1, 0): ("#ff7f0e", "o8..11  Exact PW"),
    (0, 1, 1): ("#17becf", "o12..15 Exact Sweep"),
    (1, 0, 0): ("#9467bd", "o16..19 Const DP [new]"),
    (1, 0, 1): ("#393b79", "o20..23 Const Sweep+DP [new]"),
    (1, 1, 0): ("#e377c2", "o24..27 Exact DP [new]"),
    (1, 1, 1): ("#2ca02c", "o28..31 Exact Sweep+DP [new]"),
}
MICRO_BIT_STYLE: Dict[Tuple[int, int], Tuple[object, float, float, str]] = {
    # (gray, dedup): (linestyle, linewidth, alpha, legend_label)
    (0, 0): (":",            1.15, 0.68, "+0  base (no dedup, no Gray)"),
    (0, 1): ("-.",           1.30, 0.78, "+1  dedup only"),
    (1, 0): ((0, (5, 2.5)),  1.45, 0.85, "+2  Gray only"),
    (1, 1): ("-",            1.75, 0.95, "+3  dedup + Gray"),
}


# --------------------------------------------------------------------------------------
# Helpers & Parsing
# --------------------------------------------------------------------------------------

def determine_complexity_class(x_vals, y_vals) -> str:
    """Empirical complexity class fit using Mean Squared Logarithmic Error (MSLE),
    matching scripts/graph_scaling_grandma.py."""
    valid = [(x, y) for x, y in zip(x_vals, y_vals) if x > 0 and y > 0 and not np.isnan(y)]
    if len(valid) < 3:
        return "N/A (insufficient data)"

    x = np.array([p[0] for p in valid], dtype=float)
    y = np.array([p[1] for p in valid], dtype=float)
    log_y = np.log(y)
    models: Dict[str, float] = {}

    def msle(y_pred) -> float:
        return float(np.sum((log_y - np.log(np.maximum(y_pred, 1e-10))) ** 2))

    try:
        a, b = np.polyfit(x, y, 1)
        models["O(N) [Linear]"] = msle(a * x + b)

        a, b = np.polyfit(np.log(x), y, 1)
        models["O(logN) [Logarithmic]"] = msle(a * np.log(x) + b)

        xn = x * np.log(x)
        a, b = np.polyfit(xn, y, 1)
        models["O(N logN) [Log-Linear]"] = msle(a * xn + b)

        k_poly, loga_poly = np.polyfit(np.log(x), log_y, 1)
        y_poly = np.exp(loga_poly) * (x ** k_poly)
        if 1.8 < k_poly < 2.2:
            pname = "O(N^2) [Quadratic]"
        elif 2.8 < k_poly < 3.2:
            pname = "O(N^3) [Cubic]"
        else:
            pname = f"O(N^{k_poly:.2f}) [Polynomial]"
        models[pname] = msle(y_poly)

        k_exp, loga_exp = np.polyfit(x, log_y, 1)
        models["O(e^N) [Exponential]"] = msle(np.exp(loga_exp) * np.exp(k_exp * x))

        k_ne, loga_ne = np.polyfit(x, np.log(y / x), 1)
        models["O(N e^N) [N*Exponential]"] = msle(np.exp(loga_ne) * x * np.exp(k_ne * x))

        k_le, loga_le = np.polyfit(x, np.log(y / np.maximum(np.log(x), 1e-10)), 1)
        models["O(logN e^N) [Log-Exponential]"] = msle(np.exp(loga_le) * np.log(x) * np.exp(k_le * x))
    except Exception:
        return "Fit Error"

    return min(models, key=models.get)


def map_taxa_bin(taxa: int) -> Optional[int]:
    for (lo, hi), mid in TAXA_RANGES.items():
        if lo <= taxa <= hi:
            return mid
    return None


def canon_newick_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    txt = path.read_text(errors="replace").strip()
    if not txt:
        return None
    if not txt.endswith(";"):
        txt += ";"
    t = Tree(txt, format=1)
    for leaf in t.iter_leaves():
        leaf.name = leaf.name.split("|", 1)[0].replace("*", "")

    def rec(n):
        return n.name if n.is_leaf() else "(" + ",".join(sorted(rec(c) for c in n.children)) + ")"

    return rec(t)


def parse_ds_meta(ds: str) -> Tuple[str, int, int]:
    """Parse `<family>_<gts>_gts_<taxa>_lvs` if present; otherwise generic metadata."""
    m = re.match(r"^([A-Za-z0-9]+)_(\d+)_gts_(\d+)_lvs$", ds)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3))
    return ds.split("_", 1)[0], 0, 0


def short_label(ds: str) -> str:
    fam, gts, lvs = parse_ds_meta(ds)
    if gts == 0 and lvs == 0:
        return ds
    # Fixed-250-GT taxa-scaling families (kall, mb) vs fixed-taxa GT-scaling families (ding, keon, wise, zhao)
    if fam in ("kall", "mb") and gts == 250:
        return f"{fam}_{lvs}t"
    return f"{fam}_{gts}g_{lvs}t"


def parse_toml_datasets(toml_path: Path) -> List[str]:
    """Extract dataset directory basenames from a runner TOML without external tomli deps."""
    txt = toml_path.read_text(encoding="utf-8", errors="replace")
    try:
        import tomllib
        cfg = tomllib.loads(txt)
        names: List[str] = []
        for grp in cfg.get("datasets", []):
            for p in grp.get("paths", []):
                names.append(Path(p).name)
        return names
    except Exception:
        paths = re.findall(r'["\']([^"\']*_\d+_gts_\d+_lvs)["\']', txt)
        return [Path(p).name for p in paths]


def discover_datasets(new_root: Path, old_root: Optional[Path] = None,
                      toml_path: Optional[Path] = None) -> List[str]:
    names = set()
    if toml_path and toml_path.is_file():
        names.update(parse_toml_datasets(toml_path))
    if new_root.is_dir():
        for p in new_root.iterdir():
            if p.is_dir() and not p.name.startswith("."):
                names.add(p.name)
    if old_root and old_root.is_dir() and not toml_path:
        for p in old_root.iterdir():
            if p.is_dir() and any((p / sub).is_dir() for sub in ("grampa", "optim_0", "optim_7")):
                names.add(p.name)
    return sorted(names, key=lambda d: (parse_ds_meta(d)[0], parse_ds_meta(d)[1], parse_ds_meta(d)[2], d))


def parse_scores_file(path: Path) -> Dict[int, Tuple[str, str, float]]:
    out: Dict[int, Tuple[str, str, float]] = {}
    if not path.is_file():
        return out
    with open(path, "r", errors="replace") as f:
        for i, line in enumerate(f):
            if i == 0 or not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            try:
                idx = int(parts[0])
                sc = float(parts[3])
            except ValueError:
                continue
            out[idx] = (parts[1], parts[2], sc)
    return out


def parse_benchmarks_tsv(path: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not path.is_file():
        return out
    with open(path, "r", errors="replace") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) >= 2 and row[0] != "Step":
                try:
                    out[row[0]] = out.get(row[0], 0.0) + float(row[1])
                except ValueError:
                    pass
    return out


def parse_run(run_dir: Path, is_grampa: bool = False) -> dict:
    rec = {
        "exists": run_dir.is_dir(),
        "complete": False,
        "status": "missing",
        "total_s": np.nan,
        "wall_s": np.nan,
        "best_score": np.nan,
        "best_mt_idx": None,
        "best_mt_str": None,
        "final_canon": None,
        "n_mts_counted": None,
        "n_gts_filtered": None,
        "n_gts_kept": None,
        "pool_started": False,
        "auto_sweep_gts": None,
        "auto_dp_gts": None,
        "steps": {},
        "scores_table": {},
        "peak_rss_mb": np.nan,
    }
    if not run_dir.is_dir():
        return rec

    rjson = run_dir / "runner.json"
    if rjson.is_file():
        try:
            rj = json.loads(rjson.read_text())
            rec["wall_s"] = rj.get("wall_s", np.nan)
            rec["status"] = rj.get("status", "unknown")
            if rj.get("max_rss_mb") is not None:
                rec["peak_rss_mb"] = float(rj["max_rss_mb"])
        except Exception:
            pass

    log_path = run_dir / ("grampa.log" if is_grampa else "grandma.log")
    if not log_path.is_file():
        logs = sorted(p for p in run_dir.glob("*.log") if "benchmark" not in p.name)
        log_path = logs[0] if logs else log_path
    if not log_path.is_file():
        return rec

    text = log_path.read_text(errors="replace")
    m_time = re.findall(r"Total execution time:\s+([\d.]+)\s+seconds", text)
    if m_time:
        rec["total_s"] = float(m_time[-1])
        rec["complete"] = True
        if rec["status"] == "missing":
            rec["status"] = "ok"
    else:
        rec["status"] = "incomplete"

    if "FATAL EXCEPTION" in text or "Traceback (most recent call last)" in text:
        rec["complete"] = False
        rec["status"] = "crash"

    m_score = re.findall(r"# Score = (-?[\d.]+)", text)
    if m_score:
        rec["best_score"] = float(m_score[-1])

    m_mt = re.findall(r"The MUL-tree with the minimum parsimony score is MT-(\d+):\s*(.+)", text)
    if m_mt:
        rec["best_mt_idx"] = int(m_mt[-1][0])
        rec["best_mt_str"] = m_mt[-1][1].strip()
    elif re.search(r"minimum parsimony score is the singly-labeled tree", text):
        rec["best_mt_idx"] = 0

    m_cnt = re.findall(r"Success:\s+(\d+)\s+(?:total|single)\s+MUL-trees", text)
    if m_cnt:
        rec["n_mts_counted"] = int(m_cnt[-1])

    m_filt = re.findall(r"Success:\s+(\d+)\s+gts over cap", text)
    if m_filt:
        rec["n_gts_filtered"] = int(m_filt[-1])
    elif is_grampa:
        m_gf = re.findall(r"Filtering gene trees over group cap\s+Success:\s+(\d+)", text)
        if m_gf:
            rec["n_gts_filtered"] = int(m_gf[-1])

    m_kept = re.findall(r"Writing filtered gene trees to file\s+Success:\s+(\d+)\s+gene trees written", text)
    if m_kept:
        rec["n_gts_kept"] = int(m_kept[-1])

    rec["pool_started"] = "Started a worker pool:" in text

    m_auto = re.findall(r"Routing gene trees \(sweep or DP\)\s+Success:\s+(\d+)\s+by sweep,\s+(\d+)\s+by DP", text)
    if m_auto:
        rec["auto_sweep_gts"] = int(m_auto[-1][0])
        rec["auto_dp_gts"] = int(m_auto[-1][1])

    if np.isnan(rec["peak_rss_mb"]):
        rss_vals = []
        for line in text.splitlines():
            if re.match(r"^#\s+\d{2}\.\d{2}\.\d{4}", line):
                parts = re.split(r"\s{2,}", line.strip())
                if len(parts) >= 7:
                    try:
                        rss_vals.append(float(parts[6]))
                    except ValueError:
                        pass
        if rss_vals:
            rec["peak_rss_mb"] = max(rss_vals)

    if is_grampa:
        steps = {}
        for line in text.splitlines():
            if re.match(r"^#\s+\d{2}\.\d{2}\.\d{4}", line):
                parts = re.split(r"\s{2,}", line.strip())
                if len(parts) >= 6 and not parts[2].startswith("INFO:"):
                    try:
                        steps[parts[2].strip()] = float(parts[5].strip())
                    except ValueError:
                        pass
        rec["steps"] = steps
        rec["scores_table"] = parse_scores_file(run_dir / "grampa-scores.txt")
        if rec["best_mt_idx"] is None and rec["scores_table"]:
            with open(run_dir / "grampa-scores.txt", "r", errors="replace") as f:
                for i, line in enumerate(f):
                    if i == 1:
                        p = line.rstrip("\n").split("\t")
                        rec["best_mt_idx"] = int(p[0])
                        rec["best_score"] = float(p[3])
                        raw_t = re.sub(r"<\d+>", "", p[4].replace("+", "").replace("*", ""))
                        if not raw_t.endswith(";"):
                            raw_t += ";"
                        t = Tree(raw_t, format=9)
                        def _rec(n):
                            return n.name if n.is_leaf() else "(" + ",".join(sorted(_rec(c) for c in n.children)) + ")"
                        rec["final_canon"] = _rec(t)
                        break
    else:
        bench_files = sorted(run_dir.glob("*-benchmarks.txt"))
        if bench_files:
            rec["steps"] = parse_benchmarks_tsv(bench_files[0])
        score_files = sorted(run_dir.glob("*-scores.txt"))
        if score_files:
            rec["scores_table"] = parse_scores_file(score_files[0])
        rec["final_canon"] = canon_newick_file(run_dir / "final_multree.tre")

    return rec


def step_buckets(steps: Dict[str, float]) -> Dict[str, float]:
    build = (
        steps.get("Building MUL-trees", 0.0)
        + steps.get("Building selected MUL-trees", 0.0)
        + steps.get("Building heavy MUL-trees", 0.0)
    )
    coll_filt = (
        steps.get("Collapsing gene tree groupings", 0.0)
        + steps.get("Filtering gene trees over group cap", 0.0)
        + steps.get("Collapsing selected gene tree groupings", 0.0)
        + steps.get("Collapsing groups for selected candidates", 0.0)
        + steps.get("Collapsing heavy gene tree groupings", 0.0)
        + steps.get("Routing gene trees (sweep or DP)", 0.0)
    )
    recon = steps.get("Reconciliation", 0.0) + steps.get("Sweeping candidate placements", 0.0)
    io_other = (
        steps.get("Reading species tree", 0.0)
        + steps.get("Reading gene trees", 0.0)
        + steps.get("Writing filtered gene trees to file", 0.0)
        + steps.get("Getting maps for relevant trees", 0.0)
        + steps.get("Writing detailed output file", 0.0)
        + steps.get("Writing main output files", 0.0)
        + steps.get("Plotting score distribution", 0.0)
        + steps.get("Archiving pickle directory", 0.0)
    )
    return {
        "build_s": build,
        "collapse_filter_s": coll_filt,
        "recon_sweep_s": recon,
        "io_other_s": io_other,
    }


def _resolve_engine_config(new_data: Dict[Tuple[str, str], dict], ds: str,
                           engine_key: str, fallback_optim: str) -> Optional[dict]:
    """Return explicit `<ds>/<engine_key>` run if present, else the exact bitmask `<ds>/<fallback_optim>`."""
    explicit = new_data.get((ds, f"engine_{engine_key}"))
    if explicit and explicit["complete"]:
        return explicit
    rec = new_data.get((ds, fallback_optim))
    return rec if (rec and rec["complete"]) else None


def _aggregate_taxa_bins(sub_df: pd.DataFrame, value_col: str = "total_s") -> Tuple[List[int], np.ndarray, np.ndarray, List[int]]:
    """Aggregate `value_col` over `graph_scaling_grandma.py` taxa bins (200 <= GTs <= 300)."""
    filt = sub_df[(sub_df["gts"] >= TAXA_SCALING_GT_WINDOW[0]) &
                  (sub_df["gts"] <= TAXA_SCALING_GT_WINDOW[1]) &
                  sub_df[value_col].notna()]
    bins: Dict[int, List[float]] = defaultdict(list)
    for _, row in filt.iterrows():
        b = map_taxa_bin(int(row["taxa"]))
        if b is not None:
            bins[b].append(float(row[value_col]))
    xs = sorted(bins.keys())
    means = np.array([np.mean(bins[x]) for x in xs], dtype=float)
    stds = np.array([np.std(bins[x]) for x in xs], dtype=float)
    counts = [len(bins[x]) for x in xs]
    return xs, means, stds, counts


def _aggregate_gt_bins(sub_df: pd.DataFrame, value_col: str = "total_s") -> Tuple[List[int], np.ndarray, np.ndarray, List[int]]:
    """Aggregate `value_col` over GT volume for datasets with Taxa < 20 (graph_scaling_grandma.py)."""
    filt = sub_df[(sub_df["taxa"] < GT_SCALING_MAX_TAXA) &
                  (sub_df["gts"] > 0) &
                  sub_df[value_col].notna()]
    bins: Dict[int, List[float]] = defaultdict(list)
    for _, row in filt.iterrows():
        bins[int(row["gts"])].append(float(row[value_col]))
    xs = sorted(bins.keys())
    means = np.array([np.mean(bins[x]) for x in xs], dtype=float)
    stds = np.array([np.std(bins[x]) for x in xs], dtype=float)
    counts = [len(bins[x]) for x in xs]
    return xs, means, stds, counts


def _apply_human_log_yaxis(ax, y_max: Optional[float] = None, y_min: float = 0.5) -> None:
    ticks = [0.5, 1, 10, 60, 600, 3600, 36000, 86400, 129600]
    labels = ["0.5s", "1s", "10s", "1m", "10m", "1h", "10h", "24h", "36h"]
    ax.set_yscale("log")
    if y_max is not None and y_max > 0:
        hi = min(t for t in ticks if t >= y_max) if any(t >= y_max for t in ticks) else y_max * 1.5
        lo = min(y_min, 1.0)
        sel = [(t, l) for t, l in zip(ticks, labels) if lo <= t <= hi]
        if sel:
            ax.yaxis.set_major_locator(FixedLocator([t for t, _ in sel]))
            ax.set_yticklabels([l for _, l in sel])
        ax.set_ylim(lo, hi * 1.15)
    else:
        ax.yaxis.set_major_locator(FixedLocator(ticks[1:]))
        ax.set_yticklabels(labels[1:])


def _apply_human_linear_yaxis(ax, y_max: float) -> None:
    if y_max <= 0 or np.isnan(y_max):
        return
    if y_max <= 120:
        ticks = [0, 15, 30, 60, 90, 120]
        labels = ["0s", "15s", "30s", "1m", "1.5m", "2m"]
    elif y_max <= 360:
        ticks = [0, 30, 60, 120, 180, 240, 300, 360]
        labels = ["0s", "30s", "1m", "2m", "3m", "4m", "5m", "6m"]
    elif y_max <= 1200:
        ticks = [0, 60, 120, 240, 480, 720, 960, 1200]
        labels = ["0s", "1m", "2m", "4m", "8m", "12m", "16m", "20m"]
    else:
        step = max(300, int(np.ceil(y_max / 6 / 300.0) * 300))
        ticks = list(range(0, int(y_max * 1.15) + step, step))
        labels = [f"{t}s" if t < 60 else (f"{t // 60}m" if t < 3600 else f"{t / 3600:.1f}h") for t in ticks]
    sel = [(t, l) for t, l in zip(ticks, labels) if t <= y_max * 1.25]
    if len(sel) >= 2:
        ax.yaxis.set_major_locator(FixedLocator([t for t, _ in sel]))
        ax.set_yticklabels([l for _, l in sel])
    ax.set_ylim(0, max(y_max * 1.12, 1.0))


# --------------------------------------------------------------------------------------
# Core Report Generation
# --------------------------------------------------------------------------------------

def generate_report(
    new_root: Path,
    out_dir: Path,
    old_root: Optional[Path] = None,
    datasets: Optional[List[str]] = None,
    toml_path: Optional[Path] = None,
) -> Dict[str, int]:
    """Parse benchmarks, verify parity & Prop. 2.1(b), save CSVs, Markdown summary, and PNG plots.

    Returns counts of mismatches (`old_vs_new`, `grampa`, `const_class`, `exact_class`, `prop21_violations`).
    """
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    ds_list = datasets or discover_datasets(new_root, old_root, toml_path=toml_path)
    if not ds_list:
        raise ValueError(f"No dataset directories found under {new_root}")

    # Discover old optim configs, STRICTLY restricting to optim_0..15 (bit 4 meant something
    # else in old scale tests, NOT pairwise DP; optim_16..31 in old_root are incomparable).
    old_optims_set = set()
    skipped_old_high_optims = set()
    if old_root and old_root.is_dir():
        for ds in ds_list:
            ds_dir = old_root / ds
            if ds_dir.is_dir():
                for sub in ds_dir.iterdir():
                    if sub.is_dir() and sub.name.startswith("optim_"):
                        try:
                            idx = int(sub.name.split("_", 1)[1])
                        except ValueError:
                            continue
                        if 0 <= idx <= OLD_COMPARABLE_MAX_OPTIM:
                            old_optims_set.add(sub.name)
                        else:
                            skipped_old_high_optims.add(sub.name)
    old_optims = sorted(old_optims_set, key=lambda c: int(c.split("_")[1]))

    old_data: Dict[Tuple[str, str], dict] = {}
    new_data: Dict[Tuple[str, str], dict] = {}

    for ds in ds_list:
        if old_root:
            old_data[(ds, "grampa")] = parse_run(old_root / ds / "grampa", is_grampa=True)
            for cfg in old_optims:
                old_data[(ds, cfg)] = parse_run(old_root / ds / cfg, is_grampa=False)
        for cfg in ALL_OPTIM_CONFIGS:
            cdir = new_root / ds / cfg
            if not cdir.is_dir():
                for alias in ENGINE_DIR_ALIASES.get(cfg, ()):
                    if (new_root / ds / alias).is_dir():
                        cdir = new_root / ds / alias
                        break
            new_data[(ds, cfg)] = parse_run(cdir, is_grampa=False)
        # Also detect optional explicit `-e` named folders if present in new_root
        for ekey, _, _, _, _, _, _ in ENGINE_SPECS:
            if ekey not in ("routed", "mswdp"):
                edir = new_root / ds / ekey
                if edir.is_dir():
                    new_data[(ds, f"engine_{ekey}")] = parse_run(edir, is_grampa=False)

    report_lines: List[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        report_lines.append(msg)

    log("# GRANDMA Scaling Benchmark Verification & Analysis Summary")
    log("")

    new_core_items = [(k, v) for k, v in new_data.items() if k[1] in ALL_OPTIM_CONFIGS]
    new_ok = sum(1 for _, v in new_core_items if v["complete"])
    completed_ds = [ds for ds in ds_list if all(new_data[(ds, c)]["complete"] for c in ALL_OPTIM_CONFIGS)]
    active_ds = [ds for ds in ds_list if any(new_data[(ds, c)]["complete"] for c in ALL_OPTIM_CONFIGS)]
    failed_new = [(k, v["status"]) for k, v in new_core_items if v["status"] in ("crash", "failed", "error")]
    pending_new = [(k, v["status"]) for k, v in new_core_items
                   if not v["complete"] and v["status"] not in ("crash", "failed", "error")]

    families_present = sorted({parse_ds_meta(ds)[0] for ds in active_ds})
    log("## 1. Run Completion Status")
    log(f"- Datasets discovered: **{len(ds_list)}** (active: **{len(active_ds)}**, families: `{', '.join(families_present)}`)")
    log(f"- New benchmark jobs complete: **{new_ok} / {len(new_core_items)}**")
    log(f"- Fully completed datasets (all {len(ALL_OPTIM_CONFIGS)} configs): **{len(completed_ds)} / {len(ds_list)}**")
    log(f"- Failed/crashed jobs: **{len(failed_new)}** | Pending/running: **{len(pending_new)}**")
    if old_root:
        log(f"- Comparable old GRANDMA configs (`optim_0..15` only): **{len(old_optims)}** (`{', '.join(old_optims)}`)")
        if skipped_old_high_optims:
            log(f"- Skipped **{len(skipped_old_high_optims)}** old `optim_16..31` config(s) in `--old` "
                f"(bit 4 had a different meaning in old runs; DP bit 4 applies to new runs only).")

    # --- 2. Exact Parity: New vs Old (optim_0..15 ONLY) & Legacy GRAMPA ---
    old_vs_new_mismatches = []
    old_vs_new_checked = 0
    grampa_mismatches = []
    grampa_checked = 0
    if old_root:
        log("\n## 2. Exact Parity: New vs Old (`optim_0..15`) & GRAMPA")
        for ds in ds_list:
            for cfg in old_optims:
                o, n = old_data[(ds, cfg)], new_data[(ds, cfg)]
                if not o["complete"] or not n["complete"]:
                    continue
                old_vs_new_checked += 1
                errs = []
                if abs(o["best_score"] - n["best_score"]) > 1e-6:
                    errs.append(f"best_score old={o['best_score']} vs new={n['best_score']}")
                if o["best_mt_idx"] != n["best_mt_idx"]:
                    errs.append(f"best_mt_idx old={o['best_mt_idx']} vs new={n['best_mt_idx']}")
                if o["final_canon"] != n["final_canon"]:
                    errs.append("final_multree topology differs")
                if o["n_gts_filtered"] != n["n_gts_filtered"]:
                    errs.append(f"filtered_gts old={o['n_gts_filtered']} vs new={n['n_gts_filtered']}")
                if o["scores_table"] and n["scores_table"]:
                    if set(o["scores_table"]) != set(n["scores_table"]):
                        errs.append(f"MT count diff old={len(o['scores_table'])} vs new={len(n['scores_table'])}")
                    else:
                        sc_diffs = [k for k in o["scores_table"]
                                    if abs(o["scores_table"][k][2] - n["scores_table"][k][2]) > 1e-6]
                        if sc_diffs:
                            errs.append(f"{len(sc_diffs)} candidate MT score diffs")
                if errs:
                    old_vs_new_mismatches.append((ds, cfg, "; ".join(errs)))
        log(f"- Checked **{old_vs_new_checked}** `(dataset, optim_0..15)` pairs vs old GRANDMA: "
            f"**{len(old_vs_new_mismatches)}** mismatches")
        for m in old_vs_new_mismatches[:20]:
            log(f"  - MISMATCH {m[0]} / {m[1]}: {m[2]}")

        for ds in ds_list:
            g, n0 = old_data[(ds, "grampa")], new_data[(ds, "optim_0")]
            if not g["complete"] or not n0["complete"]:
                continue
            grampa_checked += 1
            errs = []
            if abs(g["best_score"] - n0["best_score"]) > 1e-6:
                errs.append(f"score grampa={g['best_score']} vs optim_0={n0['best_score']}")
            if g["best_mt_idx"] != n0["best_mt_idx"]:
                sc_at_g = n0["scores_table"].get(g["best_mt_idx"], (None, None, np.nan))[2]
                if np.isnan(sc_at_g) or abs(sc_at_g - n0["best_score"]) > 1e-6:
                    errs.append(f"mt_idx grampa={g['best_mt_idx']} vs optim_0={n0['best_mt_idx']}")
            if errs:
                grampa_mismatches.append((ds, "; ".join(errs)))
        log(f"- Checked **{grampa_checked}** datasets `new optim_0` vs legacy `GRAMPA`: "
            f"**{len(grampa_mismatches)}** score mismatches")

    # --- 3. Internal Consistency Across All 33 New Configs (bit 4 = DP in new runs) ---
    log("\n## 3. Internal Consistency Across All 32 New `optim` Modes (`0..31`, bit 4 = DP) + `auto`")
    const_mismatches, exact_mismatches, exact_gt_const_violations, score_diff_rows = [], [], [], []
    for ds in ds_list:
        ref_c = new_data[(ds, "optim_1")]
        ref_e = new_data[(ds, "optim_8")]
        for cfg in CONST_CONFIGS:
            cur = new_data[(ds, cfg)]
            if not cur["complete"] or not ref_c["complete"]:
                continue
            errs = []
            if abs(cur["best_score"] - ref_c["best_score"]) > 1e-6:
                errs.append(f"best_score={cur['best_score']} != {ref_c['best_score']}")
            if cur["final_canon"] != ref_c["final_canon"]:
                errs.append("best MT topology differs")
            if cur["n_gts_filtered"] != ref_c["n_gts_filtered"]:
                errs.append(f"filtered_gts={cur['n_gts_filtered']} != {ref_c['n_gts_filtered']}")
            if cfg != "optim_0":
                if cur["best_mt_idx"] != ref_c["best_mt_idx"]:
                    errs.append(f"best_mt_idx={cur['best_mt_idx']} != {ref_c['best_mt_idx']}")
                sc_diffs = [k for k in ref_c["scores_table"]
                            if k not in cur["scores_table"]
                            or abs(cur["scores_table"][k][2] - ref_c["scores_table"][k][2]) > 1e-6]
                if sc_diffs or len(cur["scores_table"]) != len(ref_c["scores_table"]):
                    errs.append(f"{len(sc_diffs)} MT score diffs vs optim_1")
            if errs:
                const_mismatches.append((ds, cfg, "; ".join(errs)))

        for cfg in EXACT_CONFIGS:
            cur = new_data[(ds, cfg)]
            if not cur["complete"] or not ref_e["complete"]:
                continue
            errs = []
            if abs(cur["best_score"] - ref_e["best_score"]) > 1e-6:
                errs.append(f"best_score={cur['best_score']} != {ref_e['best_score']}")
            if cur["best_mt_idx"] != ref_e["best_mt_idx"]:
                errs.append(f"best_mt_idx={cur['best_mt_idx']} != {ref_e['best_mt_idx']}")
            if cur["final_canon"] != ref_e["final_canon"]:
                errs.append("best MT topology differs")
            if cur["n_gts_filtered"] != ref_e["n_gts_filtered"]:
                errs.append(f"filtered_gts={cur['n_gts_filtered']} != {ref_e['n_gts_filtered']}")
            sc_diffs = [k for k in ref_e["scores_table"]
                        if k not in cur["scores_table"]
                        or abs(cur["scores_table"][k][2] - ref_e["scores_table"][k][2]) > 1e-6]
            if sc_diffs or len(cur["scores_table"]) != len(ref_e["scores_table"]):
                errs.append(f"{len(sc_diffs)} MT score diffs vs optim_8")
            if errs:
                exact_mismatches.append((ds, cfg, "; ".join(errs)))

        if ref_c["complete"] and ref_e["complete"]:
            n_strictly_lower = 0
            max_gap = 0.0
            for k in ref_c["scores_table"]:
                if k in ref_e["scores_table"]:
                    sc_c, sc_e = ref_c["scores_table"][k][2], ref_e["scores_table"][k][2]
                    if sc_e > sc_c + 1e-6:
                        exact_gt_const_violations.append((ds, k, sc_e, sc_c))
                    elif sc_e < sc_c - 1e-6:
                        n_strictly_lower += 1
                        max_gap = max(max_gap, sc_c - sc_e)
            fam, gts, lvs = parse_ds_meta(ds)
            score_diff_rows.append({
                "dataset": ds, "family": fam, "gts": gts, "taxa": lvs,
                "filtered_gts": ref_c["n_gts_filtered"],
                "n_mts": max(0, len(ref_c["scores_table"]) - 1),
                "const_score": ref_c["best_score"], "const_mt_idx": ref_c["best_mt_idx"],
                "exact_score": ref_e["best_score"], "exact_mt_idx": ref_e["best_mt_idx"],
                "best_score_gap": ref_c["best_score"] - ref_e["best_score"],
                "same_best_mt": ref_c["best_mt_idx"] == ref_e["best_mt_idx"],
                "mts_exact_lt_const": n_strictly_lower, "max_mt_gap": max_gap,
                "routed_sweep_gts": new_data[(ds, "routed")]["auto_sweep_gts"],
                "routed_dp_gts": new_data[(ds, "routed")]["auto_dp_gts"],
            })

    log(f"- Constant-state class (`optim_0..7, 16..23`): **{len(const_mismatches)}** mismatches")
    log(f"- Exact-state class (`optim_8..15, 24..31, routed, mswdp`): **{len(exact_mismatches)}** mismatches")
    log(f"- Proposition 2.1(b) (`exact <= const` on every candidate MT): **{len(exact_gt_const_violations)}** violations")

    # --- 4. Master DataFrames & CSVs ---
    rows = []
    for ds in ds_list:
        fam, gts, lvs = parse_ds_meta(ds)
        tbin = map_taxa_bin(lvs)
        if old_root:
            for label, is_g in [("grampa", True)] + [(c, False) for c in old_optims]:
                r = old_data[(ds, label)]
                if not r["exists"]:
                    continue
                b = step_buckets(r["steps"])
                rows.append({
                    "version": "grampa" if is_g else "old", "dataset": ds, "family": fam,
                    "gts": gts, "taxa": lvs, "taxa_bin": tbin, "config": label,
                    "complete": r["complete"], "total_s": r["total_s"], "wall_s": r["wall_s"],
                    "best_score": r["best_score"], "best_mt_idx": r["best_mt_idx"],
                    "peak_rss_mb": r["peak_rss_mb"], **b,
                    "compute_s": b["build_s"] + b["collapse_filter_s"] + b["recon_sweep_s"],
                })
        for cfg in ALL_OPTIM_CONFIGS:
            r = new_data[(ds, cfg)]
            if not r["exists"]:
                continue
            b = step_buckets(r["steps"])
            rows.append({
                "version": "new", "dataset": ds, "family": fam, "gts": gts, "taxa": lvs,
                "taxa_bin": tbin, "config": cfg, "complete": r["complete"],
                "total_s": r["total_s"], "wall_s": r["wall_s"],
                "best_score": r["best_score"], "best_mt_idx": r["best_mt_idx"],
                "peak_rss_mb": r["peak_rss_mb"], **b,
                "compute_s": b["build_s"] + b["collapse_filter_s"] + b["recon_sweep_s"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "all_runs_summary.csv", index=False)
    df_diff = pd.DataFrame(score_diff_rows)
    df_diff.to_csv(out_dir / "exact_vs_const_scores.csv", index=False)

    # Speedup table (strictly old optim_0..15 + legacy GRAMPA)
    speed_rows = []
    for ds in ds_list:
        fam, gts, lvs = parse_ds_meta(ds)
        row = {"dataset": ds, "family": fam, "gts": gts, "taxa": lvs, "taxa_bin": map_taxa_bin(lvs)}
        g = old_data.get((ds, "grampa")) if old_root else None
        row["grampa_s"] = g["total_s"] if (g and g["complete"]) else np.nan
        for cfg in old_optims:
            o, n = old_data[(ds, cfg)], new_data[(ds, cfg)]
            row[f"old_{cfg}_s"] = o["total_s"] if o["complete"] else np.nan
            row[f"new_{cfg}_s"] = n["total_s"] if n["complete"] else np.nan
            row[f"speedup_{cfg}"] = (o["total_s"] / n["total_s"]) if (o["complete"] and n["complete"] and n["total_s"] > 0) else np.nan
            row[f"old_{cfg}_recon_s"] = step_buckets(o["steps"])["recon_sweep_s"] if o["complete"] else np.nan
            row[f"new_{cfg}_recon_s"] = step_buckets(n["steps"])["recon_sweep_s"] if n["complete"] else np.nan
        for cfg in ("optim_3", "optim_11", "optim_15", "optim_27", "optim_31", "routed", "mswdp"):
            n = new_data[(ds, cfg)]
            row[f"new_{cfg}_s"] = n["total_s"] if n["complete"] else np.nan
            row[f"new_{cfg}_recon_s"] = step_buckets(n["steps"])["recon_sweep_s"] if n["complete"] else np.nan
        if g and g["complete"] and new_data[(ds, "routed")]["complete"]:
            row["speedup_grampa_vs_routed"] = g["total_s"] / new_data[(ds, "routed")]["total_s"]
        if g and g["complete"] and new_data[(ds, "mswdp")]["complete"]:
            row["speedup_grampa_vs_mswdp"] = g["total_s"] / new_data[(ds, "mswdp")]["total_s"]
        if g and g["complete"] and new_data[(ds, "optim_15")]["complete"]:
            row["speedup_grampa_vs_sweep"] = g["total_s"] / new_data[(ds, "optim_15")]["total_s"]
        if g and g["complete"] and new_data[(ds, "optim_7")]["complete"]:
            row["speedup_grampa_vs_optim7"] = g["total_s"] / new_data[(ds, "optim_7")]["total_s"]
        speed_rows.append(row)
    df_speed = pd.DataFrame(speed_rows)
    df_speed.to_csv(out_dir / "speedup_comparison.csv", index=False)

    df_new = df[(df["version"] == "new") & (df["complete"])] if not df.empty else pd.DataFrame()
    piv_total = df_new.pivot(index="dataset", columns="config", values="total_s") if not df_new.empty else pd.DataFrame()
    piv_recon = df_new.pivot(index="dataset", columns="config", values="recon_sweep_s") if not df_new.empty else pd.DataFrame()

    # 5-bit ablation on NEW runs (bit 4 = Pairwise DP)
    bits = [
        (0, 1,  "Bit 0 (+1): GT De-duplication"),
        (1, 2,  "Bit 1 (+2): Gray-code Enumeration"),
        (2, 4,  "Bit 2 (+4): Target Sweep"),
        (3, 8,  "Bit 3 (+8): Exact Unit States"),
        (4, 16, "Bit 4 (+16): Pairwise DP [new]"),
    ]
    ablation_rows = []
    for _, mask, label in bits:
        tot_r, rec_r, tot_ns, rec_ns = [], [], [], []
        for i in range(32):
            if (i & mask) or i == 0:
                continue
            c_off, c_on = f"optim_{i}", f"optim_{i | mask}"
            if c_off in piv_total.columns and c_on in piv_total.columns:
                rt = (piv_total[c_off] / piv_total[c_on]).replace([np.inf, -np.inf], np.nan).dropna()
                rr = (piv_recon[c_off] / piv_recon[c_on]).replace([np.inf, -np.inf], np.nan).dropna()
                tot_r.extend(rt[rt > 0].tolist())
                rec_r.extend(rr[rr > 0].tolist())
                if not (i & 4):
                    tot_ns.extend(rt[rt > 0].tolist())
                    rec_ns.extend(rr[rr > 0].tolist())
        ablation_rows.append({
            "bit": label,
            "median_total_speedup_all": float(np.median(tot_r)) if tot_r else np.nan,
            "geomean_total_speedup_all": float(np.exp(np.mean(np.log(tot_r)))) if tot_r else np.nan,
            "median_recon_speedup_all": float(np.median(rec_r)) if rec_r else np.nan,
            "median_total_speedup_nonsweep": float(np.median(tot_ns)) if tot_ns else np.nan,
            "median_recon_speedup_nonsweep": float(np.median(rec_ns)) if rec_ns else np.nan,
        })
    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation.to_csv(out_dir / "bit_ablation.csv", index=False)

    if not piv_total.empty:
        piv_total.reindex(index=ds_list, columns=ALL_OPTIM_CONFIGS).round(2).to_csv(out_dir / "runtime_matrix_total_s.csv")
        piv_recon.reindex(index=ds_list, columns=ALL_OPTIM_CONFIGS).round(2).to_csv(out_dir / "runtime_matrix_recon_s.csv")

    # --- 5. Empirical Complexity & Bin-Mean Rankings (graph_scaling_grandma.py style) ---
    comp_rows = _compute_complexity_and_rankings(df, new_data, old_root is not None)
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(out_dir / "complexity_and_rankings.csv", index=False)
    if not df_comp.empty:
        log("\n## 4. Empirical Scaling Complexity & Binned Mean Runtime (Engines & GRAMPA)")
        log("| Tool / Engine | Taxa Avg/Bin (s) | Taxa Complexity | GT-Vol Avg/Bin (s) | GT-Vol Complexity |")
        log("| :--- | ---: | :--- | ---: | :--- |")
        for _, r in df_comp[df_comp["group"] == "engine"].iterrows():
            ta = f"{r['taxa_avg_bin_s']:.2f}" if pd.notna(r["taxa_avg_bin_s"]) else "—"
            ga = f"{r['gt_avg_bin_s']:.2f}" if pd.notna(r["gt_avg_bin_s"]) else "—"
            log(f"| `{r['label']}` | {ta} | {r['taxa_complexity']} | {ga} | {r['gt_complexity']} |")

    # --- 5b. Micro-Bit [Gray, Dedup] = +3 Optimality Check ---
    df_micro = _compute_micro_bits_ablation(piv_total, piv_recon)
    if not df_micro.empty:
        df_micro.to_csv(out_dir / "micro_bits_ablation.csv", index=False)
        log("\n## 5. Micro-Bit Verification: Bits [Gray, Dedup] = 3 (+3) Optimality Check")
        log("Checks how often `+3` (both Gray-code and GT De-duplication ON) beats `{+0, +1, +2}` within each macro family.")
        log("*(Note: in pure Pairwise DP families `o16..19` and `o24..27`, Gray-code bit 1 is unused so `+1` and `+3` execute identical DP code.)*")
        log("| Macro Family | n | Total Best (`+0`/`+1`/`+2`/`+3`) | `+3` Best (Total) | `+3` ≤2% Best (Total) | `+3` Best (Recon) | `+3` ≤2% Best (Recon) | Med Speedup (`+0`/`+3`) |")
        log("| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |")
        for _, r in df_micro.iterrows():
            dist = f"{int(r['tot_best_0'])}/{int(r['tot_best_1'])}/{int(r['tot_best_2'])}/{int(r['tot_best_3'])}"
            n_ds = int(r["n_datasets"])
            t3 = f"{int(r['tot_best_3'])}/{n_ds} ({r['tot_best_3_pct']:.1f}%)"
            t3w = f"{int(r['tot_within2_3'])}/{n_ds} ({r['tot_within2_3_pct']:.1f}%)"
            r3 = f"{int(r['rec_best_3'])}/{n_ds} ({r['rec_best_3_pct']:.1f}%)"
            r3w = f"{int(r['rec_within2_3'])}/{n_ds} ({r['rec_within2_3_pct']:.1f}%)"
            sp = f"{r['med_speedup_0_vs_3']:.3f}x" if pd.notna(r["med_speedup_0_vs_3"]) else "—"
            log(f"| `{r['macro_family']}` | {n_ds} | {dist} | {t3} | {t3w} | {r3} | {r3w} | {sp} |")

    # --- 6. Generate Plots ---
    _make_plots(df, df_speed, df_ablation, df_diff, piv_total, old_data, new_data,
                ds_list, active_ds, completed_ds, old_optims, plots_dir, has_old=old_root is not None)

    (out_dir / "verification_summary.md").write_text("\n".join(report_lines), encoding="utf-8")
    return {
        "old_vs_new": len(old_vs_new_mismatches),
        "grampa": len(grampa_mismatches),
        "const_class": len(const_mismatches),
        "exact_class": len(exact_mismatches),
        "prop21_violations": len(exact_gt_const_violations),
    }


def _compute_complexity_and_rankings(df: pd.DataFrame, new_data: Dict[Tuple[str, str], dict],
                                     has_old: bool) -> List[dict]:
    rows = []
    if df.empty:
        return rows
    df_c = df[df["complete"]]

    # Engine summary rows (legacy GRAMPA + 5 -e engines)
    engine_entries: List[Tuple[str, str, pd.DataFrame]] = []
    if has_old:
        sub_g = df_c[(df_c["version"] == "grampa") & (df_c["config"] == "grampa")]
        if not sub_g.empty:
            engine_entries.append(("engine", "GRAMPA 1.4 (original)", sub_g))
    for ekey, fb_cfg, lbl, *_ in ENGINE_SPECS:
        sub = df_c[(df_c["version"] == "new") & (df_c["config"] == fb_cfg)]
        if not sub.empty:
            engine_entries.append(("engine", lbl, sub))

    # All 33 new optim configs
    for cfg in ALL_OPTIM_CONFIGS:
        sub = df_c[(df_c["version"] == "new") & (df_c["config"] == cfg)]
        if not sub.empty:
            engine_entries.append(("all_new", cfg, sub))

    for grp, lbl, sub in engine_entries:
        tx, tm, _, _ = _aggregate_taxa_bins(sub, "total_s")
        gx, gm, _, _ = _aggregate_gt_bins(sub, "total_s")
        rows.append({
            "group": grp,
            "label": lbl,
            "taxa_bins_n": len(tx),
            "taxa_avg_bin_s": float(np.mean(tm)) if len(tm) else np.nan,
            "taxa_complexity": determine_complexity_class(tx, tm),
            "gt_bins_n": len(gx),
            "gt_avg_bin_s": float(np.mean(gm)) if len(gm) else np.nan,
            "gt_complexity": determine_complexity_class(gx, gm),
        })
    return rows


def _compute_micro_bits_ablation(piv_total: pd.DataFrame, piv_recon: pd.DataFrame) -> pd.DataFrame:
    """For each of the 8 macro families (bits [DP, Exact, Sweep]), verify how often
    Bits [Gray, Dedup] = 3 (+3) is strictly fastest (or within 2% noise) among {+0, +1, +2, +3}."""
    if piv_total.empty:
        return pd.DataFrame()
    rows: List[dict] = []
    # Keep running totals across (a) all 8 families and (b) 6 Gray-active families (excl. pure PW DP)
    agg = {
        "ALL 8 macro families": [0, 0, 0, 0, 0, 0, 0, 0, 0, []],
        "6 Gray-active families (excl. pure PW DP)": [0, 0, 0, 0, 0, 0, 0, 0, 0, []],
    }
    for (dp_b, ex_b, sw_b), (_, fam_lbl) in MACRO_FAMILY_STYLE.items():
        base = (dp_b << 4) | (ex_b << 3) | (sw_b << 2)
        cfgs = [f"optim_{base + k}" for k in range(4)]
        if not all(c in piv_total.columns for c in cfgs):
            continue
        sub_t = piv_total[cfgs].dropna()
        sub_r = piv_recon[cfgs].reindex(sub_t.index).dropna()
        common = sub_t.index.intersection(sub_r.index)
        if len(common) == 0:
            continue
        sub_t = sub_t.loc[common]
        sub_r = sub_r.loc[common]
        n = len(common)
        best_t = sub_t.idxmin(axis=1)
        best_r = sub_r.idxmin(axis=1)
        c0, c3 = cfgs[0], cfgs[3]
        tb = [int((best_t == cfgs[k]).sum()) for k in range(4)]
        rb = [int((best_r == cfgs[k]).sum()) for k in range(4)]
        tw2 = int((sub_t[c3] <= sub_t.min(axis=1) * 1.02).sum())
        rw2 = int((sub_r[c3] <= sub_r.min(axis=1) * 1.02).sum())
        ratios = (sub_t[c0] / sub_t[c3]).replace([np.inf, -np.inf], np.nan).dropna()
        ratios = ratios[ratios > 0]
        rows.append({
            "macro_family": fam_lbl,
            "gray_active": not (dp_b == 1 and sw_b == 0),
            "n_datasets": n,
            "tot_best_0": tb[0], "tot_best_1": tb[1], "tot_best_2": tb[2], "tot_best_3": tb[3],
            "tot_best_3_pct": 100.0 * tb[3] / n,
            "tot_within2_3": tw2, "tot_within2_3_pct": 100.0 * tw2 / n,
            "rec_best_0": rb[0], "rec_best_1": rb[1], "rec_best_2": rb[2], "rec_best_3": rb[3],
            "rec_best_3_pct": 100.0 * rb[3] / n,
            "rec_within2_3": rw2, "rec_within2_3_pct": 100.0 * rw2 / n,
            "med_speedup_0_vs_3": float(np.median(ratios)) if len(ratios) else np.nan,
        })
        buckets = ["ALL 8 macro families"]
        if not (dp_b == 1 and sw_b == 0):
            buckets.append("6 Gray-active families (excl. pure PW DP)")
        for bkey in buckets:
            acc = agg[bkey]
            acc[0] += n
            for k in range(4):
                acc[1 + k] += tb[k]
            acc[5] += tw2
            acc[6] += rb[3]
            acc[7] += rw2
            acc[9].extend(ratios.tolist())

    if rows:
        for bkey, acc in agg.items():
            n = acc[0]
            if n == 0:
                continue
            rows.append({
                "macro_family": bkey,
                "gray_active": "Gray-active" in bkey,
                "n_datasets": n,
                "tot_best_0": acc[1], "tot_best_1": acc[2], "tot_best_2": acc[3], "tot_best_3": acc[4],
                "tot_best_3_pct": 100.0 * acc[4] / n,
                "tot_within2_3": acc[5], "tot_within2_3_pct": 100.0 * acc[5] / n,
                "rec_best_0": np.nan, "rec_best_1": np.nan, "rec_best_2": np.nan, "rec_best_3": acc[6],
                "rec_best_3_pct": 100.0 * acc[6] / n,
                "rec_within2_3": acc[7], "rec_within2_3_pct": 100.0 * acc[7] / n,
                "med_speedup_0_vs_3": float(np.median(acc[9])) if acc[9] else np.nan,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Plotting Suite
# --------------------------------------------------------------------------------------

def _make_plots(
    df: pd.DataFrame,
    df_speed: pd.DataFrame,
    df_ablation: pd.DataFrame,
    df_diff: pd.DataFrame,
    piv_total: pd.DataFrame,
    old_data: Dict[Tuple[str, str], dict],
    new_data: Dict[Tuple[str, str], dict],
    ds_list: List[str],
    active_ds: List[str],
    completed_ds: List[str],
    old_optims: List[str],
    plots_dir: Path,
    has_old: bool,
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    plot_ds = active_ds if active_ds else ds_list
    ds_short = [short_label(d) for d in plot_ds]
    df_c = df[df["complete"]] if not df.empty else pd.DataFrame()
    df_new_c = df_c[df_c["version"] == "new"] if not df_c.empty else pd.DataFrame()

    # ==================================================================================
    # PLOT 1 (NEW ONLY — ALL 32 OPTIMS + AUTO): graph_scaling_grandma.py binning +
    # structured 8-color (DP, Exact, Sweep) x 4-linestyle (Gray, Dedup) scheme
    # ==================================================================================
    if not df_new_c.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.5, 6.8))
        ymax_t, ymax_g = 0.0, 0.0

        for i in range(32):
            cfg = f"optim_{i}"
            sub = df_new_c[df_new_c["config"] == cfg]
            if sub.empty:
                continue
            dp_b, ex_b, sw_b = (i >> 4) & 1, (i >> 3) & 1, (i >> 2) & 1
            gr_b, dd_b = (i >> 1) & 1, i & 1
            col, _ = MACRO_FAMILY_STYLE[(dp_b, ex_b, sw_b)]
            ls, lw, alpha, _ = MICRO_BIT_STYLE[(gr_b, dd_b)]

            tx, tm, _, _ = _aggregate_taxa_bins(sub, "total_s")
            if tx:
                ax1.plot(tx, tm, color=col, linestyle=ls, linewidth=lw, alpha=alpha,
                         marker="o" if (gr_b and dd_b) else None, markersize=3.8)
                ymax_t = max(ymax_t, float(np.max(tm)))

            gx, gm, _, _ = _aggregate_gt_bins(sub, "total_s")
            if gx:
                ax2.plot(gx, gm, color=col, linestyle=ls, linewidth=lw, alpha=alpha,
                         marker="o" if (gr_b and dd_b) else None, markersize=3.8)
                ymax_g = max(ymax_g, float(np.max(gm)))

        # Overlay `-e routed` and `-e mswdp` boldly on top
        sub_routed = df_new_c[df_new_c["config"] == "routed"]
        if not sub_routed.empty:
            tx, tm, _, _ = _aggregate_taxa_bins(sub_routed, "total_s")
            if tx:
                ax1.plot(tx, tm, color="#111111", linestyle="-", linewidth=2.4,
                         marker="*", markersize=8.5, zorder=10, label="-e routed")
                ymax_t = max(ymax_t, float(np.max(tm)))
            gx, gm, _, _ = _aggregate_gt_bins(sub_routed, "total_s")
            if gx:
                ax2.plot(gx, gm, color="#111111", linestyle="-", linewidth=2.4,
                         marker="*", markersize=8.5, zorder=10, label="-e routed")
                ymax_g = max(ymax_g, float(np.max(gm)))
        sub_mswdp = df_new_c[df_new_c["config"] == "mswdp"]
        if not sub_mswdp.empty:
            tx, tm, _, _ = _aggregate_taxa_bins(sub_mswdp, "total_s")
            if tx:
                ax1.plot(tx, tm, color="#e31a1c", linestyle="-", linewidth=2.6,
                         marker="X", markersize=8.0, zorder=11, label="-e mswdp")
                ymax_t = max(ymax_t, float(np.max(tm)))
            gx, gm, _, _ = _aggregate_gt_bins(sub_mswdp, "total_s")
            if gx:
                ax2.plot(gx, gm, color="#e31a1c", linestyle="-", linewidth=2.6,
                         marker="X", markersize=8.0, zorder=11, label="-e mswdp")
                ymax_g = max(ymax_g, float(np.max(gm)))

        _apply_human_log_yaxis(ax1, y_max=ymax_t if ymax_t > 0 else None)
        ax1.set_xlabel("Number of Taxa in Species Tree (binned, ~250 GTs)", fontweight="bold")
        ax1.set_ylabel("Mean Total Time [Log Scale]", fontweight="bold")
        ax1.set_title("New GRANDMA (All 32 optims + routed/mswdp): Taxa Scaling")
        ax1.grid(True, which="both", ls="--", alpha=0.4)

        _apply_human_linear_yaxis(ax2, y_max=ymax_g)
        ax2.set_xlabel("Number of Gene Trees (averaged over Taxa < 20)", fontweight="bold")
        ax2.set_ylabel("Mean Total Time [Linear Scale]", fontweight="bold")
        ax2.set_title("New GRANDMA (All 32 optims + routed/mswdp): Gene-Tree Volume Scaling")
        ax2.grid(True, which="both", ls="--", alpha=0.4)

        # Dual structured legend outside right edge (8 macro colors + routed/mswdp, 4 micro dash styles)
        fam_handles = [
            mlines.Line2D([], [], color=col, linestyle="-", linewidth=2.2, label=lbl)
            for _, (col, lbl) in MACRO_FAMILY_STYLE.items()
        ]
        if not sub_routed.empty:
            fam_handles.append(
                mlines.Line2D([], [], color="#111111", linestyle="-", linewidth=2.4,
                              marker="*", markersize=8, label="-e routed (exact sweep + DP)")
            )
        if not sub_mswdp.empty:
            fam_handles.append(
                mlines.Line2D([], [], color="#e31a1c", linestyle="-", linewidth=2.6,
                              marker="X", markersize=8, label="-e mswdp (default TS-DP)")
            )
        micro_handles = [
            mlines.Line2D([], [], color="#333333", linestyle=ls, linewidth=lw, alpha=alpha,
                          marker="o" if (k == (1, 1)) else None, markersize=4, label=lbl)
            for k, (ls, lw, alpha, lbl) in MICRO_BIT_STYLE.items()
        ]
        leg1 = ax2.legend(handles=fam_handles, title="Color = Bits [DP, Exact, Sweep]",
                          fontsize=8, title_fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        ax2.add_artist(leg1)
        leg2 = ax2.legend(handles=micro_handles, title="Dashing = Bits [Gray, Dedup]",
                          fontsize=8, title_fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 0.42))

        plt.tight_layout()
        plt.savefig(plots_dir / "new_scaling_all_optims.png", dpi=240,
                    bbox_inches="tight", bbox_extra_artists=(leg1, leg2))
        plt.close()

        # ==============================================================================
        # PLOT 1b (NEW ONLY — BITS [Gray, Dedup] = 3 ONLY + AUTO):
        # Exact counterpart of Plot 1 isolating the 8 macro families with Gray+Dedup ON
        # (optim_3, 7, 11, 15, 19, 23, 27, 31) plus `-e auto`.
        # ==============================================================================
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.5, 6.8))
        ymax_t, ymax_g = 0.0, 0.0
        fam_markers = {
            (0, 0, 0): "^", (0, 0, 1): "o", (0, 1, 0): "s", (0, 1, 1): "D",
            (1, 0, 0): "v", (1, 0, 1): "P", (1, 1, 0): "X", (1, 1, 1): "h",
        }
        fam_handles_3 = []
        for (dp_b, ex_b, sw_b), (col, lbl) in MACRO_FAMILY_STYLE.items():
            opt_idx = (dp_b << 4) | (ex_b << 3) | (sw_b << 2) | 3
            cfg = f"optim_{opt_idx}"
            sub = df_new_c[df_new_c["config"] == cfg]
            if sub.empty:
                continue
            mk = fam_markers[(dp_b, ex_b, sw_b)]
            tx, tm, _, _ = _aggregate_taxa_bins(sub, "total_s")
            if tx:
                ax1.plot(tx, tm, color=col, linestyle="-", linewidth=2.1, alpha=0.95,
                         marker=mk, markersize=5.2)
                ymax_t = max(ymax_t, float(np.max(tm)))
            gx, gm, _, _ = _aggregate_gt_bins(sub, "total_s")
            if gx:
                ax2.plot(gx, gm, color=col, linestyle="-", linewidth=2.1, alpha=0.95,
                         marker=mk, markersize=5.2)
                ymax_g = max(ymax_g, float(np.max(gm)))
            short_lbl = f"o{opt_idx:<2d} " + lbl.split(" ", 1)[1].strip()
            fam_handles_3.append(
                mlines.Line2D([], [], color=col, linestyle="-", linewidth=2.2,
                              marker=mk, markersize=5.5, label=short_lbl)
            )

        if not sub_routed.empty:
            tx, tm, _, _ = _aggregate_taxa_bins(sub_routed, "total_s")
            if tx:
                ax1.plot(tx, tm, color="#111111", linestyle="-", linewidth=2.5,
                         marker="*", markersize=9.0, zorder=10, label="-e routed")
                ymax_t = max(ymax_t, float(np.max(tm)))
            gx, gm, _, _ = _aggregate_gt_bins(sub_routed, "total_s")
            if gx:
                ax2.plot(gx, gm, color="#111111", linestyle="-", linewidth=2.5,
                         marker="*", markersize=9.0, zorder=10, label="-e routed")
                ymax_g = max(ymax_g, float(np.max(gm)))
            fam_handles_3.append(
                mlines.Line2D([], [], color="#111111", linestyle="-", linewidth=2.5,
                              marker="*", markersize=8.5, label="-e routed (exact sweep + DP)")
            )
        if not sub_mswdp.empty:
            tx, tm, _, _ = _aggregate_taxa_bins(sub_mswdp, "total_s")
            if tx:
                ax1.plot(tx, tm, color="#e31a1c", linestyle="-", linewidth=2.7,
                         marker="X", markersize=8.5, zorder=11, label="-e mswdp")
                ymax_t = max(ymax_t, float(np.max(tm)))
            gx, gm, _, _ = _aggregate_gt_bins(sub_mswdp, "total_s")
            if gx:
                ax2.plot(gx, gm, color="#e31a1c", linestyle="-", linewidth=2.7,
                         marker="X", markersize=8.5, zorder=11, label="-e mswdp")
                ymax_g = max(ymax_g, float(np.max(gm)))
            fam_handles_3.append(
                mlines.Line2D([], [], color="#e31a1c", linestyle="-", linewidth=2.7,
                              marker="X", markersize=8.5, label="-e mswdp (default TS-DP)")
            )

        _apply_human_log_yaxis(ax1, y_max=ymax_t if ymax_t > 0 else None)
        ax1.set_xlabel("Number of Taxa in Species Tree (binned, ~250 GTs)", fontweight="bold")
        ax1.set_ylabel("Mean Total Time [Log Scale]", fontweight="bold")
        ax1.set_title("New GRANDMA (Bits [Gray, Dedup] = 3 + routed/mswdp): Taxa Scaling")
        ax1.grid(True, which="both", ls="--", alpha=0.4)

        _apply_human_linear_yaxis(ax2, y_max=ymax_g)
        ax2.set_xlabel("Number of Gene Trees (averaged over Taxa < 20)", fontweight="bold")
        ax2.set_ylabel("Mean Total Time [Linear Scale]", fontweight="bold")
        ax2.set_title("New GRANDMA (Bits [Gray, Dedup] = 3 + routed/mswdp): Gene-Tree Volume Scaling")
        ax2.grid(True, which="both", ls="--", alpha=0.4)

        leg3 = ax2.legend(handles=fam_handles_3, title="Macro Family (Gray=1, Dedup=1)",
                          fontsize=8.5, title_fontsize=9.0, loc="upper left", bbox_to_anchor=(1.02, 1.0))

        plt.tight_layout()
        plt.savefig(plots_dir / "new_scaling_gray_dedup_only.png", dpi=240,
                    bbox_inches="tight", bbox_extra_artists=(leg3,))
        plt.close()

    # ==================================================================================
    # PLOT 2 (ENGINES ONLY): Original GRAMPA 1.4 (from --old) + all 5 `-e` engines
    # Mean +/- SD ribbons using graph_scaling_grandma.py exact binning
    # ==================================================================================
    if not df_c.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2))
        ymax_t, ymax_g = 0.0, 0.0
        engine_series = []
        if has_old:
            sub_g = df_c[(df_c["version"] == "grampa") & (df_c["config"] == "grampa")]
            if not sub_g.empty:
                engine_series.append(("GRAMPA 1.4 (original)", "#d62728", "-", "D", 2.3, sub_g))
        for ekey, fb_cfg, lbl, col, ls, mk, lw in ENGINE_SPECS:
            sub = df_new_c[df_new_c["config"] == fb_cfg]
            if not sub.empty:
                engine_series.append((lbl, col, ls, mk, lw, sub))

        taxa_fams_n = len(df_c[(df_c["gts"] >= 200) & (df_c["gts"] <= 300)]["family"].unique())
        gt_fams_n = len(df_c[df_c["taxa"] < GT_SCALING_MAX_TAXA]["family"].unique())

        for lbl, col, ls, mk, lw, sub in engine_series:
            tx, tm, ts, _ = _aggregate_taxa_bins(sub, "total_s")
            if tx:
                law = determine_complexity_class(tx, tm)
                t_lbl = f"{lbl}  [{law.split(' [')[0]}]" if law != "N/A (insufficient data)" else lbl
                ax1.plot(tx, tm, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6, label=t_lbl)
                ax1.fill_between(tx, np.maximum(tm - ts, 1e-2), tm + ts, color=col, alpha=0.14)
                ymax_t = max(ymax_t, float(np.max(tm + ts)))

            gx, gm, gs, _ = _aggregate_gt_bins(sub, "total_s")
            if gx:
                law_g = determine_complexity_class(gx, gm)
                g_lbl = f"{lbl}  [{law_g.split(' [')[0]}]" if law_g != "N/A (insufficient data)" else lbl
                ax2.plot(gx, gm, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6, label=g_lbl)
                ax2.fill_between(gx, np.maximum(gm - gs, 0.0), gm + gs, color=col, alpha=0.14)
                ymax_g = max(ymax_g, float(np.max(gm + gs)))

        _apply_human_log_yaxis(ax1, y_max=ymax_t if ymax_t > 0 else None)
        ax1.set_xlabel("Number of Taxa in Species Tree (binned, ~250 GTs)", fontweight="bold")
        ax1.set_ylabel("Total Elapsed Time [Log Scale, Mean +/- SD]", fontweight="bold")
        ax1.set_title(f"Engines vs. Original GRAMPA: Taxa Scaling ({taxa_fams_n} dataset families)")
        ax1.grid(True, which="both", ls="--", alpha=0.45)
        ax1.legend(fontsize=8, loc="upper left")

        _apply_human_linear_yaxis(ax2, y_max=ymax_g)
        ax2.set_xlabel("Number of Gene Trees (averaged over Taxa < 20)", fontweight="bold")
        ax2.set_ylabel("Total Elapsed Time [Linear Scale, Mean +/- SD]", fontweight="bold")
        ax2.set_title(f"Engines vs. Original GRAMPA: GT Volume Scaling ({gt_fams_n} dataset families)")
        ax2.grid(True, which="both", ls="--", alpha=0.45)
        ax2.legend(fontsize=8, loc="upper left")

        plt.tight_layout()
        plt.savefig(plots_dir / "new_scaling_engines_vs_grampa.png", dpi=240, bbox_inches="tight")
        plt.close()

    # ==================================================================================
    # PLOT 3 (NEW ONLY — EXTRA INFORMATIVE): Engine Phase Breakdown & Peak RSS Memory
    # ==================================================================================
    if not df_new_c.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
        # Left: Mean runtime breakdown across the 5 -e engines over all active datasets
        e_labels, b_build, b_cf, b_rec, b_io = [], [], [], [], []
        for ekey, fb_cfg, lbl, *_ in ENGINE_SPECS:
            sub = df_new_c[df_new_c["config"] == fb_cfg]
            if sub.empty:
                continue
            e_labels.append(f"-e {ekey}\n({fb_cfg})")
            b_build.append(float(sub["build_s"].mean()))
            b_cf.append(float(sub["collapse_filter_s"].mean()))
            b_rec.append(float(sub["recon_sweep_s"].mean()))
            b_io.append(float(sub["io_other_s"].mean()))
        if e_labels:
            xb = np.arange(len(e_labels))
            b_build, b_cf, b_rec, b_io = map(np.array, (b_build, b_cf, b_rec, b_io))
            ax1.bar(xb, b_build, label="Build MTs", color="#8c564b")
            ax1.bar(xb, b_cf, bottom=b_build, label="Collapse/Filter/Route", color="#ff7f0e")
            ax1.bar(xb, b_rec, bottom=b_build + b_cf, label="Reconcile/Sweep", color="#1f77b4")
            ax1.bar(xb, b_io, bottom=b_build + b_cf + b_rec, label="Map/I/O/Plot/Archive", color="#7f7f7f")
            ax1.set_xticks(xb)
            ax1.set_xticklabels(e_labels, fontsize=9)
            ax1.set_ylabel("Mean Step Time Across Datasets (s)", fontweight="bold")
            ax1.set_title("New GRANDMA Engines: Mean Phase Breakdown")
            ax1.grid(axis="y", ls="--", alpha=0.4)
            ax1.legend(fontsize=8)

        # Right: Peak RSS Memory vs. Taxa Bins across the 5 -e engines
        has_mem = False
        for ekey, fb_cfg, lbl, col, ls, mk, lw in ENGINE_SPECS:
            sub = df_new_c[df_new_c["config"] == fb_cfg]
            tx, tm, ts, _ = _aggregate_taxa_bins(sub, "peak_rss_mb")
            if tx:
                has_mem = True
                ax2.plot(tx, tm, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6, label=lbl)
                ax2.fill_between(tx, np.maximum(tm - ts, 0.0), tm + ts, color=col, alpha=0.14)
        ax2.set_xlabel("Number of Taxa in Species Tree (binned, ~250 GTs)", fontweight="bold")
        ax2.set_ylabel("Peak RSS Memory (MB, Mean +/- SD)", fontweight="bold")
        ax2.set_title("New GRANDMA Engines: Peak Memory Scaling vs. Taxa")
        ax2.grid(True, ls="--", alpha=0.4)
        if has_mem:
            ax2.legend(fontsize=8, loc="upper left")

        plt.tight_layout()
        plt.savefig(plots_dir / "new_engines_step_breakdown_and_memory.png", dpi=220, bbox_inches="tight")
        plt.close()

    # ==================================================================================
    # PLOT 4 (NEW ONLY — EXTRA INFORMATIVE): Speedup vs GRAMPA (Binned) & Family Comparison
    # ==================================================================================
    if not df_new_c.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))

        # Left: Binned speedup over legacy GRAMPA vs Taxa (for all 5 -e engines)
        sub_g = df_c[(df_c["version"] == "grampa") & (df_c["config"] == "grampa")] if has_old else pd.DataFrame()
        has_sp = False
        if not sub_g.empty:
            g_map = sub_g.set_index("dataset")["total_s"].to_dict()
            for ekey, fb_cfg, lbl, col, ls, mk, lw in ENGINE_SPECS:
                sub = df_new_c[df_new_c["config"] == fb_cfg].copy()
                if sub.empty:
                    continue
                sub["sp_vs_grampa"] = sub.apply(
                    lambda r: g_map[r["dataset"]] / r["total_s"]
                    if (r["dataset"] in g_map and r["total_s"] > 0) else np.nan, axis=1
                )
                tx, tm, _, _ = _aggregate_taxa_bins(sub, "sp_vs_grampa")
                if tx:
                    has_sp = True
                    ax1.plot(tx, tm, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6, label=lbl)
            ax1.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="Parity (1x)")
            ax1.set_yscale("log")
            ax1.set_xlabel("Number of Taxa in Species Tree (binned, ~250 GTs)", fontweight="bold")
            ax1.set_ylabel("Speedup Over GRAMPA 1.4 (log scale)", fontweight="bold")
            ax1.set_title("Engine Speedup Over Original GRAMPA vs. Taxa")
            ax1.grid(True, which="both", ls="--", alpha=0.4)
            if has_sp:
                ax1.legend(fontsize=8, loc="upper left")
        else:
            # No --old GRAMPA: show speedup of engines over baseline optim_0 instead
            o0_map = df_new_c[df_new_c["config"] == "optim_0"].set_index("dataset")["total_s"].to_dict()
            for ekey, fb_cfg, lbl, col, ls, mk, lw in ENGINE_SPECS:
                sub = df_new_c[df_new_c["config"] == fb_cfg].copy()
                if sub.empty:
                    continue
                sub["sp_vs_o0"] = sub.apply(
                    lambda r: o0_map[r["dataset"]] / r["total_s"]
                    if (r["dataset"] in o0_map and r["total_s"] > 0) else np.nan, axis=1
                )
                tx, tm, _, _ = _aggregate_taxa_bins(sub, "sp_vs_o0")
                if tx:
                    has_sp = True
                    ax1.plot(tx, tm, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6, label=lbl)
            ax1.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
            ax1.set_yscale("log")
            ax1.set_xlabel("Number of Taxa in Species Tree (binned, ~250 GTs)", fontweight="bold")
            ax1.set_ylabel("Speedup Over optim_0 (log scale)", fontweight="bold")
            ax1.set_title("Engine Speedup Over Unoptimized optim_0 vs. Taxa")
            ax1.grid(True, which="both", ls="--", alpha=0.4)
            if has_sp:
                ax1.legend(fontsize=8, loc="upper left")

        # Right: Per-family mean runtime comparison across dataset families
        fams = sorted(df_new_c["family"].unique())
        if fams:
            xf = np.arange(len(fams))
            bar_specs = [(ekey, fb_cfg, col) for ekey, fb_cfg, _, col, *_ in ENGINE_SPECS]
            w = 0.8 / max(1, len(bar_specs))
            for idx_e, (ekey, fb_cfg, col) in enumerate(bar_specs):
                sub = df_new_c[df_new_c["config"] == fb_cfg]
                vals = [float(sub[sub["family"] == f]["total_s"].mean()) if not sub[sub["family"] == f].empty else 0.0
                        for f in fams]
                offset = (idx_e - (len(bar_specs) - 1) / 2.0) * w
                ax2.bar(xf + offset, vals, width=w, label=f"-e {ekey}", color=col)
            ax2.set_yscale("log")
            ax2.set_xticks(xf)
            ax2.set_xticklabels(fams, fontsize=9, fontweight="bold")
            ax2.set_ylabel("Mean Total Time per Family [s, log scale]", fontweight="bold")
            ax2.set_title("Per-Dataset-Family Mean Runtime Across Engines")
            ax2.grid(axis="y", which="both", ls="--", alpha=0.4)
            ax2.legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(plots_dir / "new_family_comparison_and_speedup_vs_grampa.png", dpi=220, bbox_inches="tight")
        plt.close()

    # ==================================================================================
    # PLOT 5: 33-Config Runtime Heatmap + 5-Bit Optimization Ablation (scales to 50 datasets)
    # ==================================================================================
    if not piv_total.empty:
        fig_h = max(6.8, min(18.0, 0.28 * len(plot_ds) + 3.0))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.5, fig_h), gridspec_kw={"width_ratios": [2.2, 1.0]})
        mat = piv_total.reindex(index=plot_ds, columns=ALL_OPTIM_CONFIGS).values
        log_mat = np.log10(np.maximum(mat, 0.1))
        cmap_hm = plt.cm.viridis_r.copy()
        cmap_hm.set_bad(color="#dddddd")
        im = ax1.imshow(np.ma.masked_invalid(log_mat), aspect="auto", cmap=cmap_hm)
        ax1.set_xticks(np.arange(len(ALL_OPTIM_CONFIGS)))
        ax1.set_xticklabels([c.replace("optim_", "") for c in ALL_OPTIM_CONFIGS], rotation=60, ha="right", fontsize=8)
        ax1.set_yticks(np.arange(len(plot_ds)))
        ax1.set_yticklabels(ds_short, fontsize=7.5 if len(plot_ds) > 25 else 8.5)
        ax1.set_xlabel("Configuration (`optim` bitmask 0..31 [16..31 = DP] & `auto`)", fontweight="bold")
        ax1.set_title(f"New GRANDMA Runtime Heatmap (log10 s): {len(plot_ds)} Datasets x 33 Configs")
        fig.colorbar(im, ax=ax1, shrink=0.85, label="log10(Total Time [s])")

        y_pos = np.arange(len(df_ablation))
        ax2.barh(y_pos - 0.18, df_ablation["median_total_speedup_all"].fillna(0), height=0.35,
                 label="Median Total Speedup (all pairs)", color="#1f77b4")
        ax2.barh(y_pos + 0.18, df_ablation["median_recon_speedup_nonsweep"].fillna(0), height=0.35,
                 label="Median Recon Speedup (non-sweep)", color="#2ca02c")
        ax2.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(df_ablation["bit"], fontsize=8.5)
        ax2.set_xlabel("Speedup Factor (>1 = faster when bit ON)", fontweight="bold")
        ax2.set_title("5-Bit Optimization Ablation (New Runs)")
        ax2.grid(axis="x", ls="--", alpha=0.4)
        ax2.legend(fontsize=8, loc="lower right")
        plt.tight_layout()
        plt.savefig(plots_dir / "optim_32_heatmap_and_ablation.png", dpi=220, bbox_inches="tight")
        plt.close()

    # ==================================================================================
    # PLOT 6: Exact vs Constant Score Differences (Prop. 2.1(b))
    # ==================================================================================
    if not df_diff.empty:
        fig_w = max(15.0, min(28.0, 0.42 * len(df_diff) + 5.0))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, 5.4))
        xd = np.arange(len(df_diff))
        dlabels = [short_label(d) for d in df_diff["dataset"]]
        colors_bar = ["#2ca02c" if s else "#d62728" for s in df_diff["same_best_mt"]]
        ax1.bar(xd, df_diff["best_score_gap"], color=colors_bar)
        ax1.set_xticks(xd)
        ax1.set_xticklabels(dlabels, rotation=55, ha="right", fontsize=7.5 if len(df_diff) > 25 else 8.5)
        ax1.set_ylabel("Best Score Reduction (Const - Exact)", fontweight="bold")
        ax1.set_title("Best-MT Score Over-Estimation by Constant States (Red = Best MT Changed)")
        ax1.grid(axis="y", ls="--", alpha=0.4)

        pct_lower = 100.0 * df_diff["mts_exact_lt_const"] / df_diff["n_mts"].replace(0, np.nan)
        ax2.bar(xd, pct_lower, color="#1f77b4")
        ax2.set_xticks(xd)
        ax2.set_xticklabels(dlabels, rotation=55, ha="right", fontsize=7.5 if len(df_diff) > 25 else 8.5)
        ax2.set_ylabel("% of Candidate MTs with Exact < Constant", fontweight="bold")
        ax2.set_title("Fraction of Candidate MUL-Trees Where GRAMPA Over-Counts (Prop. 2.1)")
        ax2.grid(axis="y", ls="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(plots_dir / "exact_vs_const_score_diff.png", dpi=220, bbox_inches="tight")
        plt.close()

    # ==================================================================================
    # OLD vs NEW COMPARISON PLOTS (strictly old optim_0..15 + legacy GRAMPA, same binning!)
    # ==================================================================================
    if has_old and not df_c.empty:
        # Plot 7: Old vs New Binned Scaling (graph_scaling_grandma.py aggregation!)
        old_vs_new_series = [
            ("grampa", "grampa",   "GRAMPA 1.4 (legacy)",           "#d62728", "-",  "s", 2.2),
            ("old",    "optim_0",  "Old GRANDMA o0",                "#ff7f0e", "--", "^", 1.7),
            ("old",    "optim_7",  "Old GRANDMA o7 (const sweep)",  "#9467bd", "--", "v", 1.9),
            ("old",    "optim_15", "Old GRANDMA o15 (exact sweep)", "#e377c2", "--", "d", 1.9),
            ("new",    "optim_0",  "New GRANDMA o0",                "#8c564b", ":",  "o", 1.6),
            ("new",    "optim_7",  "New GRANDMA o7 (const sweep)",  "#1f77b4", "-",  "o", 2.0),
            ("new",    "optim_15", "New GRANDMA o15 (exact sweep)", "#17becf", "-.", "D", 1.9),
            ("new",    "optim_27", "New GRANDMA o27 (exact DP)",    "#bcbd22", ":",  "P", 1.9),
            ("new",    "routed",   "New GRANDMA -e routed (exact)", "#2ca02c", "-",  "*", 2.4),
            ("new",    "mswdp",    "New GRANDMA -e mswdp (default)", "#e31a1c", "-", "X", 2.6),
        ]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2))
        ymax_t, ymax_g = 0.0, 0.0
        for ver, cfg, lbl, col, ls, mk, lw in old_vs_new_series:
            sub = df_c[(df_c["version"] == ver) & (df_c["config"] == cfg)]
            if sub.empty:
                continue
            tx, tm, _, _ = _aggregate_taxa_bins(sub, "total_s")
            if tx:
                ax1.plot(tx, tm, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
                ymax_t = max(ymax_t, float(np.max(tm)))
            gx, gm, _, _ = _aggregate_gt_bins(sub, "total_s")
            if gx:
                ax2.plot(gx, gm, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
                ymax_g = max(ymax_g, float(np.max(gm)))

        _apply_human_log_yaxis(ax1, y_max=ymax_t if ymax_t > 0 else None)
        ax1.set_xlabel("Number of Taxa in Species Tree (binned, ~250 GTs)", fontweight="bold")
        ax1.set_ylabel("Mean Total Time [Log Scale]", fontweight="bold")
        ax1.set_title("Old (o0..15) vs. New GRANDMA & GRAMPA: Taxa Scaling")
        ax1.grid(True, which="both", ls="--", alpha=0.4)
        ax1.legend(fontsize=8, loc="upper left")

        _apply_human_linear_yaxis(ax2, y_max=ymax_g)
        ax2.set_xlabel("Number of Gene Trees (averaged over Taxa < 20)", fontweight="bold")
        ax2.set_ylabel("Mean Total Time [Linear Scale]", fontweight="bold")
        ax2.set_title("Old (o0..15) vs. New GRANDMA & GRAMPA: GT Volume Scaling")
        ax2.grid(True, which="both", ls="--", alpha=0.4)
        ax2.legend(fontsize=8, loc="upper left")
        plt.tight_layout()
        plt.savefig(plots_dir / "scaling_old_vs_new_binned.png", dpi=220, bbox_inches="tight")
        plt.close()

        # Plot 8: Speedup vs Old (strictly optim_0..15) & GRAMPA
        if old_optims and not df_speed.empty:
            df_sp = df_speed[df_speed["dataset"].isin(plot_ds)].reset_index(drop=True)
            fig_w = max(16.0, min(28.0, 0.45 * len(plot_ds) + 6.0))
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, 6.0))
            x = np.arange(len(plot_ds))
            # Pick up to 6 key comparable old optims if there are many (so bars stay readable)
            key_old = [c for c in ("optim_0", "optim_1", "optim_3", "optim_7", "optim_11", "optim_15") if c in old_optims]
            bar_optims = key_old if len(old_optims) > 6 and key_old else old_optims[:6]
            palette = ["#8c564b", "#ff7f0e", "#9467bd", "#17becf", "#1f77b4", "#2ca02c"]
            width = 0.8 / max(1, len(bar_optims))
            for idx_c, cfg in enumerate(bar_optims):
                vals = df_sp[f"speedup_{cfg}"].values
                offset = (idx_c - (len(bar_optims) - 1) / 2.0) * width
                ax1.bar(x + offset, np.nan_to_num(vals, nan=0.0), width=width, label=cfg,
                        color=palette[idx_c % len(palette)])
            ax1.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="Parity (1.0x)")
            ax1.set_xticks(x)
            ax1.set_xticklabels(ds_short, rotation=55, ha="right", fontsize=7.5 if len(plot_ds) > 25 else 8.5)
            ax1.set_ylabel("Speedup Ratio (Old Time / New Time)", fontweight="bold")
            ax1.set_title("New vs. Old GRANDMA (optim_0..15) Total-Time Speedup (>1 = New Faster)")
            ax1.grid(axis="y", ls="--", alpha=0.4)
            ax1.legend(fontsize=8)

            for cfg, col, mk in [("optim_0", "#8c564b", "o"), ("optim_3", "#ff7f0e", "s"),
                                 ("optim_7", "#1f77b4", "^"), ("optim_15", "#17becf", "D")]:
                if f"old_{cfg}_recon_s" in df_sp.columns:
                    ratio = df_sp[f"old_{cfg}_recon_s"] / df_sp[f"new_{cfg}_recon_s"].replace(0, np.nan)
                    if ratio.notna().any():
                        ax2.plot(x, ratio, marker=mk, color=col, label=f"Old/New {cfg} (Recon/Sweep only)", linewidth=1.8)
            if "speedup_grampa_vs_routed" in df_sp.columns and df_sp["speedup_grampa_vs_routed"].notna().any():
                ax2.plot(x, df_sp["speedup_grampa_vs_routed"], marker="*", color="#2ca02c",
                         linewidth=2.2, markersize=8, label="GRAMPA / New -e routed (Total)")
            if "speedup_grampa_vs_mswdp" in df_sp.columns and df_sp["speedup_grampa_vs_mswdp"].notna().any():
                ax2.plot(x, df_sp["speedup_grampa_vs_mswdp"], marker="X", color="#e31a1c",
                         linewidth=2.3, markersize=8, label="GRAMPA / New -e mswdp (Total)")
            ax2.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
            ax2.set_yscale("log")
            ax2.set_xticks(x)
            ax2.set_xticklabels(ds_short, rotation=55, ha="right", fontsize=7.5 if len(plot_ds) > 25 else 8.5)
            ax2.set_ylabel("Speedup Ratio (log scale)", fontweight="bold")
            ax2.set_title("Core Reconciliation Speedup (optim_0..15) & GRAMPA vs. New Routed/MSWDP")
            ax2.grid(True, which="both", ls="--", alpha=0.4)
            ax2.legend(fontsize=8, loc="upper left")
            plt.tight_layout()
            plt.savefig(plots_dir / "speedup_new_vs_old_and_grampa.png", dpi=220, bbox_inches="tight")
            plt.close()

        # Plot 9: Phase-level breakdown on up to 6 representative datasets
        rep_pool = completed_ds if completed_ds else plot_ds
        if rep_pool:
            if len(rep_pool) <= 6:
                rep_ds = rep_pool
            else:
                idxs = np.linspace(0, len(rep_pool) - 1, 6, dtype=int)
                rep_ds = [rep_pool[i] for i in idxs]
            fig, axes = plt.subplots(1, len(rep_ds), figsize=(3.5 * len(rep_ds), 5.0), sharey=False)
            if len(rep_ds) == 1:
                axes = [axes]
            cfgs_bar = [
                ("old", "optim_0",  "Old o0"),  ("new", "optim_0",  "New o0"),
                ("old", "optim_7",  "Old o7"),  ("new", "optim_7",  "New o7"),
                ("old", "optim_15", "Old o15"), ("new", "optim_15", "New o15"),
                ("new", "optim_27", "New o27"), ("new", "routed",   "New routed"),
                ("new", "mswdp",    "New mswdp"),
            ]
            for ax, ds in zip(axes, rep_ds):
                labels_b, b_build, b_cf, b_rec, b_io = [], [], [], [], []
                for ver, cfg, lbl in cfgs_bar:
                    src = old_data.get((ds, cfg)) if ver == "old" else new_data.get((ds, cfg))
                    if not src or not src["complete"]:
                        continue
                    bk = step_buckets(src["steps"])
                    labels_b.append(lbl)
                    b_build.append(bk["build_s"])
                    b_cf.append(bk["collapse_filter_s"])
                    b_rec.append(bk["recon_sweep_s"])
                    b_io.append(bk["io_other_s"])
                if not labels_b:
                    continue
                xb = np.arange(len(labels_b))
                b_build, b_cf, b_rec, b_io = map(np.array, (b_build, b_cf, b_rec, b_io))
                ax.bar(xb, b_build, label="Build MTs", color="#8c564b")
                ax.bar(xb, b_cf, bottom=b_build, label="Collapse/Filter/Route", color="#ff7f0e")
                ax.bar(xb, b_rec, bottom=b_build + b_cf, label="Reconcile/Sweep", color="#1f77b4")
                ax.bar(xb, b_io, bottom=b_build + b_cf + b_rec, label="Map/I/O/Archive", color="#7f7f7f")
                ax.set_xticks(xb)
                ax.set_xticklabels(labels_b, rotation=45, ha="right", fontsize=8)
                ax.set_title(short_label(ds), fontsize=9.5)
                ax.set_ylabel("Seconds")
                ax.grid(axis="y", ls="--", alpha=0.4)
            axes[0].legend(fontsize=7, loc="upper right")
            fig.suptitle("Phase-Level Runtime Breakdown: Old (o0..15) vs. New GRANDMA", fontweight="bold")
            plt.tight_layout()
            plt.savefig(plots_dir / "step_breakdown_old_vs_new.png", dpi=220, bbox_inches="tight")
            plt.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify, compare, and plot GRANDMA scaling benchmarks.")
    parser.add_argument("--new", required=True, type=Path, help="Directory with new GRANDMA runs (<dataset>/<config>/)")
    parser.add_argument("--old", default=None, type=Path, help="Optional directory with old GRANDMA (optim_0..15) / GRAMPA runs")
    parser.add_argument("--toml", default=None, type=Path, help="Optional runner TOML specifying the expected dataset list")
    parser.add_argument("--out", default=Path("benchmark_report_out"), type=Path, help="Output directory for CSVs, report, and plots")
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset names to include")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any parity or Prop. 2.1(b) mismatch occurs")
    args = parser.parse_args(argv)

    counts = generate_report(args.new, args.out, old_root=args.old, datasets=args.datasets, toml_path=args.toml)
    print(f"\nReport complete -> {args.out}")
    if args.strict and any(counts.values()):
        print(f"STRICT CHECK FAILED: {counts}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
