#!/usr/bin/env python3
"""
GRANDMA Regime-by-Regime Engine Benchmark Verification & Reporting Script
=========================================================================

Parses `-m single` experiment runs from `scripts/examples/regime_engine_benchmark.toml`
across all 7 `-e` engines (`grampa`, `pw`, `sw-pw`, `dp`, `sw-dp`, `routed`, `mswdp`)
and the 6 operational regimes (`1`, `2`, `3`, `4`, `5a`, `5b`), verifies exact-engine score
parity, confirms default `-e mswdp` (and legacy 2-step `-e routed`) performance across
every regime, and generates diagnostic tables and plots.
(Legacy `<dataset>/auto/` folders from older runs are automatically read as `routed`.)

Outputs (in `--out`):
  - `regime_verification.md`: Per-regime winner summary, primary-engine & routing
    diagnostics, exact-engine parity verification, and per-dataset breakdown.
  - `regime_summary.csv`: Full per-(regime, dataset, engine) runtimes, phase buckets,
    kept/filtered GTs, routing split, scores, and peak RSS.
  - `regime_winners.csv`: Per-regime and per-dataset engine rankings & primary-engine ratios.
  - `plots/regime_runtime_comparison.png`: 2x3 faceted bar+dot chart comparing wall
    time across all engines for Regimes 1, 2, 3, 4, 5a, and 5b.
  - `plots/regime_ratio_and_rank_heatmap.png`: Left: `Engine / mswdp` runtime ratio
    across regimes (>1 = primary engine faster); Right: Regime x Engine rank & relative-time heatmap.
  - `plots/regime_phase_breakdown.png`: 2x3 faceted stacked phase breakdown for exact
    engines (`pw`, `sw-pw`, `dp`, `sw-dp`, `routed`, `mswdp`).

Usage:
  python scripts/regime_engine_benchmark.py \
      --runs runs/regime_engine_benchmark \
      --toml scripts/examples/regime_engine_benchmark.toml \
      --out regime_engine_report --strict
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
    # (config_name, short_label, display_label, color)
    ("grampa", "grampa", "-e grampa (const pw)",      "#8c564b"),
    ("pw",     "pw",     "-e pw (exact pw)",          "#ff7f0e"),
    ("sw-pw",  "sw-pw",  "-e sw-pw (sweep+pw)",       "#1f77b4"),
    ("dp",     "dp",     "-e dp (exact DP)",          "#9467bd"),
    ("sw-dp",  "sw-dp",  "-e sw-dp (sweep+DP)",       "#17becf"),
    ("routed", "routed", "-e routed (2-step)",        "#2ca02c"),
    ("mswdp",  "mswdp",  "-e mswdp (default TS-DP)",  "#e31a1c"),
]
ENGINE_ORDER = [e[0] for e in ENGINE_SPECS]
EXACT_ENGINES = ("pw", "sw-pw", "dp", "sw-dp", "routed", "mswdp")
ENGINE_DIR_ALIASES = {"routed": ("routed", "auto")}

def primary_engine(df: pd.DataFrame) -> str:
    present = set(df[df["status"] == "ok"]["engine"]) if not df.empty else set()
    if "mswdp" in present:
        return "mswdp"
    if "routed" in present:
        return "routed"
    for e in reversed(EXACT_ENGINES):
        if e in present:
            return e
    return "mswdp"

REGIME_META = [
    # (key, short_title, full_title, expected_auto_behavior)
    ("r1",  "1. Easy Small",          "Regime 1: Easy / Small (default cap)",
     "Pure sweep (0 heavy GTs); matches sw-pw/sw-dp"),
    ("r2",  "2. Large GT + Tail",     "Regime 2: Large GT Vol + Natural Heavy Tail (default cap)",
     "Uncapped: sweeps light GTs, routes heavy tail to DP"),
    ("r3",  "3. Large Taxa / MTs",    "Regime 3: Large Species Tree / Huge MT Space (40-60t)",
     "Pure sweep O(N) vs O(N^2) pairwise; minimal routing cost"),
    ("r4",  "4. Heavy Paralogy",      "Regime 4: Heavy Paralogy Raised Cap (-c 18)",
     "Hybrid sweep+DP: avoids 2^18 sweep blowup & pure-DP tax"),
    ("r5a", "5a. Moderate Maps",      "Regime 5a: Moderate High Map Demand (-n 100)",
     "Stays on sweep + maps top-100 (below 0.7 threshold)"),
    ("r5b", "5b. Map All MTs",        "Regime 5b: Map ALL MTs (-n -4, 100% map demand)",
     "Triggers 1-pass pairwise shortcut (avoids 2-pass sweep+map)"),
]
REGIME_ORDER = [r[0] for r in REGIME_META]
REGIME_BY_KEY = {r[0]: r for r in REGIME_META}


def parse_regime_and_base(ds_name: str) -> Tuple[str, str]:
    m = re.match(r"^(r[0-9]+[a-z]?)__(.+)$", ds_name)
    if m:
        return m.group(1), m.group(2)
    return "other", ds_name


def load_toml_order(toml_path: Optional[Path]) -> Tuple[List[str], List[str]]:
    if not toml_path or not toml_path.is_file() or tomllib is None:
        return [], []
    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    ds_list: List[str] = []
    for entry in data.get("datasets", []):
        prefix = str(entry.get("prefix") or "")
        for p in entry.get("paths", []):
            base = Path(p.replace("\\", "/")).name
            full = f"{prefix}{base}"
            if full and full not in ds_list:
                ds_list.append(full)
    cfgs = ["routed" if c == "auto" else c for c in data.get("configs", {}).keys()]
    return ds_list, cfgs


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
        + steps.get("Reading species tree", 0.0)
        + steps.get("Reading gene trees", 0.0)
    )
    return {
        "t_build": build,
        "t_coll_filt_route": coll_filt_route,
        "t_sweep": sweep,
        "t_recon": recon,
        "t_maps_io": maps_io,
    }


def parse_scores_txt(path: Path) -> Dict[int, float]:
    scores: Dict[int, float] = {}
    if not path.is_file():
        return scores
    for line in path.read_text(errors="replace").splitlines():
        if not line or line.startswith("#") or line.startswith("mul.tree"):
            continue
        parts = line.split("\t")
        if len(parts) >= 4:
            try:
                mt_idx = int(parts[0].replace("MT-", "").strip())
                sc = float(parts[3].strip())
                scores[mt_idx] = sc
            except ValueError:
                pass
    return scores


def parse_log(path: Path) -> Dict[str, object]:
    info: Dict[str, object] = {
        "total_s_log": np.nan,
        "n_gts_kept": np.nan,
        "n_gts_filtered": 0,
        "auto_sweep_gts": np.nan,
        "auto_dp_gts": np.nan,
        "auto_1pass_pw": False,
        "pw_high_demand": False,
        "max_lg_comb_err": False,
        "fatal_msg": "",
    }
    if not path.is_file():
        return info
    txt = path.read_text(errors="replace")
    m = re.search(r"Total execution time:\s*([0-9.]+)\s*seconds", txt)
    if m:
        info["total_s_log"] = float(m.group(1))
    m = re.search(r"Success:\s*(\d+)\s+gene trees written", txt)
    if m:
        info["n_gts_kept"] = int(m.group(1))
    m = re.search(r"Success:\s*(\d+)\s+gts over cap", txt)
    if m:
        info["n_gts_filtered"] = int(m.group(1))
    m = re.search(r"Success:\s*(\d+)\s+by sweep,\s*(\d+)\s+by DP", txt)
    if m:
        info["auto_sweep_gts"] = int(m.group(1))
        info["auto_dp_gts"] = int(m.group(2))
    if ("scored and mapped in one pairwise pass" in txt
            or "scoring and mapping single-target MTs in one pairwise pass" in txt):
        info["auto_1pass_pw"] = True
    if "High map demand detected" in txt:
        info["pw_high_demand"] = True
    if "MAX_LG_COMB" in txt:
        info["max_lg_comb_err"] = True
    for line in txt.splitlines():
        if "[ERROR]" in line or "RuntimeError" in line or "ValueError" in line:
            info["fatal_msg"] = line.strip()[:160]
    return info


def find_output_dir(run_dir: Path) -> Path:
    sub = run_dir / "output"
    return sub if sub.is_dir() else run_dir


def classify_engine_mode(row: pd.Series) -> str:
    eng = row["engine"]
    if eng not in ("routed", "mswdp"):
        return ""
    if row["status"] != "ok":
        return str(row["status"])
    if bool(row["auto_1pass_pw"]) or bool(row["pw_high_demand"]):
        return "1-pass pairwise (high map demand)"
    if eng == "mswdp":
        return "unified TS-DP (delayed MT)"
    sw = row["auto_sweep_gts"]
    dp = row["auto_dp_gts"]
    if pd.notna(sw) and pd.notna(dp):
        sw_i, dp_i = int(sw), int(dp)
        if dp_i > 0:
            return f"hybrid ({sw_i} sweep + {dp_i} DP)"
        return f"pure sweep ({sw_i} GTs)"
    return "sweep"


def collect_runs(runs_dir: Path, toml_path: Optional[Path]) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], Dict[int, float]]]:
    toml_ds, toml_cfgs = load_toml_order(toml_path)
    if not toml_ds:
        man_path = runs_dir / "manifest.json"
        if man_path.is_file():
            try:
                man = json.loads(man_path.read_text(encoding="utf-8"))
                seen: List[str] = []
                for j in man.get("jobs", []):
                    if j["dataset"] not in seen:
                        seen.append(j["dataset"])
                toml_ds = seen
            except Exception:
                pass
    disc_ds = sorted(d.name for d in runs_dir.iterdir()
                     if d.is_dir() and d.name not in ("slurm", "plots")) if runs_dir.is_dir() else []
    datasets = toml_ds + [d for d in disc_ds if d not in toml_ds]
    engines = [c for c in ENGINE_ORDER if (not toml_cfgs or c in toml_cfgs)]

    rows: List[dict] = []
    score_tables: Dict[Tuple[str, str], Dict[int, float]] = {}

    for ds in datasets:
        ds_dir = runs_dir / ds
        if not ds_dir.is_dir():
            continue
        regime, base_ds = parse_regime_and_base(ds)
        for eng in engines:
            run_dir = None
            for cand_name in ENGINE_DIR_ALIASES.get(eng, (eng,)):
                p = ds_dir / cand_name
                if p.is_dir():
                    run_dir = p
                    break
            if run_dir is None:
                continue
            rjson_path = run_dir / "runner.json"
            rjson = {}
            if rjson_path.is_file():
                try:
                    rjson = json.loads(rjson_path.read_text(encoding="utf-8"))
                except Exception:
                    rjson = {}
            out_dir = find_output_dir(run_dir)
            log_info = parse_log(out_dir / "grandma.log")
            bench_path = out_dir / "grandma-benchmarks.txt"
            if not bench_path.is_file():
                bench_path = out_dir / "grandma-benchmarks.tsv"
            steps = parse_benchmarks_tsv(bench_path)
            buckets = bucket_steps(steps)
            scores = parse_scores_txt(out_dir / "grandma-scores.txt")

            rc = rjson.get("returncode")
            status = rjson.get("status")
            if not status:
                if rc == 0 or (scores and pd.notna(log_info["total_s_log"])):
                    status = "ok"
                elif log_info["max_lg_comb_err"]:
                    status = "cap_err"
                else:
                    status = "crash"
            if status != "ok" and log_info["max_lg_comb_err"]:
                status = "cap_err"

            wall_s = float(rjson["wall_s"]) if rjson.get("wall_s") is not None else float(log_info["total_s_log"])
            log_s = float(log_info["total_s_log"]) if pd.notna(log_info["total_s_log"]) else wall_s
            rss_mb = float(rjson["max_rss_kb"]) / 1024.0 if rjson.get("max_rss_kb") else np.nan

            best_mt, best_sc = (None, np.nan)
            if scores:
                best_mt, best_sc = min(scores.items(), key=lambda kv: (kv[1], kv[0]))
                score_tables[(ds, eng)] = scores

            rows.append({
                "regime": regime,
                "dataset": ds,
                "base_dataset": base_ds,
                "engine": eng,
                "status": status,
                "wall_s": wall_s,
                "log_s": log_s,
                "peak_rss_mb": rss_mb,
                "n_mts": len(scores),
                "n_gts_kept": log_info["n_gts_kept"],
                "n_gts_filtered": log_info["n_gts_filtered"],
                "auto_sweep_gts": log_info["auto_sweep_gts"],
                "auto_dp_gts": log_info["auto_dp_gts"],
                "auto_1pass_pw": bool(log_info["auto_1pass_pw"]),
                "pw_high_demand": bool(log_info["pw_high_demand"]),
                "best_mt_idx": best_mt,
                "best_score": best_sc,
                "fatal_msg": log_info["fatal_msg"],
                **buckets,
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["auto_mode"] = df.apply(classify_engine_mode, axis=1)
    return df, score_tables


def check_parity(df: pd.DataFrame, score_tables: Dict[Tuple[str, str], Dict[int, float]]) -> Tuple[pd.DataFrame, int]:
    """Verify exact-engine score parity within every (dataset, n_gts_kept) equivalence group
    and explicitly verify `dp == auto` on every dataset."""
    records: List[dict] = []
    n_mismatches = 0

    for ds, sub in df.groupby("dataset", sort=False):
        regime = sub["regime"].iloc[0]
        ok_exact = sub[(sub["engine"].isin(EXACT_ENGINES)) & (sub["status"] == "ok")]
        # Group exact engines by n_gts_kept so natural-cap differences (e.g. Regime 2 cap=15 vs uncapped)
        # are verified separately and honestly.
        groups: Dict[int, List[str]] = {}
        for _, r in ok_exact.iterrows():
            k = int(r["n_gts_kept"]) if pd.notna(r["n_gts_kept"]) else -1
            groups.setdefault(k, []).append(r["engine"])

        for k_gts, engs in sorted(groups.items(), reverse=True):
            if len(engs) < 2:
                records.append({
                    "regime": regime, "dataset": ds, "n_gts_kept": k_gts,
                    "engines": ", ".join(engs), "n_mts_checked": len(score_tables.get((ds, engs[0]), {})),
                    "max_abs_diff": 0.0, "status": "SINGLE",
                })
                continue
            ref_eng = "mswdp" if "mswdp" in engs else ("routed" if "routed" in engs else engs[0])
            ref = score_tables.get((ds, ref_eng), {})
            max_diff = 0.0
            key_mismatch = (len(ref) == 0)
            for eng in engs:
                if eng == ref_eng:
                    continue
                cur = score_tables.get((ds, eng), {})
                if set(cur.keys()) != set(ref.keys()):
                    key_mismatch = True
                for mt_idx in set(ref.keys()) & set(cur.keys()):
                    d = abs(ref[mt_idx] - cur[mt_idx])
                    if d > max_diff:
                        max_diff = d
            ok = (not key_mismatch) and (max_diff <= 1e-6)
            if not ok:
                n_mismatches += 1
            records.append({
                "regime": regime, "dataset": ds, "n_gts_kept": k_gts,
                "engines": ", ".join(engs), "n_mts_checked": len(ref),
                "max_abs_diff": max_diff, "status": "PASS" if ok else "FAIL",
            })

    return pd.DataFrame(records), n_mismatches


def compute_winners(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-dataset and per-regime engine rankings and primary-engine ratios."""
    prim = primary_engine(df)
    ds_rows: List[dict] = []
    for (regime, ds), sub in df.groupby(["regime", "dataset"], sort=False):
        ok_exact = sub[(sub["engine"].isin(EXACT_ENGINES)) & (sub["status"] == "ok")].sort_values("wall_s")
        if ok_exact.empty:
            continue
        best_eng = ok_exact.iloc[0]["engine"]
        best_s = float(ok_exact.iloc[0]["wall_s"])
        prim_sub = ok_exact[ok_exact["engine"] == prim]
        prim_s = float(prim_sub.iloc[0]["wall_s"]) if not prim_sub.empty else np.nan
        prim_rank = int(list(ok_exact["engine"]).index(prim) + 1) if not prim_sub.empty else None
        other_exact = ok_exact[ok_exact["engine"] != prim]
        best_other_eng = other_exact.iloc[0]["engine"] if not other_exact.empty else ""
        best_other_s = float(other_exact.iloc[0]["wall_s"]) if not other_exact.empty else np.nan
        prim_vs_best_other = (prim_s / best_other_s) if (pd.notna(prim_s) and pd.notna(best_other_s) and best_other_s > 0) else np.nan
        prim_mode = prim_sub.iloc[0]["auto_mode"] if not prim_sub.empty else "N/A"
        ds_rows.append({
            "regime": regime, "dataset": ds, "primary_engine": prim,
            "best_exact_engine": best_eng, "best_exact_s": best_s,
            "primary_s": prim_s, "primary_rank": prim_rank,
            "best_other_exact_engine": best_other_eng, "best_other_exact_s": best_other_s,
            "primary_over_best_other": prim_vs_best_other, "primary_mode": prim_mode,
        })
    ds_win = pd.DataFrame(ds_rows)

    reg_rows: List[dict] = []
    for reg in REGIME_ORDER:
        sub = df[(df["regime"] == reg) & (df["status"] == "ok")]
        if sub.empty:
            continue
        means = sub.groupby("engine")["wall_s"].mean().to_dict()
        exact_means = {e: means[e] for e in EXACT_ENGINES if e in means}
        if not exact_means:
            continue
        ranked = sorted(exact_means.items(), key=lambda kv: kv[1])
        best_eng, best_s = ranked[0]
        prim_s = exact_means.get(prim, np.nan)
        prim_rank = [e for e, _ in ranked].index(prim) + 1 if prim in exact_means else None
        other = [(e, t) for e, t in ranked if e != prim]
        best_other_eng, best_other_s = other[0] if other else ("", np.nan)
        ratio = prim_s / best_other_s if (pd.notna(prim_s) and pd.notna(best_other_s) and best_other_s > 0) else np.nan
        prim_modes = sorted(set(sub[sub["engine"] == prim]["auto_mode"].dropna().tolist()))
        routed_modes = sorted(set(sub[sub["engine"] == "routed"]["auto_mode"].dropna().tolist()))
        reg_rows.append({
            "regime": reg,
            "title": REGIME_BY_KEY[reg][1],
            "n_datasets": int(sub["dataset"].nunique()),
            "primary_engine": prim,
            "best_exact_engine": best_eng,
            "best_exact_mean_s": best_s,
            "primary_mean_s": prim_s,
            "primary_rank": prim_rank,
            "best_other_exact_engine": best_other_eng,
            "best_other_exact_mean_s": best_other_s,
            "primary_over_best_other": ratio,
            "primary_modes": "; ".join(prim_modes),
            "routed_modes": "; ".join(routed_modes),
            "verdict": "PASS (#1 / tied)" if (pd.notna(ratio) and ratio <= 1.08) else "CHECK",
        })
    reg_win = pd.DataFrame(reg_rows)
    return ds_win, reg_win


def plot_runtime_comparison(df: pd.DataFrame, out_path: Path) -> None:
    regimes = [r for r in REGIME_ORDER if r in set(df["regime"])]
    if not regimes:
        return
    ncols = 3
    nrows = int(np.ceil(len(regimes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 4.7 * nrows), squeeze=False)
    fig.suptitle("GRANDMA Engine Runtime Across All 6 Operational Regimes (1 to 5b)",
                 fontsize=14, fontweight="bold", y=0.985)

    color_map = {e[0]: e[3] for e in ENGINE_SPECS}
    x = np.arange(len(ENGINE_ORDER))

    for idx, reg in enumerate(regimes):
        ax = axes[idx // ncols][idx % ncols]
        sub = df[df["regime"] == reg]
        title = REGIME_BY_KEY.get(reg, (reg, reg, reg, ""))[1]
        n_ds = sub["dataset"].nunique()

        means = []
        statuses = []
        for eng in ENGINE_ORDER:
            esub = sub[sub["engine"] == eng]
            ok_sub = esub[esub["status"] == "ok"]
            if not ok_sub.empty:
                means.append(float(ok_sub["wall_s"].mean()))
                statuses.append("ok")
            elif not esub.empty:
                means.append(0.0)
                statuses.append(str(esub.iloc[0]["status"]).upper())
            else:
                means.append(0.0)
                statuses.append("N/A")

        prim = primary_engine(df)
        bars = ax.bar(x, means, color=[color_map[e] for e in ENGINE_ORDER],
                      edgecolor=["#111111" if e in ("routed", "mswdp") else "#444444" for e in ENGINE_ORDER],
                      linewidth=[2.0 if e == prim else (1.4 if e in ("routed", "mswdp") else 0.8) for e in ENGINE_ORDER],
                      alpha=0.88, width=0.66, zorder=3)

        # Overlay individual dataset points if multiple datasets exist in this regime
        if n_ds > 1:
            rng = np.random.default_rng(42)
            for i, eng in enumerate(ENGINE_ORDER):
                ok_vals = sub[(sub["engine"] == eng) & (sub["status"] == "ok")]["wall_s"].values
                if len(ok_vals) > 0:
                    jitter = rng.uniform(-0.14, 0.14, size=len(ok_vals))
                    ax.scatter(np.full(len(ok_vals), i) + jitter, ok_vals,
                               color="#111111", s=24, alpha=0.72, zorder=5)

        valid_vals = [v for v, st in zip(means, statuses) if st == "ok" and v > 0]
        use_log = bool(valid_vals and (max(valid_vals) / max(min(valid_vals), 1e-6) > 8.0))
        if use_log:
            ax.set_yscale("log")
            ymax = max(valid_vals) * 2.4
            ymin = min(valid_vals) * 0.55
            ax.set_ylim(ymin, ymax)
        elif valid_vals:
            ax.set_ylim(0, max(valid_vals) * 1.28)

        prim_val = means[ENGINE_ORDER.index(prim)]
        for i, (bar, val, st) in enumerate(zip(bars, means, statuses)):
            if st != "ok":
                y_pos = ax.get_ylim()[0] * 1.3 if use_log else ax.get_ylim()[1] * 0.08
                ax.text(bar.get_x() + bar.get_width() / 2, y_pos, st,
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#b00020", rotation=90)
                continue
            label = f"{val:.2f}s" if val < 10 else f"{val:.1f}s"
            if ENGINE_ORDER[i] != prim and prim_val > 0:
                ratio = val / prim_val
                label += f"\n({ratio:.2f}x)"
            elif ENGINE_ORDER[i] == prim:
                label += f"\n({prim.upper()})"
            y_text = val * 1.12 if use_log else val + ax.get_ylim()[1] * 0.02
            ax.text(bar.get_x() + bar.get_width() / 2, y_text, label,
                    ha="center", va="bottom", fontsize=7.1,
                    fontweight="bold" if ENGINE_ORDER[i] in ("routed", "mswdp") else "normal",
                    color="#9e0b0f" if ENGINE_ORDER[i] == "mswdp" else ("#0b5d1e" if ENGINE_ORDER[i] == "routed" else "#222222"))

        ax.set_xticks(x)
        ax.set_xticklabels(ENGINE_ORDER, fontsize=8.3)
        ax.set_title(f"{title}  (n={n_ds} ds)", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_ylabel("Mean Wall Time (s)" + (" [log]" if use_log else ""), fontsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for idx in range(len(regimes), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.tight_layout(rect=[0, 0.01, 1, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ratio_and_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    regimes = [r for r in REGIME_ORDER if r in set(df["regime"])]
    if not regimes:
        return
    prim = primary_engine(df)
    prim_col = {e[0]: e[3] for e in ENGINE_SPECS}.get(prim, "#e31a1c")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(f"Does `-e {prim}` Stay Optimal Across Regimes 1 to 5b?", fontsize=13.5, fontweight="bold", y=0.98)

    # Left: Engine / Primary ratio across regimes (log scale, >1 means primary engine is faster)
    x = np.arange(len(regimes))
    reg_labels = [REGIME_BY_KEY[r][1] for r in regimes]
    compare_engs = [e for e in ENGINE_SPECS if e[0] != prim]
    markers = {"grampa": "^", "pw": "s", "sw-pw": "o", "dp": "P", "sw-dp": "D", "routed": "*", "mswdp": "X"}

    all_ys: List[float] = []
    for eng, short, disp, col in compare_engs:
        ys = []
        for reg in regimes:
            sub = df[(df["regime"] == reg) & (df["status"] == "ok")]
            t_eng = sub[sub["engine"] == eng]["wall_s"].mean()
            t_prim = sub[sub["engine"] == prim]["wall_s"].mean()
            val = t_eng / t_prim if (pd.notna(t_eng) and pd.notna(t_prim) and t_prim > 0) else np.nan
            ys.append(val)
            if np.isfinite(val) and val > 0:
                all_ys.append(val)
        ax1.plot(x, ys, marker=markers[eng], color=col, linewidth=2.1, markersize=7.5, label=disp)

    ymin = min(0.75, min(all_ys) * 0.82) if all_ys else 0.75
    ymax = max(2.2, max(all_ys) * 1.35) if all_ys else 4.0
    ax1.axhline(1.0, color=prim_col, linestyle="--", linewidth=1.8, label=f"-e {prim} baseline (1.0x)")
    ax1.axhspan(ymin, 1.0, color="#ffecec", alpha=0.45, zorder=0)
    ax1.set_yscale("log")
    ax1.set_ylim(ymin, ymax)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}x"))
    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_labels, rotation=20, ha="right", fontsize=8.8)
    ax1.set_ylabel(f"Wall Time Ratio: Engine / {prim}  (log scale; >1 = {prim} faster)", fontsize=9.2)
    ax1.set_title(f"Speedup of `-e {prim}` Over Every Other Engine", fontsize=11, fontweight="bold")
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)
    ax1.legend(loc="best", fontsize=8.2, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Regime x Exact-Engine heatmap of log2(Engine / Best_Exact) + rank annotations
    mat = np.full((len(regimes), len(EXACT_ENGINES)), np.nan)
    ann: List[List[str]] = []
    for ri, reg in enumerate(regimes):
        sub = df[(df["regime"] == reg) & (df["status"] == "ok")]
        means = {e: sub[sub["engine"] == e]["wall_s"].mean() for e in EXACT_ENGINES}
        valid = [(e, v) for e, v in means.items() if pd.notna(v) and v > 0]
        ranked = [e for e, _ in sorted(valid, key=lambda kv: kv[1])]
        best_t = min(v for _, v in valid) if valid else np.nan
        row_ann = []
        for ci, eng in enumerate(EXACT_ENGINES):
            v = means[eng]
            if pd.notna(v) and pd.notna(best_t) and best_t > 0:
                ratio = v / best_t
                mat[ri, ci] = np.log2(max(ratio, 1.0))
                rk = ranked.index(eng) + 1
                row_ann.append(f"#{rk}\n{ratio:.2f}x")
            else:
                st_sub = df[(df["regime"] == reg) & (df["engine"] == eng)]
                st = str(st_sub.iloc[0]["status"]).upper() if not st_sub.empty else "N/A"
                row_ann.append(st)
        ann.append(row_ann)

    vmax = max(2.5, float(np.nanmax(mat))) if np.any(np.isfinite(mat)) else 3.0
    im = ax2.imshow(np.nan_to_num(mat, nan=vmax), cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=vmax)
    for ri in range(len(regimes)):
        for ci in range(len(EXACT_ENGINES)):
            val = mat[ri, ci]
            txt_col = "white" if (np.isfinite(val) and val > vmax * 0.55) else "#111111"
            is_best = ann[ri][ci].startswith("#1\n")
            ax2.text(ci, ri, ann[ri][ci], ha="center", va="center", fontsize=8.5,
                     fontweight="bold" if (is_best or EXACT_ENGINES[ci] == prim) else "normal",
                     color=txt_col)
    # Highlight the primary engine column cleanly
    prim_ci = EXACT_ENGINES.index(prim)
    ax2.add_patch(plt.Rectangle((prim_ci - 0.5, -0.5), 1.0, len(regimes),
                                fill=False, edgecolor="#1b7f2a", linewidth=2.4, zorder=6))
    ax2.set_xticks(np.arange(len(EXACT_ENGINES)))
    ax2.set_xticklabels(EXACT_ENGINES, fontsize=9.2, fontweight="bold")
    ax2.set_yticks(np.arange(len(regimes)))
    ax2.set_yticklabels(reg_labels, fontsize=8.8)
    ax2.set_title("Exact-Engine Rank & Slowdown vs Regime Best", fontsize=11, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("log2(Engine / Best Exact)", fontsize=8.5)

    fig.tight_layout(rect=[0, 0.01, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_phase_breakdown(df: pd.DataFrame, out_path: Path) -> None:
    regimes = [r for r in REGIME_ORDER if r in set(df["regime"])]
    if not regimes:
        return
    ncols = 3
    nrows = int(np.ceil(len(regimes) / ncols))
    prim = primary_engine(df)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 4.6 * nrows), squeeze=False)
    fig.suptitle(f"Exact-Engine Phase Breakdown Across Regimes 1 to 5b (How `-e {prim}` & `-e routed` Adapt)",
                 fontsize=13.5, fontweight="bold", y=0.985)

    phases = [
        ("t_build",           "Build MTs",             "#4e79a7"),
        ("t_coll_filt_route", "Collapse/Filter/Route", "#f28e2b"),
        ("t_sweep",           "Target Sweep",          "#59a14f"),
        ("t_recon",           "Pairwise / DP Recon",   "#e15759"),
        ("t_maps_io",         "Maps & I/O",            "#b07aa1"),
    ]
    x = np.arange(len(EXACT_ENGINES))

    for idx, reg in enumerate(regimes):
        ax = axes[idx // ncols][idx % ncols]
        sub = df[(df["regime"] == reg) & (df["status"] == "ok")]
        title = REGIME_BY_KEY.get(reg, (reg, reg, reg, ""))[1]

        bottoms = np.zeros(len(EXACT_ENGINES))
        for col_name, plabel, pcol in phases:
            vals = np.array([
                float(sub[sub["engine"] == e][col_name].mean()) if not sub[sub["engine"] == e].empty else 0.0
                for e in EXACT_ENGINES
            ])
            ax.bar(x, vals, bottom=bottoms, color=pcol, label=plabel, width=0.62, edgecolor="white", linewidth=0.5)
            bottoms += vals

        # Annotate primary engine mode at top of subplot
        prim_modes = sorted(set(sub[sub["engine"] == prim]["auto_mode"].dropna().tolist()))
        mode_note = " | ".join(prim_modes)[:56] if prim_modes else ""
        ax.set_title(f"{title}\n{prim}: {mode_note}", fontsize=9.6, fontweight="bold", pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(EXACT_ENGINES, fontsize=8.8)
        ax.set_ylabel("Mean Phase Time (s)", fontsize=8.8)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for idx in range(len(regimes), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(
    df: pd.DataFrame,
    parity_df: pd.DataFrame,
    ds_win: pd.DataFrame,
    reg_win: pd.DataFrame,
    n_mismatches: int,
    out_path: Path,
) -> None:
    prim = primary_engine(df)
    lines: List[str] = []
    lines.append("# GRANDMA Regime-by-Regime Engine Benchmark Report (Regimes 1 to 5b)")
    lines.append("")
    lines.append(f"- **Total runs parsed:** {len(df)} ({int((df['status'] == 'ok').sum())} ok, "
                 f"{int((df['status'] != 'ok').sum())} non-ok)")
    lines.append(f"- **Exact-engine parity checks:** {len(parity_df)} groups checked, "
                 f"**{n_mismatches} mismatches** (`{'PASS' if n_mismatches == 0 else 'FAIL'}`)")
    if not reg_win.empty:
        n_pass = int((reg_win["verdict"].str.startswith("PASS")).sum())
        lines.append(f"- **`-e {prim}` optimality across regimes:** **{n_pass}/{len(reg_win)}** regimes #1 or within 8% of best other exact engine")
    lines.append("")

    lines.append("## 1. Executive Summary by Regime (1 to 5b)")
    lines.append("")
    lines.append(f"| Regime | Datasets | Best Exact Engine | Best Mean (s) | `-e {prim}` Mean (s) | `{prim}` Rank | `{prim} / Best Other` | Observed `{prim}` Mode | Verdict |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---|---|")
    for _, r in reg_win.iterrows():
        ratio_s = f"{r['primary_over_best_other']:.2f}x" if pd.notna(r["primary_over_best_other"]) else "N/A"
        rank_s = f"#{int(r['primary_rank'])}" if pd.notna(r["primary_rank"]) else "N/A"
        lines.append(
            f"| **{r['title']}** | {int(r['n_datasets'])} | `{r['best_exact_engine']}` | "
            f"{r['best_exact_mean_s']:.2f} | {r['primary_mean_s']:.2f} | {rank_s} | "
            f"{ratio_s} | {r['primary_modes']} | {r['verdict']} |"
        )
    lines.append("")

    lines.append("## 2. Per-Dataset Wall Time Matrix (seconds)")
    lines.append("")
    hdr = "| Regime | Dataset | " + " | ".join(f"`{e}`" for e in ENGINE_ORDER) + f" | `{prim}` Mode | `routed` Routing |"
    sep = "|---|---|" + "|".join("---:" for _ in ENGINE_ORDER) + "|---|---|"
    lines.append(hdr)
    lines.append(sep)
    for (reg, ds), sub in df.groupby(["regime", "dataset"], sort=False):
        by_e = {r["engine"]: r for _, r in sub.iterrows()}
        cells = []
        for e in ENGINE_ORDER:
            if e not in by_e:
                cells.append("-")
            elif by_e[e]["status"] != "ok":
                cells.append(f"**{by_e[e]['status'].upper()}**")
            else:
                cells.append(f"{by_e[e]['wall_s']:.2f}")
        pmode = by_e[prim]["auto_mode"] if prim in by_e else ""
        rmode = by_e["routed"]["auto_mode"] if "routed" in by_e else ""
        lines.append(f"| `{reg}` | `{sub['base_dataset'].iloc[0]}` | " + " | ".join(cells) + f" | {pmode} | {rmode} |")
    lines.append("")

    lines.append("## 3. Exact-Engine Score Parity Verification")
    lines.append("")
    lines.append("> Note: Engines are grouped by `n_gts_kept`. In Regime 2 (natural default cap), `pw`/`sw-pw`/`sw-dp` "
                 "apply `DEFAULT_CAP = 15` while `dp`/`routed`/`mswdp` are uncapped, so parity is verified independently within "
                 "each kept-GT group (in particular, `dp == routed == mswdp` must always agree to 0.0 across all MTs).")
    lines.append("")
    lines.append("| Regime | Dataset | Kept GTs | Exact Engines Checked | MTs Checked | Max Abs Diff | Status |")
    lines.append("|---|---|---:|---|---:|---:|---|")
    for _, r in parity_df.iterrows():
        lines.append(
            f"| `{r['regime']}` | `{r['dataset']}` | {int(r['n_gts_kept'])} | `{r['engines']}` | "
            f"{int(r['n_mts_checked'])} | {r['max_abs_diff']:.2e} | **{r['status']}** |"
        )
    lines.append("")

    lines.append("## 4. Generated Plots")
    lines.append("")
    lines.append("- `plots/regime_runtime_comparison.png` — 2x3 faceted wall-time comparison across Regimes 1 to 5b.")
    lines.append(f"- `plots/regime_ratio_and_rank_heatmap.png` — `Engine / {prim}` speedup ratio and exact-engine rank heatmap.")
    lines.append(f"- `plots/regime_phase_breakdown.png` — Stacked phase breakdown showing how `-e {prim}` and `-e routed` adapt per regime.")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="GRANDMA regime-by-regime (1 to 5b) engine benchmark report")
    ap.add_argument("--runs", required=True, help="Path to runner.py experiment output directory")
    ap.add_argument("--toml", default=None, help="Optional path to regime_engine_benchmark.toml")
    ap.add_argument("--out", required=True, help="Output directory for CSVs, Markdown report, and plots")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any exact-engine score parity mismatch occurs")
    args = ap.parse_args()

    runs_dir = Path(args.runs).resolve()
    toml_path = Path(args.toml).resolve() if args.toml else None
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"

    df, score_tables = collect_runs(runs_dir, toml_path)
    if df.empty:
        print(f"ERROR: No completed runs found in {runs_dir}", file=sys.stderr)
        return 2

    parity_df, n_mismatches = check_parity(df, score_tables)
    ds_win, reg_win = compute_winners(df)

    df.to_csv(out_dir / "regime_summary.csv", index=False)
    reg_win.to_csv(out_dir / "regime_winners.csv", index=False)
    ds_win.to_csv(out_dir / "regime_dataset_winners.csv", index=False)
    parity_df.to_csv(out_dir / "regime_parity.csv", index=False)

    write_markdown_report(df, parity_df, ds_win, reg_win, n_mismatches, out_dir / "regime_verification.md")
    plot_runtime_comparison(df, plots_dir / "regime_runtime_comparison.png")
    plot_ratio_and_heatmap(df, plots_dir / "regime_ratio_and_rank_heatmap.png")
    plot_phase_breakdown(df, plots_dir / "regime_phase_breakdown.png")

    prim = primary_engine(df)
    print(f"[regime_engine_benchmark] Parsed {len(df)} runs across {df['regime'].nunique()} regimes.")
    print(f"[regime_engine_benchmark] Parity checks: {len(parity_df)} groups, {n_mismatches} mismatches.")
    if not reg_win.empty:
        for _, r in reg_win.iterrows():
            ratio = f"{r['primary_over_best_other']:.2f}x" if pd.notna(r["primary_over_best_other"]) else "N/A"
            rk = f"#{int(r['primary_rank'])}" if pd.notna(r["primary_rank"]) else "N/A"
            print(f"  - {r['title']:22s} | best={r['best_exact_engine']:6s} ({r['best_exact_mean_s']:.2f}s) | "
                  f"{prim}={r['primary_mean_s']:.2f}s ({rk}, {ratio} vs best other) | {r['primary_modes']}")
    print(f"[regime_engine_benchmark] Report written to {out_dir / 'regime_verification.md'}")

    if args.strict and n_mismatches > 0:
        print(f"ERROR: --strict failed with {n_mismatches} exact-engine score parity mismatches!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
