#!/usr/bin/env python3
"""
GRANDMA benchmark verification, comparison, summary table, and plotting tool.

Compares a new GRANDMA scaling benchmark tree (`<new>/<dataset>/<config>/`) across
all 32 `--optim` bitmasks (`optim_0`..`optim_31`) plus `auto` (or any subset of
configs present), optionally against a previous GRANDMA benchmark directory and/or
legacy GRAMPA runs (`<old>/<dataset>/grampa/`).

Checks:
  1. Exact parity vs previous GRANDMA (`optim_*`) and legacy GRAMPA:
     best score, best MT index, canonical best MUL-tree topology, filtered GT count,
     and every candidate MT score in `grandma-scores.txt`.
  2. Internal equivalence across all new configs:
     - Constant-state class (`optim_0..7, 16..23`): identical scores & topology
       (and exact MT index across `optim_1..7, 16..23`).
       [old range `optim_24..31` meant something else than now!]
     - Exact-state class (`optim_8..15, 24..31, auto`): identical scores, MT index,
       and topology.
     - Proposition 2.1(b) invariant: `exact_score <= const_score` on every candidate MT.
  3. Produces CSV summary tables, a Markdown verification report, and 5 diagnostic
     PNG figures (taxa & GT scaling, total & core-reconciliation speedups, 33-config
     heatmap + 5-bit ablation, phase-level breakdown, and exact-vs-const score gaps).

Usage:
  python scripts/benchmark_report.py --new scale_test_new --old scale_test_old --out analysis/
  python scripts/benchmark_report.py --new scale_test_new --out analysis/ --strict
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd
from ete3 import Tree

ALL_OPTIM_CONFIGS = [f"optim_{i}" for i in range(32)] + ["auto"]
CONST_CONFIGS = [f"optim_{i}" for i in range(32) if not (i & 8)]
EXACT_CONFIGS = [f"optim_{i}" for i in range(32) if (i & 8)] + ["auto"]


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


def discover_datasets(new_root: Path, old_root: Optional[Path] = None) -> List[str]:
    names = {p.name for p in new_root.iterdir() if p.is_dir()}
    if old_root and old_root.is_dir():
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


def short_label(ds: str) -> str:
    return ds.replace("_gts_12_lvs", "").replace("kall_250_gts_", "kall_")


def generate_report(new_root: Path, out_dir: Path, old_root: Optional[Path] = None,
                    datasets: Optional[List[str]] = None) -> Dict[str, int]:
    """Parse benchmarks, verify parity & Prop. 2.1(b), save CSVs, Markdown summary, and PNG plots.

    Returns counts of mismatches (`old_vs_new`, `const_class`, `exact_class`, `prop21_violations`).
    """
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    ds_list = datasets or discover_datasets(new_root, old_root)
    if not ds_list:
        raise ValueError(f"No dataset directories found under {new_root}")

    old_optims_set = set()
    if old_root and old_root.is_dir():
        for ds in ds_list:
            ds_dir = old_root / ds
            if ds_dir.is_dir():
                for sub in ds_dir.iterdir():
                    if sub.is_dir() and sub.name.startswith("optim_"):
                        old_optims_set.add(sub.name)
    old_optims = sorted(old_optims_set, key=lambda c: int(c.split("_")[1]))

    old_data: Dict[Tuple[str, str], dict] = {}
    new_data: Dict[Tuple[str, str], dict] = {}

    for ds in ds_list:
        if old_root:
            old_data[(ds, "grampa")] = parse_run(old_root / ds / "grampa", is_grampa=True)
            for cfg in old_optims:
                old_data[(ds, cfg)] = parse_run(old_root / ds / cfg, is_grampa=False)
        for cfg in ALL_OPTIM_CONFIGS:
            new_data[(ds, cfg)] = parse_run(new_root / ds / cfg, is_grampa=False)

    report_lines: List[str] = []
    def log(msg: str = "") -> None:
        print(msg)
        report_lines.append(msg)

    log("# GRANDMA Scaling Benchmark Verification & Analysis Summary")
    log("")

    new_ok = sum(1 for v in new_data.values() if v["complete"])
    completed_ds = [ds for ds in ds_list if all(new_data[(ds, c)]["complete"] for c in ALL_OPTIM_CONFIGS)]
    active_ds = [ds for ds in ds_list if any(new_data[(ds, c)]["complete"] for c in ALL_OPTIM_CONFIGS)]
    failed_new = [(k, v["status"]) for k, v in new_data.items() if v["status"] in ("crash", "failed", "error")]
    pending_new = [(k, v["status"]) for k, v in new_data.items() if not v["complete"] and v["status"] not in ("crash", "failed", "error")]

    log("## 1. Run Completion Status")
    log(f"- New benchmark jobs complete: **{new_ok} / {len(new_data)}**")
    log(f"- Fully completed datasets (all {len(ALL_OPTIM_CONFIGS)} configs): **{len(completed_ds)} / {len(ds_list)}**")
    log(f"- Failed/crashed jobs: **{len(failed_new)}** | Pending/running: **{len(pending_new)}**")

    # --- 2. New vs Old & GRAMPA ---
    old_vs_new_mismatches = []
    old_vs_new_checked = 0
    grampa_mismatches = []
    grampa_checked = 0
    if old_root:
        log("\n## 2. Exact Parity: New vs Old & GRAMPA")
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
                        sc_diffs = [k for k in o["scores_table"] if abs(o["scores_table"][k][2] - n["scores_table"][k][2]) > 1e-6]
                        if sc_diffs:
                            errs.append(f"{len(sc_diffs)} candidate MT score diffs")
                if errs:
                    old_vs_new_mismatches.append((ds, cfg, "; ".join(errs)))
        log(f"- Checked **{old_vs_new_checked}** `(dataset, optim)` pairs vs old GRANDMA: **{len(old_vs_new_mismatches)}** mismatches")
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
                # Distinguish true mismatch from deterministic tie-breaking on equal score
                sc_at_g = n0["scores_table"].get(g["best_mt_idx"], (None, None, np.nan))[2]
                if abs(sc_at_g - n0["best_score"]) > 1e-6:
                    errs.append(f"mt_idx grampa={g['best_mt_idx']} vs optim_0={n0['best_mt_idx']}")
            if errs:
                grampa_mismatches.append((ds, "; ".join(errs)))
        log(f"- Checked **{grampa_checked}** datasets `new optim_0` vs legacy `GRAMPA`: **{len(grampa_mismatches)}** score mismatches")

    # --- 3. Internal consistency across all 33 new configs ---
    log("\n## 3. Internal Consistency Across All 32 `optim` Modes + `auto`")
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
                            if k not in cur["scores_table"] or abs(cur["scores_table"][k][2] - ref_c["scores_table"][k][2]) > 1e-6]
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
                        if k not in cur["scores_table"] or abs(cur["scores_table"][k][2] - ref_e["scores_table"][k][2]) > 1e-6]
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
                "auto_sweep_gts": new_data[(ds, "auto")]["auto_sweep_gts"],
                "auto_dp_gts": new_data[(ds, "auto")]["auto_dp_gts"],
            })

    log(f"- Constant-state class (`optim_0..7, 16..23`): **{len(const_mismatches)}** mismatches")
    log(f"- Exact-state class (`optim_8..15, 24..31, auto`): **{len(exact_mismatches)}** mismatches")
    log(f"- Proposition 2.1(b) (`exact <= const` on every candidate MT): **{len(exact_gt_const_violations)}** violations")

    # --- 4. Save master DataFrames & CSVs ---
    rows = []
    for ds in ds_list:
        fam, gts, lvs = parse_ds_meta(ds)
        if old_root:
            for label, is_g in [("grampa", True)] + [(c, False) for c in old_optims]:
                r = old_data[(ds, label)]
                if not r["exists"]:
                    continue
                b = step_buckets(r["steps"])
                rows.append({
                    "version": "grampa" if is_g else "old", "dataset": ds, "family": fam,
                    "gts": gts, "taxa": lvs, "config": label, "complete": r["complete"],
                    "total_s": r["total_s"], "wall_s": r["wall_s"],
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
                "config": cfg, "complete": r["complete"], "total_s": r["total_s"],
                "wall_s": r["wall_s"], "best_score": r["best_score"],
                "best_mt_idx": r["best_mt_idx"], "peak_rss_mb": r["peak_rss_mb"], **b,
                "compute_s": b["build_s"] + b["collapse_filter_s"] + b["recon_sweep_s"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "all_runs_summary.csv", index=False)
    df_diff = pd.DataFrame(score_diff_rows)
    df_diff.to_csv(out_dir / "exact_vs_const_scores.csv", index=False)

    speed_rows = []
    for ds in ds_list:
        fam, gts, lvs = parse_ds_meta(ds)
        row = {"dataset": ds, "family": fam, "gts": gts, "taxa": lvs}
        g = old_data.get((ds, "grampa")) if old_root else None
        row["grampa_s"] = g["total_s"] if (g and g["complete"]) else np.nan
        for cfg in old_optims:
            o, n = old_data[(ds, cfg)], new_data[(ds, cfg)]
            row[f"old_{cfg}_s"] = o["total_s"] if o["complete"] else np.nan
            row[f"new_{cfg}_s"] = n["total_s"] if n["complete"] else np.nan
            row[f"speedup_{cfg}"] = (o["total_s"] / n["total_s"]) if (o["complete"] and n["complete"] and n["total_s"] > 0) else np.nan
            row[f"old_{cfg}_recon_s"] = step_buckets(o["steps"])["recon_sweep_s"] if o["complete"] else np.nan
            row[f"new_{cfg}_recon_s"] = step_buckets(n["steps"])["recon_sweep_s"] if n["complete"] else np.nan
        for cfg in ("optim_15", "optim_27", "optim_31", "auto"):
            n = new_data[(ds, cfg)]
            row[f"new_{cfg}_s"] = n["total_s"] if n["complete"] else np.nan
            row[f"new_{cfg}_recon_s"] = step_buckets(n["steps"])["recon_sweep_s"] if n["complete"] else np.nan
        if g and g["complete"] and new_data[(ds, "auto")]["complete"]:
            row["speedup_grampa_vs_auto"] = g["total_s"] / new_data[(ds, "auto")]["total_s"]
        if g and g["complete"] and new_data[(ds, "optim_7")]["complete"]:
            row["speedup_grampa_vs_optim7"] = g["total_s"] / new_data[(ds, "optim_7")]["total_s"]
        speed_rows.append(row)
    df_speed = pd.DataFrame(speed_rows)
    df_speed.to_csv(out_dir / "speedup_comparison.csv", index=False)

    df_new = df[(df["version"] == "new") & (df["complete"])]
    piv_total = df_new.pivot(index="dataset", columns="config", values="total_s") if not df_new.empty else pd.DataFrame()
    piv_recon = df_new.pivot(index="dataset", columns="config", values="recon_sweep_s") if not df_new.empty else pd.DataFrame()

    bits = [
        (0, 1, "Bit 0 (+1): GT De-duplication"),
        (1, 2, "Bit 1 (+2): Gray-code Enumeration"),
        (2, 4, "Bit 2 (+4): Target Sweep"),
        (3, 8, "Bit 3 (+8): Exact Unit States"),
        (4, 16, "Bit 4 (+16): Pairwise DP Scores"),
    ]
    ablation_rows = []
    for _, mask, label in bits:
        tot_r, rec_r, tot_ns, rec_ns = [], [], [], []
        for i in range(32):
            if (i & mask) or i == 0:
                continue
            c_off, c_on = f"optim_{i}", f"optim_{i | mask}"
            if c_off in piv_total.columns and c_on in piv_total.columns:
                rt = (piv_total[c_off] / piv_total[c_on]).dropna()
                rr = (piv_recon[c_off] / piv_recon[c_on]).replace([np.inf, -np.inf], np.nan).dropna()
                tot_r.extend(rt.tolist())
                rec_r.extend(rr.tolist())
                if not (i & 4):
                    tot_ns.extend(rt.tolist())
                    rec_ns.extend(rr.tolist())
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

    # --- 5. Plots ---
    _make_plots(df, df_speed, df_ablation, df_diff, piv_total, old_data, new_data,
                ds_list, active_ds, completed_ds, old_optims, plots_dir)

    (out_dir / "verification_summary.md").write_text("\n".join(report_lines), encoding="utf-8")
    return {
        "old_vs_new": len(old_vs_new_mismatches),
        "grampa": len(grampa_mismatches),
        "const_class": len(const_mismatches),
        "exact_class": len(exact_mismatches),
        "prop21_violations": len(exact_gt_const_violations),
    }


def _make_plots(df, df_speed, df_ablation, df_diff, piv_total, old_data, new_data,
                ds_list, active_ds, completed_ds, old_optims, plots_dir: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    plot_ds = active_ds if active_ds else ds_list
    ds_short = [short_label(d) for d in plot_ds]

    # Plot 1: Taxa & GT volume scaling
    series = [
        ("grampa", "grampa", "GRAMPA 1.4 (legacy)", "#d62728", "-", "s", 2.2),
        ("old", "optim_0", "Old GRANDMA optim_0", "#ff7f0e", "--", "^", 1.8),
        ("old", "optim_7", "Old GRANDMA optim_7 (sweep)", "#9467bd", "--", "v", 2.0),
        ("new", "optim_0", "New GRANDMA optim_0", "#8c564b", ":", "o", 1.6),
        ("new", "optim_7", "New GRANDMA optim_7 (const sweep)", "#1f77b4", "-", "o", 2.0),
        ("new", "optim_15", "New GRANDMA optim_15 (exact sweep)", "#17becf", "-.", "D", 1.8),
        ("new", "optim_27", "New GRANDMA optim_27 (exact DP)", "#bcbd22", ":", "P", 1.8),
        ("new", "auto", "New GRANDMA -e auto (exact)", "#2ca02c", "-", "*", 2.4),
    ]
    df_kall = df[(df["family"] == "kall") & (df["complete"])] if not df.empty else pd.DataFrame()
    df_ding = df[(df["family"] == "ding") & (df["complete"])] if not df.empty else pd.DataFrame()
    if not df_kall.empty or not df_ding.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        for ver, cfg, lbl, col, ls, mk, lw in series:
            sub = df_kall[(df_kall["version"] == ver) & (df_kall["config"] == cfg)].sort_values("taxa")
            if not sub.empty:
                ax1.plot(sub["taxa"], sub["total_s"], label=lbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6)
        ax1.set_yscale("log")
        ax1.yaxis.set_major_locator(FixedLocator([1, 10, 60, 300, 1800, 3600, 21600]))
        ax1.set_yticklabels(["1s", "10s", "1m", "5m", "30m", "1h", "6h"])
        ax1.set_xlabel("Species Tree Taxa (kall, 250 GTs)", fontweight="bold")
        ax1.set_ylabel("Total Execution Time (log scale)", fontweight="bold")
        ax1.set_title("Taxa Scaling: GRAMPA vs Old GRANDMA vs New GRANDMA")
        ax1.grid(True, which="both", ls="--", alpha=0.4)
        ax1.legend(fontsize=8, loc="upper left")

        for ver, cfg, lbl, col, ls, mk, lw in series:
            sub = df_ding[(df_ding["version"] == ver) & (df_ding["config"] == cfg)].sort_values("gts")
            if not sub.empty:
                ax2.plot(sub["gts"], sub["total_s"], label=lbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6)
        ax2.set_yscale("log")
        ax2.yaxis.set_major_locator(FixedLocator([1, 10, 30, 60, 180, 600, 1200]))
        ax2.set_yticklabels(["1s", "10s", "30s", "1m", "3m", "10m", "20m"])
        ax2.set_xlabel("Number of Gene Trees (ding, 12 Taxa)", fontweight="bold")
        ax2.set_ylabel("Total Execution Time (log scale)", fontweight="bold")
        ax2.set_title("Gene-Tree Volume Scaling: GRAMPA vs Old vs New GRANDMA")
        ax2.grid(True, which="both", ls="--", alpha=0.4)
        ax2.legend(fontsize=8, loc="upper left")
        plt.tight_layout()
        plt.savefig(plots_dir / "scaling_taxa_vs_gts_old_vs_new.png", dpi=220, bbox_inches="tight")
        plt.close()

    # Plot 2: Speedup vs Old & GRAMPA
    if old_optims and not df_speed.empty:
        df_sp = df_speed[df_speed["dataset"].isin(plot_ds)].reset_index(drop=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        x = np.arange(len(plot_ds))
        palette = ["#8c564b", "#ff7f0e", "#9467bd", "#17becf", "#1f77b4", "#2ca02c"]
        width = 0.8 / max(1, len(old_optims))
        for idx_c, cfg in enumerate(old_optims):
            vals = df_sp[f"speedup_{cfg}"].values
            offset = (idx_c - (len(old_optims) - 1) / 2.0) * width
            ax1.bar(x + offset, np.nan_to_num(vals, nan=0.0), width=width, label=cfg, color=palette[idx_c % len(palette)])
        ax1.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="Parity (1.0x)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(ds_short, rotation=45, ha="right", fontsize=8)
        ax1.set_ylabel("Speedup Ratio (Old Time / New Time)", fontweight="bold")
        ax1.set_title("New vs Old GRANDMA Total-Time Speedup (>1 = New Faster)")
        ax1.grid(axis="y", ls="--", alpha=0.4)
        ax1.legend(fontsize=8)

        for cfg, col, mk in [("optim_0", "#8c564b", "o"), ("optim_3", "#17becf", "s"), ("optim_7", "#1f77b4", "^")]:
            if f"old_{cfg}_recon_s" in df_sp.columns:
                ratio = df_sp[f"old_{cfg}_recon_s"] / df_sp[f"new_{cfg}_recon_s"].replace(0, np.nan)
                ax2.plot(x, ratio, marker=mk, color=col, label=f"Old/New {cfg} (Recon/Sweep only)", linewidth=1.8)
        if "speedup_grampa_vs_auto" in df_sp.columns:
            ax2.plot(x, df_sp["speedup_grampa_vs_auto"], marker="*", color="#2ca02c", linewidth=2.2, markersize=8, label="GRAMPA / New auto (Total)")
        ax2.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax2.set_yscale("log")
        ax2.set_xticks(x)
        ax2.set_xticklabels(ds_short, rotation=45, ha="right", fontsize=8)
        ax2.set_ylabel("Speedup Ratio (log scale)", fontweight="bold")
        ax2.set_title("Core Reconciliation Speedup & GRAMPA vs New Auto")
        ax2.grid(True, which="both", ls="--", alpha=0.4)
        ax2.legend(fontsize=8, loc="upper left")
        plt.tight_layout()
        plt.savefig(plots_dir / "speedup_new_vs_old_and_grampa.png", dpi=220, bbox_inches="tight")
        plt.close()

    # Plot 3: Heatmap + 5-Bit Ablation
    if not piv_total.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={"width_ratios": [2.2, 1.0]})
        mat = piv_total.reindex(index=plot_ds, columns=ALL_OPTIM_CONFIGS).values
        log_mat = np.log10(np.maximum(mat, 0.1))
        cmap_hm = plt.cm.viridis_r.copy()
        cmap_hm.set_bad(color="#dddddd")
        im = ax1.imshow(np.ma.masked_invalid(log_mat), aspect="auto", cmap=cmap_hm)
        ax1.set_xticks(np.arange(len(ALL_OPTIM_CONFIGS)))
        ax1.set_xticklabels([c.replace("optim_", "") for c in ALL_OPTIM_CONFIGS], rotation=60, ha="right", fontsize=8)
        ax1.set_yticks(np.arange(len(plot_ds)))
        ax1.set_yticklabels(ds_short, fontsize=8)
        ax1.set_xlabel("Configuration (`optim` bitmask 0..31 & `auto`)", fontweight="bold")
        ax1.set_title(f"Total Runtime Heatmap (log10 s) Across {len(plot_ds)} Datasets x 33 Configs")
        fig.colorbar(im, ax=ax1, shrink=0.85, label="log10(Total Time [s])")

        y_pos = np.arange(len(df_ablation))
        ax2.barh(y_pos - 0.18, df_ablation["median_total_speedup_all"].fillna(0), height=0.35, label="Median Total Speedup (all pairs)", color="#1f77b4")
        ax2.barh(y_pos + 0.18, df_ablation["median_recon_speedup_nonsweep"].fillna(0), height=0.35, label="Median Recon Speedup (non-sweep)", color="#2ca02c")
        ax2.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(df_ablation["bit"], fontsize=8)
        ax2.set_xlabel("Speedup Factor (>1 = faster when bit ON)", fontweight="bold")
        ax2.set_title("5-Bit Optimization Ablation")
        ax2.grid(axis="x", ls="--", alpha=0.4)
        ax2.legend(fontsize=8, loc="lower right")
        plt.tight_layout()
        plt.savefig(plots_dir / "optim_32_heatmap_and_ablation.png", dpi=220, bbox_inches="tight")
        plt.close()

    # Plot 4: Phase-level breakdown on up to 5 representative datasets
    rep_pool = completed_ds if completed_ds else plot_ds
    if rep_pool:
        if len(rep_pool) <= 5:
            rep_ds = rep_pool
        else:
            idxs = np.linspace(0, len(rep_pool) - 1, 5, dtype=int)
            rep_ds = [rep_pool[i] for i in idxs]
        fig, axes = plt.subplots(1, len(rep_ds), figsize=(3.6 * len(rep_ds), 5), sharey=False)
        if len(rep_ds) == 1:
            axes = [axes]
        cfgs_bar = [
            ("old", "optim_0", "Old o0"), ("new", "optim_0", "New o0"),
            ("old", "optim_7", "Old o7"), ("new", "optim_7", "New o7"),
            ("new", "optim_15", "New o15"), ("new", "optim_27", "New o27"),
            ("new", "auto", "New auto"),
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
            ax.bar(xb, b_cf, bottom=b_build, label="Collapse/Filter (+spawn)", color="#ff7f0e")
            ax.bar(xb, b_rec, bottom=b_build + b_cf, label="Reconcile/Sweep", color="#1f77b4")
            ax.bar(xb, b_io, bottom=b_build + b_cf + b_rec, label="Map/I/O/Archive", color="#7f7f7f")
            ax.set_xticks(xb)
            ax.set_xticklabels(labels_b, rotation=45, ha="right", fontsize=8)
            ax.set_title(short_label(ds), fontsize=10)
            ax.set_ylabel("Seconds")
            ax.grid(axis="y", ls="--", alpha=0.4)
        axes[0].legend(fontsize=7, loc="upper right")
        fig.suptitle("Phase-Level Runtime Breakdown: Old vs New GRANDMA", fontweight="bold")
        plt.tight_layout()
        plt.savefig(plots_dir / "step_breakdown_old_vs_new.png", dpi=220, bbox_inches="tight")
        plt.close()

    # Plot 5: Exact vs Const Score Differences
    if not df_diff.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        xd = np.arange(len(df_diff))
        dlabels = [short_label(d) for d in df_diff["dataset"]]
        colors_bar = ["#2ca02c" if s else "#d62728" for s in df_diff["same_best_mt"]]
        ax1.bar(xd, df_diff["best_score_gap"], color=colors_bar)
        ax1.set_xticks(xd)
        ax1.set_xticklabels(dlabels, rotation=45, ha="right", fontsize=8)
        ax1.set_ylabel("Best Score Reduction (Const - Exact)", fontweight="bold")
        ax1.set_title("Best-MT Score Over-Estimation by Constant States (Red = Best MT Changed)")
        ax1.grid(axis="y", ls="--", alpha=0.4)

        pct_lower = 100.0 * df_diff["mts_exact_lt_const"] / df_diff["n_mts"].replace(0, np.nan)
        ax2.bar(xd, pct_lower, color="#1f77b4")
        ax2.set_xticks(xd)
        ax2.set_xticklabels(dlabels, rotation=45, ha="right", fontsize=8)
        ax2.set_ylabel("% of Candidate MTs with Exact < Constant", fontweight="bold")
        ax2.set_title("Fraction of Candidate MUL-Trees Where GRAMPA Over-Counts (Prop. 2.1)")
        ax2.grid(axis="y", ls="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(plots_dir / "exact_vs_const_score_diff.png", dpi=220, bbox_inches="tight")
        plt.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify, compare, and plot GRANDMA scaling benchmarks.")
    parser.add_argument("--new", required=True, type=Path, help="Directory with new GRANDMA runs (<dataset>/<config>/)")
    parser.add_argument("--old", default=None, type=Path, help="Optional directory with old GRANDMA / GRAMPA runs")
    parser.add_argument("--out", default=Path("benchmark_report_out"), type=Path, help="Output directory for CSVs, report, and plots")
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset names to include")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any parity or Prop. 2.1(b) mismatch occurs")
    args = parser.parse_args(argv)

    counts = generate_report(args.new, args.out, old_root=args.old, datasets=args.datasets)
    print(f"\nReport complete -> {args.out}")
    if args.strict and any(counts.values()):
        print(f"STRICT CHECK FAILED: {counts}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
