#!/usr/bin/env python3
"""
Shared parts of the engine report scripts
(`engine_regression_report.py`, `engine_depth_report.py`, `engine_regime_report.py`).

  - One style per `-e` engine (label, color, line style, marker, line width) and the
    `--optim` bitmask each engine maps to, so an engine looks the same in every report.
  - The five runtime phases, the benchmark step names in each, and one color per phase.
  - The benchmark-file parser (a step name that appears twice is summed).
  - Common matplotlib styling: dotted grid, no top/right spines, bold titles, one dpi,
    ratio axes drawn as `1x, 2x, ...` with the slowdown side (< 1x) shaded.
  - The two figures the depth and regime reports share:
      * `plot_ratio_and_heatmap`: `Engine / primary` speedup ratio per group next to the
        exact-engine rank & slowdown heatmap;
      * `plot_phase_breakdown`: stacked phase bars, one panel per group plus a mean panel.

Not a script: the reports import it from their own folder.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------------------
# Engines
# --------------------------------------------------------------------------------------

class EngineStyle(NamedTuple):
    key: str
    desc: str
    color: str
    ls: object
    marker: str
    lw: float
    optim: str  # `--optim` bitmask config the preset maps to (config.py ENGINES)


ENGINES: List[EngineStyle] = [
    EngineStyle("grampa", "const pw",      "#8c564b", "--", "^", 2.0, "optim_3"),
    EngineStyle("pw",     "exact pw",      "#ff7f0e", "-.", "s", 2.0, "optim_11"),
    EngineStyle("sw-pw",  "sweep + pw",    "#1f77b4", "-",  "o", 2.2, "optim_15"),
    EngineStyle("dp",     "exact DP",      "#9467bd", ":",  "P", 2.1, "optim_27"),
    EngineStyle("sw-dp",  "sweep + DP",    "#17becf", "-.", "D", 2.2, "optim_31"),
    EngineStyle("routed", "2-step",        "#2ca02c", "-",  "*", 2.5, "routed"),
    EngineStyle("mswdp",  "default TS-DP", "#e31a1c", "-",  "X", 2.8, "mswdp"),
]
ENGINE: Dict[str, EngineStyle] = {e.key: e for e in ENGINES}
ENGINE_ORDER: List[str] = [e.key for e in ENGINES]
EXACT_ENGINES: Tuple[str, ...] = ("pw", "sw-pw", "dp", "sw-dp", "routed", "mswdp")
ENGINE_DIR_ALIASES: Dict[str, Tuple[str, ...]] = {"routed": ("routed", "auto")}

# The original GRAMPA 1.4 runs (`--old <ds>/grampa/` in the regression report)
GRAMPA14_LABEL = "GRAMPA 1.4 (original)"
GRAMPA14_STYLE = dict(color="#111111", linestyle="-", marker="H", linewidth=2.3)


def engine_label(key: str, with_optim: bool = False) -> str:
    """`-e pw (exact pw)`; with `with_optim`, `-e pw (exact pw, o11)` for bitmask-backed presets."""
    e = ENGINE[key]
    if with_optim and e.optim.startswith("optim_"):
        return f"-e {key} ({e.desc}, o{e.optim[len('optim_'):]})"
    return f"-e {key} ({e.desc})"


def primary_engine(present, default: str = "mswdp") -> str:
    """The engine every other one is compared against: mswdp, else routed, else the last exact engine present."""
    present = set(present)
    for e in ("mswdp", "routed") + tuple(reversed(EXACT_ENGINES)):
        if e in present:
            return e
    return default


# --------------------------------------------------------------------------------------
# Runtime phases
# --------------------------------------------------------------------------------------

class Phase(NamedTuple):
    key: str
    label: str
    color: str
    steps: Tuple[str, ...]              # exact step names (benchmark file, first column)
    prefixes: Tuple[str, ...] = ()      # step names that carry an id, e.g. "... (1.0)"


# Step names as GRANDMA's logger.report_step writes them (v2.8), plus names written by
# older versions (`auto` engine, "Collapsing groups for selected candidates") so older
# run trees keep their totals. A step in no phase is left out of the phase plots.
PHASES: List[Phase] = [
    Phase("build", "Build MTs", "#8c564b", (
        "Counting MUL-trees",
        "Counting MUL-trees to generate",
        "Building MUL-trees",
        "Building eager MUL-trees",
        "Building selected MUL-trees",
        "Building heavy MUL-trees",
        "Building routed MUL-trees",
        "Building cap-check MUL-trees",
        "Building top-k MUL-trees",
        "Building recovery MUL-trees",
        "Building auto MUL-trees",
    )),
    Phase("coll_filt_route", "Collapse / Filter / Route", "#ff7f0e", (
        "Indexing MUL-tree components",
        "Collapsing gene tree groupings",
        "Filtering gene trees over group cap",
        "Collapsing selected gene tree groupings",
        "Collapsing heavy gene tree groupings",
        "Collapsing routed gene tree groupings",
        "Routing gene trees (sweep or DP)",
        "Collapsing auto gene tree groupings",
        "Collapsing groups for selected candidates",
    )),
    Phase("sweep", "Target Sweep", "#17becf", (
        "Sweeping candidate placements",
    )),
    Phase("recon", "Pairwise / DP Recon", "#9467bd", (
        "Reconciliation",
    )),
    Phase("maps_io", "Maps / Relabel / I/O", "#7f7f7f", (
        "Selecting best MUL-trees",
        "Getting maps for relevant trees",
        "Writing filtered gene trees to file",
        "Writing detailed output file",
        "Writing main output files",
        "Plotting score distribution",
        "Orthology of gene copies",
        "Archiving pickle directory",
        "Storing pickle directory",
        "Cleaning up pickle directory",
        "Unpacking pickle archive",
        "Checking for nested events",
        "Partitioning gene trees",
        "Partitioning species tree",
        "Relabeling top non-input species tree",
        "Relabeling gene trees",
        "Writing handoff files",
        "Reading species tree",
        "Reading & repairing species tree",
        "Reading gene trees",
        "Reading & repairing gene trees",
        "Loading species tree from memory",
        "Loading gene trees from memory",
        "Reading ploidy file",
        "Parsing hybrid clades",
        "Applying ploidy constraints",
        "Decomposing input MUL-tree",
    ), prefixes=(
        "Extracting inferred event subproblems",
    )),
]
PHASE_KEYS: List[str] = [p.key for p in PHASES]
_PHASE_OF_STEP: Dict[str, str] = {s: p.key for p in PHASES for s in p.steps}


def phase_of(step: str) -> Optional[str]:
    """Phase key of a benchmark step name, or None if the step is in no phase."""
    if step in _PHASE_OF_STEP:
        return _PHASE_OF_STEP[step]
    for p in PHASES:
        if any(step.startswith(pre) for pre in p.prefixes):
            return p.key
    return None


def parse_benchmarks_tsv(path: Path) -> Dict[str, float]:
    """`<step>\\t<seconds>` rows of a `*-benchmarks.txt` file; the header row and other
    non-numeric rows are skipped, and a step that appears more than once is summed."""
    steps: Dict[str, float] = {}
    if not path.is_file():
        return steps
    for line in path.read_text(errors="replace").splitlines():
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) < 2:
            continue
        try:
            sec = float(parts[1].strip())
        except ValueError:
            continue
        name = parts[0].strip()
        steps[name] = steps.get(name, 0.0) + sec
    return steps


def bucket_steps(steps: Mapping[str, float]) -> Dict[str, float]:
    """Seconds per phase (keys: PHASE_KEYS); steps in no phase are left out."""
    out = {k: 0.0 for k in PHASE_KEYS}
    for name, sec in steps.items():
        k = phase_of(name)
        if k is not None:
            out[k] += float(sec)
    return out


def phase_means(df: pd.DataFrame, cols: Mapping[str, str], engines: Sequence[str],
                engine_col: str = "engine") -> pd.DataFrame:
    """Mean seconds per phase for each engine: rows = engines, columns = PHASE_KEYS
    (`cols` maps each phase key to the column of `df` that holds it). NaN = no rows."""
    out = pd.DataFrame(np.nan, index=list(engines), columns=PHASE_KEYS)
    if df.empty:
        return out
    g = df.groupby(engine_col)[[cols[k] for k in PHASE_KEYS]].mean()
    for e in engines:
        if e in g.index:
            out.loc[e] = g.loc[e].to_numpy(dtype=float)
    return out


# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------

DPI = 200
BASELINE_COLOR = "#444444"   # parity lines (1x) that are not tied to one engine
SLOWER_SHADE = "#ffecec"     # ratio-axis region below 1x
NEUTRAL_DARK = "#4d4d4d"     # muted dark neutral (axes, captions)
NEUTRAL_LIGHT = "#a6a6a6"    # muted light neutral
BAR_BLUE = "#1f77b4"         # primary categorical bar accent (e.g. c=2 MTs, total speedup, unchanged best MT)
BAR_RED = "#d62728"          # secondary high-contrast bar accent (e.g. c>=3 multi-target MTs)
BAR_ORANGE = "#ff7f0e"       # warm categorical bar accent (e.g. Prop. 2.1 over-count fraction)
ALERT = "#b00020"            # failed runs, changed answers
HIGHLIGHT = "#1b7f2a"        # frame around the primary engine's heatmap column
HEATMAP_CMAP = "YlOrRd"      # darker = slower
MISSING_CELL = "#e0e0e0"


def apply_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.linestyle": ":",
        "grid.alpha": 0.45,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "figure.titlesize": 13.5,
        "figure.titleweight": "bold",
    })


def save(fig, path: Path, extra_artists: Optional[Sequence] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = {"bbox_extra_artists": tuple(extra_artists)} if extra_artists else {}
    fig.savefig(path, dpi=DPI, bbox_inches="tight", **kw)
    plt.close(fig)


_RATIO_TICK_SETS = [
    [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 50, 100, 200, 500,
     1000, 2000, 5000, 10000],
    [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 50, 100, 500, 1000, 5000, 10000],
    [0.01, 0.1, 1, 10, 100, 1000, 10000],
]


def _ratio_ticks(lo: float, hi: float) -> List[float]:
    for tick_set in _RATIO_TICK_SETS:
        sel = [t for t in tick_set if lo <= t <= hi]
        if len(sel) <= 8:
            return sel
    return [t for t in _RATIO_TICK_SETS[-1] if lo <= t <= hi]


def style_ratio_axis(ax, values, baseline_label: Optional[str] = None,
                     baseline_color: str = BASELINE_COLOR, log: bool = True, axis: str = "y",
                     top_frac: Optional[float] = None) -> None:
    """Ratio axis as in the regime report: dashed 1x baseline, the < 1x side shaded,
    ticks written as `0.5x, 1x, 2x`, log scale unless `log=False`. The largest value is
    drawn at `top_frac` of the axis (default 0.62 on log, 0.72 on linear axes), which
    leaves the top of the axis free for the legend."""
    vals = [float(v) for v in np.ravel(np.asarray(values, dtype=float)) if np.isfinite(v) and v > 0]
    if log:
        frac = top_frac or 0.62
        lo = min(0.75, min(vals) * 0.82) if vals else 0.75
        hi = max(2.2, lo * (max(vals) / lo) ** (1.0 / frac)) if vals else 4.0
    else:
        frac = top_frac or 0.72
        lo = 0.0
        hi = max(1.5, max(vals) / frac) if vals else 2.0
    if axis == "y":
        ax.axhline(1.0, color=baseline_color, linestyle="--", linewidth=1.8, label=baseline_label, zorder=2)
        ax.axhspan(lo, 1.0, color=SLOWER_SHADE, alpha=0.45, zorder=0)
        if log:
            ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        target = ax.yaxis
    else:
        ax.axvline(1.0, color=baseline_color, linestyle="--", linewidth=1.8, label=baseline_label, zorder=2)
        ax.axvspan(lo, 1.0, color=SLOWER_SHADE, alpha=0.45, zorder=0)
        if log:
            ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        target = ax.xaxis
    if log:
        ticks = _ratio_ticks(lo, hi)
        if len(ticks) >= 2:
            target.set_major_locator(FixedLocator(ticks))
        target.set_minor_formatter(NullFormatter())
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))


def _add_note(fig, note: Optional[str]) -> None:
    if note:
        fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=8.8, color="#555555", style="italic")


# --------------------------------------------------------------------------------------
# Shared figure 1: speedup ratio + exact-engine rank heatmap
# --------------------------------------------------------------------------------------

def plot_ratio_and_heatmap(
    times: pd.DataFrame,
    out_path: Path,
    *,
    prim: str,
    suptitle: str,
    group_labels: Optional[Sequence[str]] = None,
    ratio: Optional[pd.DataFrame] = None,
    ratio_stat: str = "Wall Time Ratio",
    status: Optional[pd.DataFrame] = None,
    heat_title: str = "Exact-Engine Rank & Slowdown vs Best",
    xrot: float = 20,
    note: Optional[str] = None,
) -> None:
    """Left: `Engine / prim` ratio per group (log; > 1 = prim faster). Right: groups x exact
    engines heatmap of log2(Engine / best exact) with `#rank` and the ratio in each cell.

    times:  rows = groups in plot order, columns = engine keys, values = mean time (NaN = no ok run).
    ratio:  optional table like `times` holding `Engine / prim` (default `times[e] / times[prim]`).
    status: optional table like `times` with a short status (CAP_ERR, CRASH, ...) for cells
            without a time; such cells are drawn as the slowest color, cells with neither as N/A.
    note:   optional one-line caption under the figure."""
    groups = list(times.index)
    if not groups or prim not in times.columns:
        return
    labels = [str(g) for g in groups] if group_labels is None else list(group_labels)
    engines = [e for e in ENGINE_ORDER if e in times.columns]
    if ratio is None:
        denom = times[prim].where(times[prim] > 0)
        ratio = times[engines].div(denom, axis=0)
    ratio = ratio.reindex(index=groups)
    exact = [e for e in EXACT_ENGINES if e in engines]

    fig_h = max(5.4, 0.5 * len(groups) + 2.6)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, fig_h), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(suptitle, y=0.98)

    # Left: Engine / prim per group
    x = np.arange(len(groups))
    all_ys: List[float] = []
    for e in engines:
        if e == prim or e not in ratio.columns:
            continue
        ys = ratio[e].to_numpy(dtype=float)
        if not np.isfinite(ys).any():
            continue
        st = ENGINE[e]
        ax1.plot(x, ys, color=st.color, linestyle=st.ls, marker=st.marker, linewidth=st.lw,
                 markersize=7.5, label=engine_label(e))
        all_ys.extend(ys[np.isfinite(ys) & (ys > 0)].tolist())
    style_ratio_axis(ax1, all_ys, baseline_label=f"-e {prim} baseline (1.0x)", baseline_color=ENGINE[prim].color)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=xrot, ha="right" if xrot else "center", fontsize=8.8)
    ax1.set_xlim(-0.4, len(groups) - 0.6)
    ax1.set_ylabel(f"{ratio_stat}: Engine / {prim}  (log scale; >1 = {prim} faster)", fontsize=9.2)
    ax1.set_title(f"Speedup of `-e {prim}` Over Every Other Engine")
    ax1.grid(True, which="both")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.2)

    # Right: groups x exact engines, log2(Engine / best exact) with rank annotations
    mat = np.full((len(groups), len(exact)), np.nan)
    failed = np.zeros(mat.shape, dtype=bool)
    ann: List[List[str]] = []
    for ri, g in enumerate(groups):
        row = times.loc[g, exact].astype(float)
        valid = row[row.notna() & (row > 0)]
        ranked = list(valid.sort_values(kind="stable").index)
        best_t = float(valid.min()) if len(valid) else np.nan
        row_ann = []
        for ci, e in enumerate(exact):
            if e in valid.index:
                r = float(valid[e]) / best_t
                mat[ri, ci] = np.log2(max(r, 1.0))
                row_ann.append(f"#{ranked.index(e) + 1}\n{r:.2f}x")
            else:
                st = ""
                if status is not None and g in status.index and e in status.columns:
                    st = str(status.loc[g, e] or "")
                st = st.upper() if st else "N/A"
                failed[ri, ci] = st != "N/A"
                row_ann.append(st)
        ann.append(row_ann)

    vmax = max(2.5, float(np.nanmax(mat))) if np.any(np.isfinite(mat)) else 3.0
    shown = np.where(failed, vmax, mat)
    cmap = plt.get_cmap(HEATMAP_CMAP).copy()
    cmap.set_bad(MISSING_CELL)
    im = ax2.imshow(np.ma.masked_invalid(shown), cmap=cmap, aspect="auto", vmin=0.0, vmax=vmax)
    for ri in range(len(groups)):
        for ci in range(len(exact)):
            val = shown[ri, ci]
            txt_col = "white" if (np.isfinite(val) and val > vmax * 0.55) else "#111111"
            is_best = ann[ri][ci].startswith("#1\n")
            ax2.text(ci, ri, ann[ri][ci], ha="center", va="center", fontsize=8.5,
                     fontweight="bold" if (is_best or exact[ci] == prim) else "normal", color=txt_col)
    if prim in exact:
        prim_ci = exact.index(prim)
        ax2.add_patch(plt.Rectangle((prim_ci - 0.5, -0.5), 1.0, len(groups),
                                    fill=False, edgecolor=HIGHLIGHT, linewidth=2.4, zorder=6))
    ax2.set_xticks(np.arange(len(exact)))
    ax2.set_xticklabels(exact, fontsize=9.2, fontweight="bold")
    ax2.set_yticks(np.arange(len(groups)))
    ax2.set_yticklabels(labels, fontsize=8.8)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.set_title(heat_title)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("log2(Engine / Best Exact)", fontsize=8.5)

    _add_note(fig, note)
    fig.tight_layout(rect=[0, 0.04 if note else 0.01, 1, 0.94])
    save(fig, out_path)


# --------------------------------------------------------------------------------------
# Shared figure 2: stacked phase breakdown (one panel per group + a mean panel)
# --------------------------------------------------------------------------------------

def plot_phase_breakdown(
    panels: Sequence[Tuple[str, pd.DataFrame, bool]],
    out_path: Path,
    *,
    suptitle: str,
    prim: Optional[str] = None,
    ylabel: str = "Mean Phase Time (s)",
    max_cols: int = 4,
    missing_text: str = "no ok run",
    note: Optional[str] = None,
) -> None:
    """panels: (title, table, is_mean_panel); each table has rows = engine keys and columns =
    PHASE_KEYS (seconds, from `phase_means`). Every panel shows the same engines in the same
    order; an engine without data in a panel gets `missing_text` instead of a bar. The mean
    panel(s) get a light background. One grid slot holds the phase legend; `note` is an
    optional one-line caption under the figure."""
    if not panels:
        return
    engines = [e for e in ENGINE_ORDER if any(e in t.index and t.loc[e].notna().any() for _, t, _ in panels)]
    if not engines:
        return
    n_slots = len(panels) + 1
    # fewest empty grid slots, then the wider grid
    ncols = min(range(min(3, n_slots), min(max_cols, n_slots) + 1),
                key=lambda c: (int(np.ceil(n_slots / c)) * c - n_slots, -c))
    nrows = int(np.ceil(n_slots / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 4.6 * nrows), squeeze=False)
    fig.suptitle(suptitle, y=0.995)
    flat = axes.ravel()
    x = np.arange(len(engines))

    for ax, (title, table, is_mean) in zip(flat, panels):
        t = table.reindex(index=engines, columns=PHASE_KEYS)
        has = t.notna().any(axis=1).to_numpy()
        bottoms = np.zeros(len(engines))
        for p in PHASES:
            vals = np.nan_to_num(t[p.key].to_numpy(dtype=float), nan=0.0)
            ax.bar(x, vals, bottom=bottoms, color=p.color, width=0.62, edgecolor="white", linewidth=0.5, zorder=3)
            bottoms += vals
        ax.set_xticks(x)
        ax.set_xticklabels(engines, rotation=25, ha="right", fontsize=8.6)
        for xi, (lbl, e, h) in enumerate(zip(ax.get_xticklabels(), engines, has)):
            if e == prim:
                lbl.set_fontweight("bold")
            if not h:
                lbl.set_color("#b0b0b0")
                ax.text(xi, 0, missing_text, rotation=90, ha="center", va="bottom", fontsize=7.5, color="#909090")
        ax.set_title(title, fontsize=9.6, pad=6)
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        if is_mean:
            ax.set_facecolor("#f4f4f4")

    leg_ax = flat[len(panels)]
    leg_ax.axis("off")
    handles = [mpatches.Patch(color=p.color, label=p.label) for p in PHASES]
    leg_ax.legend(handles=handles[::-1], loc="center", title="Phase (in stacking order)",
                  fontsize=9.5, title_fontsize=9.5, frameon=True)
    for ax in flat[len(panels) + 1:]:
        ax.axis("off")

    _add_note(fig, note)
    fig.tight_layout(rect=[0, 0.03 if note else 0, 1, 0.96])
    save(fig, out_path)
