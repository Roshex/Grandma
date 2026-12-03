"""
Checks the runs of a generator batch (gran.py --generate <json> with task "e" or "g+e").

For every dataset folder (the one holding true_mul_tree.tre) and every execution of the
JSON, it reports:
  status    ok / crash / incomplete / missing (see STATUS below), with the error if any
  time      the run's own "Total execution time" (s), from its log
  warnings  the number of warnings the run reported
  distance  between the inferred tree (final_multree.tre) and true_mul_tree.tre, from the
            ReticulateTree measures - every one except the graph edit distance:
              mu      normalized mu-distance of the two networks
              inner   reticulation-leaf Jaccard distance   ("inner rets": what each reticulation contains)
              sister  reticulation-sister Jaccard distance ("sister rets": where each one attaches)
            combined as a weighted mean (--weights, default equal). A measure that cannot be
            computed for a pair (mu outside its network class) is left out of that pair's mean.

STATUS
  ok          the log reached its end report (or "--norun SET"), or, without a log, the run
              left a final tree
  crash       the log has a FATAL EXCEPTION / traceback, or the generator logged a non-zero
              exit for it (a failure before any log was written, e.g. a bad argument)
  incomplete  a log without an end report: killed, timed out, or still running
  missing     no output folder at all

Usage (from the repository root, or anywhere with --repo):
  python scripts/check_generated.py <generator -o folder> --config to_generate.json
  python scripts/check_generated.py out/ --config to_generate.json --weights 2 1 1 --csv out/check.csv

Without --config, the datasets are the subfolders holding true_mul_tree.tre and the
executions are their out3_* folders.
"""
import argparse
import math
import re
import shlex
import sys
from pathlib import Path

import pandas as pd
from ete3 import Tree

TREE_MODES_WITHOUT_OUTPUT = ("--norun", "label-sp", "count-mts", "build-mts", "check-nums", "repair")


def exec_dir_name(exec_args: str, prefix: str) -> str:
    """The folder name the generator gives an execution (DatasetGenerator.run)."""
    parts = shlex.split(exec_args) if exec_args else []
    return f"{prefix}{'_'.join(p.strip('-') for p in parts)}" if parts else f"{prefix}default"


def pure_newick(path: Path) -> str:
    """The tree with species labels only: copy tags ('|1.1', '*') and internal names dropped."""
    t = Tree(path.read_text().strip(), format=1)
    for leaf in t.iter_leaves():
        leaf.name = leaf.name.split('|', 1)[0].replace('*', '')
    return t.write(format=9)


def main_log(run_dir: Path):
    """The run's main log: grandma.log, else the first top-level .log that is not a benchmark file."""
    if (run_dir / "grandma.log").exists():
        return run_dir / "grandma.log"
    logs = sorted(p for p in run_dir.glob("*.log") if "benchmark" not in p.name)
    return logs[0] if logs else None


def generator_failures(root: Path) -> dict:
    """(dataset, execution args) -> exit code, from the generator's own log(s) in the root folder."""
    out = {}
    pat = re.compile(r"Failed to run on (\S+) with args '([^']*)'\. Error code: (-?\d+)")
    for log in root.glob("*.log"):
        for m in pat.finditer(log.read_text(errors="replace")):
            out[(m.group(1), m.group(2))] = int(m.group(3))
    return out


def read_status(run_dir: Path, gen_fail):
    """(status, runtime seconds or None, warnings or None, error text)."""
    if not run_dir.exists():
        if gen_fail is not None:
            return "crash", None, None, f"exit code {gen_fail} before any output"
        return "missing", None, None, ""
    log = main_log(run_dir)
    if log is None:
        if gen_fail is not None:
            return "crash", None, None, f"exit code {gen_fail} (no log)"
        if (run_dir / "final_multree.tre").exists():
            return "ok", None, None, "no log"
        return "incomplete", None, None, "no log, no final tree"

    text = log.read_text(errors="replace")
    times = re.findall(r"Total execution time:\s+([\d.]+) seconds", text)
    runtime = float(times[-1]) if times else None
    warns = re.findall(r"finished with (\d+) WARNINGS", text)
    n_warn = int(warns[-1]) if warns else 0
    if "FATAL EXCEPTION" in text or "Traceback (most recent call last)" in text:
        errs = re.findall(r"\b(\w+(?:Error|Exception)\b[^\n]*)", text)
        return "crash", runtime, n_warn, (errs[-1].strip() if errs else "fatal exception")[:160]
    if gen_fail is not None:
        return "crash", runtime, n_warn, f"exit code {gen_fail}"
    if "--norun SET" in text:
        return "ok", runtime, n_warn, "norun"
    if times:
        return "ok", runtime, n_warn, ""
    return "incomplete", None, n_warn, "log has no end report"


def compare(true_nw: str, inferred_path: Path, weights, compare_mod, RT):
    """mu, inner, sister distances and their weighted mean (NaN where not computable)."""
    res = {"true_rets": math.nan, "inferred_rets": math.nan,
           "mu": math.nan, "inner": math.nan, "sister": math.nan, "distance": math.nan, "note": ""}
    try:
        a = RT(true_nw, is_multree=True)
        b = RT(pure_newick(inferred_path), is_multree=True)
        la, lb = a.get_reticulation_leaves(), b.get_reticulation_leaves()
        # the same calls, and the same matching, as compare_reticulations.pairwise_compare
        match = compare_mod.run_hungarian_on_groups(la.values(), lb.values())
        res["inner"] = float(compare_mod.match_and_compare(la, lb, precomputed_match=match)["dist"])
        res["sister"] = float(compare_mod.match_and_compare(la, lb, a.get_reticulation_sisters(),
                                                            b.get_reticulation_sisters(), match)["dist"])
        res["true_rets"], res["inferred_rets"] = a.get_reticulation_count(), b.get_reticulation_count()
    except Exception as e:                       # one bad pair must not stop the table
        res["note"] = f"comparison failed: {type(e).__name__}: {e}"[:160]
        return res
    try:
        res["mu"] = float(a.get_mu_distance(b, normalize=True))
    except ImportError:
        res["note"] = "mu needs phylonetwork (pip install phylonetwork==2.2.2): left out of the mean"
    except ValueError as e:                      # outside the class the mu-distance is defined on
        res["note"] = f"mu not computable ({str(e).split('.')[0][:80]}): left out of the mean"
    parts = [(w, res[k]) for w, k in zip(weights, ("mu", "inner", "sister")) if not math.isnan(res[k])]
    if parts and sum(w for w, _ in parts) > 0:
        res["distance"] = sum(w * d for w, d in parts) / sum(w for w, _ in parts)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="the generator's output folder (-o)")
    ap.add_argument("--config", type=Path, help="the generator JSON (datasets and executions)")
    ap.add_argument("--weights", type=float, nargs=3, default=[1.0, 1.0, 1.0], metavar=("MU", "INNER", "SISTER"),
                    help="weights of mu, inner rets and sister rets in the combined distance (default 1 1 1)")
    ap.add_argument("--prefix", default="out3_", help="prefix of the execution folders (default out3_)")
    ap.add_argument("--csv", type=Path, help="write every row here (default <root>/generated_check.csv)")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent,
                    help="GRANDMA repository (for Reticulate_Tree); default: this script's repository")
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    sys.path.insert(0, str(args.repo / "Reticulate_Tree"))     # compare_reticulations imports it flat
    import compare_reticulations as compare_mod
    from reticulate_tree import ReticulateTree as RT

    root = args.root
    if args.config:
        import json
        cfg = json.loads(args.config.read_text())
        datasets = list(cfg.get("datasets", {}))
        executions = cfg.get("executions", [""])
    else:
        datasets = sorted(p.parent.name for p in root.glob("*/true_mul_tree.tre"))
        names = sorted({d.name for ds in datasets for d in (root / ds).glob(f"{args.prefix}*") if d.is_dir()})
        executions = [None] * len(names)            # folder names only
        exec_names = names
    gen_fail = generator_failures(root)

    rows = []
    for ds in datasets:
        true_path = root / ds / "true_mul_tree.tre"
        true_nw = pure_newick(true_path) if true_path.exists() else None
        for k, ex in enumerate(executions):
            name = exec_dir_name(ex, args.prefix) if ex is not None else exec_names[k]
            label = ex if ex is not None else name[len(args.prefix):]
            run_dir = root / ds / name
            status, runtime, n_warn, err = read_status(run_dir, gen_fail.get((ds, ex)) if ex is not None else None)
            row = {"dataset": ds, "execution": label or "(default)", "status": status, "time_s": runtime,
                   "warnings": n_warn, "error": err}
            final = run_dir / "final_multree.tre"
            if status == "ok" and final.exists() and true_nw is not None:
                row.update(compare(true_nw, final, args.weights, compare_mod, RT))
            elif status == "ok" and not any(m in (label or "") for m in TREE_MODES_WITHOUT_OUTPUT):
                row["note"] = "no final tree"
            rows.append(row)

    df = pd.DataFrame(rows)
    for col in ("true_rets", "inferred_rets", "mu", "inner", "sister", "distance", "note"):
        if col not in df:
            df[col] = math.nan if col != "note" else ""
    df["note"] = df["note"].fillna("")
    out_csv = args.csv or root / "generated_check.csv"
    df.to_csv(out_csv, index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    w = args.weights
    order = list(dict.fromkeys(df["execution"]))

    # 1. One line per execution
    g = df.groupby("execution", sort=False)
    summary = pd.DataFrame({
        "runs": g.size(),
        "ok": g["status"].apply(lambda s: (s == "ok").sum()),
        "crash": g["status"].apply(lambda s: (s == "crash").sum()),
        "incompl.": g["status"].apply(lambda s: (s == "incomplete").sum()),
        "missing": g["status"].apply(lambda s: (s == "missing").sum()),
        "time mean (s)": g["time_s"].mean().round(2),
        "time max (s)": g["time_s"].max().round(2),
        "warn.": g["warnings"].sum(min_count=1),
        "mu": g["mu"].mean().round(3),
        "inner": g["inner"].mean().round(3),
        "sister": g["sister"].mean().round(3),
        f"distance (w={w[0]:g}/{w[1]:g}/{w[2]:g})": g["distance"].mean().round(3),
        "exact (d=0)": g["distance"].apply(lambda s: f"{(s == 0).sum()}/{s.notna().sum()}" if s.notna().any() else ""),
    }).loc[order]
    print(f"\n=== Per execution ({len(datasets)} datasets; distances are means over the datasets with a tree) ===")
    print(summary.to_string())
    if ((df["status"] == "ok") & df["time_s"].isna() & (df["error"] != "norun")).any():
        print("(time comes from each run's own log: none for --nolog runs)")

    # 2. Distance per dataset and execution
    has_tree = df[df["distance"].notna()]
    if not has_tree.empty:
        # executions as rows (their labels are long), datasets as columns
        piv = has_tree.pivot_table(index="execution", columns="dataset", values="distance", aggfunc="first")
        piv = piv.loc[[c for c in order if c in piv.index], [d for d in datasets if d in piv.columns]]
        print("\n=== Combined distance to the true MUL-tree (0 = identical by these measures) ===")
        print(piv.round(3).to_string(na_rep="-"))

        piv_t = df.pivot_table(index="execution", columns="dataset", values="time_s", aggfunc="first")
        piv_t = piv_t.loc[[c for c in order if c in piv_t.index], [d for d in datasets if d in piv_t.columns]]
        print("\n=== Run time (s) ===")
        print(piv_t.round(2).to_string(na_rep="-"))

    # 3. Everything that is not a clean ok
    bad = df[(df["status"] != "ok") | (df["note"] != "")]
    if not bad.empty:
        print("\n=== Not ok, or with a note ===")
        print(bad[["dataset", "execution", "status", "error", "note"]].to_string(index=False))
    print(f"\nAll rows: {out_csv}")


if __name__ == "__main__":
    main()
