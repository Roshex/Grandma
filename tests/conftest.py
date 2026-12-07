"""Shared fixtures and fast runners for the GRANDMA pytest suite."""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "data" / "example"
TESTS = REPO / "tests"
PROOFS = TESTS / "proofs"
MODES = ["single", "serial", "split", "mixed-2"]

os.environ.setdefault("MPLBACKEND", "Agg")
for _p in (str(REPO), str(PROOFS), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def env():
    """This repository's code first, whether or not the package is installed."""
    e = dict(os.environ)
    e["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO), e.get("PYTHONPATH", "")) if p)
    e.setdefault("MPLBACKEND", "Agg")
    return e


def run(cmd, cwd=None, timeout=600):
    """Run an external command; fail the test with its output when it exits non-zero."""
    res = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env(), capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        pytest.fail(f"exit code {res.returncode}: {' '.join(map(str, cmd))}\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return res


def grandma_cli(*args, check: bool = True, cwd=None, timeout: int = 600):
    """Invoke GRANDMA in a fresh OS subprocess (`python -m grandma ...`).

    Use when testing true CLI startup, exit codes, traceback formatting, or process isolation.
    Prefer `grandma()` for normal end-to-end tests to avoid repeated Python import overhead.
    """
    cmd = [sys.executable, "-m", "grandma", *(str(a) for a in args)]
    res = subprocess.run(cmd, cwd=cwd, env=env(), capture_output=True, text=True, timeout=timeout)
    if check and res.returncode != 0:
        pytest.fail(f"exit code {res.returncode}: {' '.join(cmd)}\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return res


def grandma(*args, check: bool = True, suppress_plots: bool = True):
    """Run `grandma.main.main(argv, return_results=True)` in-process with captured I/O.

    Returns a SimpleNamespace(returncode, stdout, stderr, result) compatible with
    subprocess.CompletedProcess while avoiding ~10s Windows Python startup overhead per call.
    By default suppresses per-task Matplotlib PNG rendering (`suppress_plots=True`); pass
    `suppress_plots=False` in tests that explicitly assert generated PNGs.
    """
    from grandma.flow import PathNavigator
    from grandma.main import main as _grandma_main
    from grandma.reconcile import Reconciler

    argv = [str(a) for a in args]
    out_buf, err_buf = io.StringIO(), io.StringIO()
    orig_hook = sys.excepthook
    saved_plots = []
    if suppress_plots:
        noop = lambda *a, **kw: None
        for cls, attr in (
            (Reconciler, "plot_score_distribution"),
            (PathNavigator, "plot_multiverse_evolution"),
            (PathNavigator, "plot_multiverse_rankings"),
        ):
            saved_plots.append((cls, attr, getattr(cls, attr)))
            setattr(cls, attr, noop)
    rc = 0
    result = None
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            result = _grandma_main(argv, return_results=True)
    except SystemExit as exc:
        code = exc.code
        rc = code if isinstance(code, int) else (1 if code else 0)
    except Exception:
        if check:
            raise
        traceback.print_exc(file=err_buf)
        rc = 1
    finally:
        sys.excepthook = orig_hook
        for cls, attr, orig in saved_plots:
            setattr(cls, attr, orig)

    stdout, stderr = out_buf.getvalue(), err_buf.getvalue()
    if check and rc != 0:
        pytest.fail(f"exit code {rc}: grandma {' '.join(argv)}\n{stdout[-3000:]}\n{stderr[-3000:]}")
    return SimpleNamespace(returncode=rc, stdout=stdout, stderr=stderr, result=result)


def canon_file(path) -> str:
    """Canonical form of a (MUL-)tree with species labels only: copy tags and internal names dropped."""
    from ete3 import Tree
    t = Tree(Path(path).read_text(encoding="utf-8").strip(), format=1)

    def rec(n):
        if n.is_leaf():
            return n.name.split("|", 1)[0].replace("*", "")
        return "(" + ",".join(sorted(rec(c) for c in n.children)) + ")"
    return rec(t)


def scores_dict(out_dir: Path) -> dict[str, float]:
    """Read `{candidate_id: total_score}` from `grandma-scores.txt`."""
    out: dict[str, float] = {}
    for line in (Path(out_dir) / "grandma-scores.txt").read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 4 and parts[0].strip().isdigit():
            out[parts[0]] = float(parts[3])
    return out


@pytest.fixture(scope="session")
def example_runs(tmp_path_factory):
    """GRANDMA in each search mode on data/example/notw (one allopolyploidy event).

    The iterative modes share a folder with the species tree copied to `st.tre` beside them,
    the layout `tests/proofs/verify_glue.py` expects (`single` mode labels copies GRAMPA's
    way with `*`, not by glue).
    """
    root = tmp_path_factory.mktemp("example_runs")
    ds = EXAMPLE / "notw"
    shutil.copy(ds / "species_tree.tre", root / "st.tre")
    outs = {}
    for mode in MODES:
        out = (tmp_path_factory.mktemp("single_run") if mode == "single" else root) / mode
        grandma("-s", ds / "species_tree.tre", "-g", ds / "gene_trees.tre", "-o", out, "-m", mode, "-v", "0")
        outs[mode] = out
    return outs
