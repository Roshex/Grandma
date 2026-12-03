"""Shared fixtures of the pytest suite: the example data, and GRANDMA runs on it."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "data" / "example"
TESTS = REPO / "tests"
MODES = ["single", "serial", "split", "mixed-2"]


def env():
    """This repository's code first, whether or not the package is installed."""
    e = dict(os.environ)
    e["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO), e.get("PYTHONPATH", "")) if p)
    e.setdefault("MPLBACKEND", "Agg")
    return e


def run(cmd, cwd=None, timeout=600):
    """Runs a command; fails the test with its output when it exits non-zero."""
    res = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env(), capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        pytest.fail(f"exit code {res.returncode}: {' '.join(map(str, cmd))}\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return res


def grandma(*args, **kw):
    return run([sys.executable, "-m", "grandma", *args], **kw)


def canon_file(path) -> str:
    """Canonical form of a (MUL-)tree with species labels only: copy tags and internal names dropped."""
    from ete3 import Tree
    t = Tree(Path(path).read_text().strip(), format=1)

    def rec(n):
        if n.is_leaf():
            return n.name.split("|", 1)[0].replace("*", "")
        return "(" + ",".join(sorted(rec(c) for c in n.children)) + ")"
    return rec(t)


@pytest.fixture(scope="session")
def example_runs(tmp_path_factory):
    """GRANDMA in each search mode on data/example/notw (one allopolyploidy event). The iterative
    modes share a folder with the species tree copied to st.tre beside them, the layout
    tests/verify_glue.py expects (single mode labels copies GRAMPA's way, with '*', not by glue)."""
    root = tmp_path_factory.mktemp("example_runs")
    ds = EXAMPLE / "notw"
    shutil.copy(ds / "species_tree.tre", root / "st.tre")
    outs = {}
    for mode in MODES:
        out = (tmp_path_factory.mktemp("single_run") if mode == "single" else root) / mode
        grandma("-s", ds / "species_tree.tre", "-g", ds / "gene_trees.tre", "-o", out, "-m", mode, "-v", "0")
        outs[mode] = out
    return outs
