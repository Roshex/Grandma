"""Auxiliary tooling: dataset generator, `scripts/runner.py`, and benchmark report scripts."""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from conftest import EXAMPLE, REPO, grandma
from grandma.config import GlobalContext
from grandma.flow import FlowManager
from grandma.generator import DatasetGenerator, exec_dir_name, run_finished
from grandma.logger import GranLogger
import runner as runner_mod


def _call_runner(*args, check: bool = True):
    """Run `scripts/runner.py:main(argv)` in-process with captured stdout/stderr."""
    argv = [str(a) for a in args]
    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc = 0
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            runner_mod.main(argv)
    except SystemExit as exc:
        code = exc.code
        if isinstance(code, int):
            rc = code
        elif code:
            err_buf.write(str(code) + "\n")
            rc = 1
    stdout, stderr = out_buf.getvalue(), err_buf.getvalue()
    if check and rc != 0:
        pytest.fail(f"runner exited with {rc}: {' '.join(argv)}\n{stdout[-2000:]}\n{stderr[-2000:]}")
    return SimpleNamespace(returncode=rc, stdout=stdout, stderr=stderr)


# ================================================================================================
# Dataset generator (`--generate`) & flow plotting
# ================================================================================================

def test_generator(tmp_path):
    """--generate: simulate a dataset (task g) and run GRANDMA on it (task e)."""
    cfg = tmp_path / "gen.json"
    cfg.write_text(json.dumps({
        "task": "g+e", "executions": ["-m single"], "n": 5,
        "rates": {"h_err": 0.2, "dup_err": 0.005, "loss_err": 0.01},
        "datasets": {"one": [["<2>", "b"]]},
    }))
    out = tmp_path / "gen"
    grandma("-s", EXAMPLE / "none" / "species_tree.tre", "--generate", cfg, "-o", out, "-v", "0")
    ds = out / "one"
    for f in ("species_tree.tre", "gene_trees.tre", "true_mul_tree.tre"):
        assert (ds / f).is_file(), f
    assert len((ds / "gene_trees.tre").read_text().split()) == 5
    assert (ds / "out3_m_single" / "final_multree.tre").is_file()


def test_generator_continues_a_batch(tmp_path):
    """task 'e' with 'skip_finished': finished executions are skipped, missing ones are run."""
    plan = {"n": 5, "rates": {"h_err": 0.2, "dup_err": 0.005, "loss_err": 0.01}, "datasets": {"one": [["<2>", "b"]]}}
    out = tmp_path / "gen"
    cfg = tmp_path / "gen.json"
    cfg.write_text(json.dumps({**plan, "task": "g+e", "executions": ["-m single"]}))
    grandma("-s", EXAMPLE / "none" / "species_tree.tre", "--generate", cfg, "-o", out, "-v", "0")
    done = out / "one" / "out3_m_single" / "grandma.log"
    before = done.stat().st_mtime_ns
    cfg.write_text(json.dumps({**plan, "task": "e", "skip_finished": True, "executions": ["-m single", "-m st-only"]}))
    grandma("-s", EXAMPLE / "none" / "species_tree.tre", "--generate", cfg, "-o", out, "-v", "0")
    assert done.stat().st_mtime_ns == before
    assert (out / "one" / "out3_m_st-only" / "final_multree.tre").is_file()


def test_generator_is_reproducible(tmp_path):
    """Generated datasets depend on --seed and the dataset's name only."""
    plan = {
        "task": "g", "n": 6, "rates": {"h_err": 0.2, "dup_err": 0.05, "loss_err": 0.05},
        "datasets": {"one": [["<2>", "b"]], "two": [["<2>", "b"]]},
    }
    cfg = tmp_path / "gen.json"
    cfg.write_text(json.dumps(plan))
    st = EXAMPLE / "none" / "species_tree.tre"
    for out, seed in (("a", "42"), ("b", "42"), ("c", "7")):
        grandma("-s", st, "--generate", cfg, "-o", tmp_path / out, "--seed", seed, "-v", "0")
    gt = lambda out, ds: (tmp_path / out / ds / "gene_trees.tre").read_text()
    assert gt("a", "one") == gt("b", "one") and gt("a", "two") == gt("b", "two")
    assert gt("a", "one") != gt("c", "one")


def test_generator_folder_names():
    assert exec_dir_name("-m full --nesting r") == "out3_m_full_nesting_r"
    assert exec_dir_name("") == "out3_default"
    assert exec_dir_name("-m full -x data/gen_test/ploidies.txt") == "out3_m_full_x_data-gen_test-ploidies.txt"


def test_run_finished(tmp_path):
    """A run is finished at its final tree (or at the end report of a no-tree mode);
    per-task 'Total execution time' lines of an interrupted iterative run do not count."""
    head = "# The program was called as:          gran.py -s st.tre -g gt.tre -o out {}\n# Total execution time: 1.0 seconds.\n"
    cases = {"serial_cut": ("-m full", False), "check": ("-m check-nums", True), "crash": ("-m single", False)}
    for name, (args, expected) in cases.items():
        d = tmp_path / name
        d.mkdir()
        text = head.format(args) + ("# ERROR: FATAL EXCEPTION:\n" if name == "crash" else "")
        (d / "grandma.log").write_text(text)
        assert run_finished(d) is expected, name
    (tmp_path / "serial_cut" / "final_multree.tre").write_text("((a,b),c);\n")
    assert run_finished(tmp_path / "serial_cut")
    assert not run_finished(tmp_path / "missing")


def test_equal_spacing_generator_and_mixed_plot_metrics(tmp_path):
    """_equal_spacing returns items (not indices), DatasetGenerator handles unknown h2 cleanly,
    and plot_metrics renders mixed mode cleanly."""
    ctx = GlobalContext(root_dir=tmp_path, debug=True, seed=0, sample=5, verbosity=0, nolog=True)
    fm = FlowManager(ctx, "full", GranLogger.dummy())
    assert fm.sample(["gt_10", "gt_20"]) == ["gt_10", "gt_20"]

    st_f = tmp_path / "st.tre"
    st_f.write_text("((a,b),c);\n")
    cfg_f = tmp_path / "gen.json"
    cfg_f.write_text('{"task": "g", "n": 2, "datasets": {"bad_h2": [["a", "NONEXISTENT_NODE"]]}}')

    class _GenArgs:
        spec_input = str(st_f)
        generate = str(cfg_f)
        seed = 42

    DatasetGenerator(_GenArgs(), tmp_path / "gen", GranLogger.dummy()).run()
    assert (tmp_path / "gen" / "bad_h2" / "gt.tre").is_file() or any((tmp_path / "gen" / "bad_h2").iterdir())

    ctx_m = GlobalContext(root_dir=tmp_path / "mix", mixed_switch=1, verbosity=0, plot=True, nolog=True)
    (tmp_path / "mix").mkdir()
    fm_m = FlowManager(ctx_m, "mixed", GranLogger.dummy())
    fm_m.best_history = {
        (0, 0): {"score": 10.0, "in_score": 15.0, "h_leaves": ["a"], "h_locs": ["b", "a"],
                 "mt_tree": "((a,a*),(b,c));", "in_tree": "((a,b),c);"},
        (1, 0): {"score": 4.0, "in_score": 6.0, "h_leaves": ["a"], "h_locs": ["b", "a"],
                 "mt_tree": "((a,a*),b);", "in_tree": "(a,b);"},
        (1, 1): {"score": 3.0, "in_score": 4.0, "h_leaves": ["c"], "h_locs": ["b", "c"],
                 "mt_tree": "((c,c*),b);", "in_tree": "(c,b);"},
    }
    fm_m.plot_metrics()
    assert (tmp_path / "mix" / "metrics_plot.png").is_file()


# ================================================================================================
# Experiment runner (`scripts/runner.py`)
# ================================================================================================

def test_runner_run_report_and_sbatch(tmp_path):
    """scripts/runner.py: parallel local run, skip-finished, config change detection, report CSV,
    and SLURM array dry-run."""
    common = ["--name", "t", "--data", str(EXAMPLE / "notw"), "--config", "single=-m single",
              "--config", "split=-m split", "--runs-dir", str(tmp_path / "runs")]
    out = _call_runner("run", *common, "-j", "2", "--csv", tmp_path / "t.csv", "--pair", "single", "split").stdout
    assert "2 to run" in out and "Status: ok 2." in out, out
    with open(tmp_path / "t.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert {(r["dataset"], r["config"]) for r in rows} == {("notw", "single"), ("notw", "split")}
    assert all(r["status"] == "ok" for r in rows)
    assert all(float(r["distance"]) == 0 for r in rows if r["config"] == "split")
    rec = json.loads((tmp_path / "runs" / "t" / "notw" / "split" / "runner.json").read_text())
    assert rec["returncode"] == 0 and rec["command"][-2:] == ["-p", "1"]

    out = _call_runner("run", *common, "--no-report").stdout
    assert "0 to run" in out, out
    changed = [a if a != "split=-m split" else "split=-m split -w 2 1" for a in common]
    out = _call_runner("run", *changed, "--dry-run").stdout
    assert "1 to run" in out and "-w 2 1" in out, out

    _call_runner("report", tmp_path / "runs" / "t", "--csv", tmp_path / "t2.csv")
    _call_runner("sbatch", *changed, "--dry-run", "--partition", "p1", "--time", "1:00:00", "--cpus", "4")
    script = next((tmp_path / "runs" / "t" / "slurm").glob("*.sbatch")).read_text()
    assert "#SBATCH --array=0-0" in script and "#SBATCH --partition=p1" in script
    assert "#SBATCH --cpus-per-task=4" in script and " task " in script


def test_runner_report_on_a_generator_batch(tmp_path):
    """A generator layout (no runner.json) reports cleanly with distance and log time."""
    ds = tmp_path / "gen" / "notw"
    run_dir = ds / "out3_m_single"
    run_dir.mkdir(parents=True)
    for f in ("species_tree.tre", "gene_trees.tre", "true_mul_tree.tre"):
        shutil.copy(EXAMPLE / "notw" / f, ds / f)
    shutil.copy(EXAMPLE / "notw" / "true_mul_tree.tre", run_dir / "final_multree.tre")
    (run_dir / "grandma.log").write_text(
        "# The program was called as:          gran.py -m single\n"
        "# Total execution time:            1.5 seconds.\n"
    )
    out = _call_runner("report", tmp_path / "gen", "--csv", tmp_path / "g.csv").stdout
    assert "Status: ok 1." in out, out
    with open(tmp_path / "g.csv") as fh:
        row = next(csv.DictReader(fh))
    assert row["config"] == "m_single" and float(row["time_s"]) == 1.5 and float(row["distance"]) == 0


def test_runner_dataset_group_prefix_and_args(tmp_path):
    """[[datasets]] supports per-group `prefix` and `args` without unwanted cross-products."""
    ds_path = (EXAMPLE / "notw").as_posix()
    toml_path = tmp_path / "regime_demo.toml"
    toml_path.write_text(
        f'name = "regdemo"\n'
        f'runs_dir = "{(tmp_path / "runs").as_posix()}"\n'
        f'common = "-m single -v 0"\n\n'
        f'[[datasets]]\n'
        f'prefix = "r1__"\n'
        f'args = "-n 1"\n'
        f'paths = ["{ds_path}"]\n\n'
        f'[[datasets]]\n'
        f'prefix = "r5b__"\n'
        f'args = "-n -4"\n'
        f'paths = ["{ds_path}"]\n\n'
        f'[configs]\n'
        f'mswdp = "-e mswdp"\n'
        f'pw = "-e pw"\n',
        encoding="utf-8",
    )
    out = _call_runner("run", str(toml_path), "--dry-run").stdout
    assert "4 jobs (4 selected, 4 to run)" in out, out
    man = json.loads((tmp_path / "runs" / "regdemo" / "manifest.json").read_text(encoding="utf-8"))
    by_id = {j["id"]: j["args"] for j in man["jobs"]}
    assert set(by_id) == {"r1__notw/mswdp", "r1__notw/pw", "r5b__notw/mswdp", "r5b__notw/pw"}
    assert by_id["r1__notw/mswdp"][-2:] == ["-n", "1"]
    assert by_id["r5b__notw/mswdp"][-2:] == ["-n", "-4"]
    assert by_id["r5b__notw/pw"][-2:] == ["-n", "-4"]


def test_runner_post_run_report_script(tmp_path):
    """[report] script/args in TOML and CLI --report-script/--report-args run right after jobs finish."""
    ds_path = (EXAMPLE / "notw").as_posix()
    out_marker = tmp_path / "captured.json"
    fake_script = tmp_path / "fake_report.py"
    fake_script.write_text(
        "import argparse, json, sys\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--runs', required=True)\n"
        "ap.add_argument('--toml', default='')\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--strict', action='store_true')\n"
        "ap.add_argument('--fail', action='store_true')\n"
        "a = ap.parse_args()\n"
        f"open({str(out_marker)!r}, 'w').write(json.dumps(vars(a)))\n"
        "sys.exit(2 if a.fail else 0)\n",
        encoding="utf-8",
    )
    toml_path = tmp_path / "exp.toml"
    toml_path.write_text(
        f'name = "rep_test"\n'
        f'runs_dir = "{(tmp_path / "runs").as_posix()}"\n'
        f'common = "-m single -v 0"\n'
        f'datasets = ["{ds_path}"]\n\n'
        f'[configs]\n'
        f'mswdp = "-e mswdp"\n\n'
        f'[report]\n'
        f'script = "{fake_script.as_posix()}"\n'
        f'args = "--out {{runs}}/toml_out --strict"\n',
        encoding="utf-8",
    )

    dry = _call_runner("run", str(toml_path), "--dry-run").stdout
    assert "Report script:" in dry and "--runs" in dry and "--toml" in dry and "--strict" in dry, dry

    res = _call_runner("run", str(toml_path), "--csv", str(tmp_path / "r.csv")).stdout
    assert "Running report script" in res, res
    got = json.loads(out_marker.read_text(encoding="utf-8"))
    assert got["runs"] == str((tmp_path / "runs" / "rep_test").resolve())
    assert got["toml"] == str(toml_path.resolve())
    assert got["out"].endswith("toml_out") and got["strict"] is True

    out_marker.unlink()
    toml_path.write_text(toml_path.read_text(encoding="utf-8").replace("toml_out", "toml_out_v2"), encoding="utf-8")
    _call_runner("report", str(toml_path), "--csv", str(tmp_path / "r_rep.csv"))
    got_rep = json.loads(out_marker.read_text(encoding="utf-8"))
    assert got_rep["out"].endswith("toml_out_v2") and got_rep["strict"] is True

    out_marker.unlink()
    cli_out = (tmp_path / "cli_out").as_posix()
    _call_runner(
        "run", str(toml_path),
        "--report-script", str(fake_script),
        "--report-args", f"--out {cli_out} --strict",
        "--csv", str(tmp_path / "r2.csv"),
    )
    got2 = json.loads(out_marker.read_text(encoding="utf-8"))
    assert got2["out"] == cli_out and got2["strict"] is True

    out_marker.unlink()
    _call_runner("run", str(toml_path), "--no-report")
    assert not out_marker.exists()

    bad = _call_runner(
        "report", str(tmp_path / "runs" / "rep_test"),
        "--report-script", str(fake_script),
        "--report-args", f"--out {cli_out} --fail",
        "--csv", str(tmp_path / "r3.csv"),
        check=False,
    )
    assert bad.returncode != 0 and "exited with code 2" in bad.stderr, bad.stderr


def test_runner_windows_liveness_and_peak_rss():
    """runner.still_alive detects exited local processes and _win_peak_rss_mb reports peak memory on Windows."""
    p = subprocess.Popen([sys.executable, "-c", "x = bytearray(8_000_000)"])
    assert p.wait() == 0
    assert runner_mod.still_alive({"pid": p.pid, "host": socket.gethostname(), "status": "running"}) is False
    assert runner_mod.still_alive({"pid": os.getpid(), "host": socket.gethostname(), "status": "running"}) is True
    if os.name == "nt":
        rss = runner_mod._win_peak_rss_mb(p)
        assert rss is not None and rss > 5.0


def test_runner_inline_generate_and_ploidies(tmp_path):
    """[generate] runs step 1 inside runner (both inline and config=JSON) and resolves `ploidies`/`{ploidies}`
    relative to the TOML directory regardless of CWD."""
    exp_dir = tmp_path / "exp_bundle"
    exp_dir.mkdir()
    (exp_dir / "spectree.tre").write_text("(((a,(x,(y,z)<1>)<2>)<3>,b)<4>,((c,w)<5>,d)<6>)<7>;\n", encoding="utf-8")
    (exp_dir / "ploidies.txt").write_text("x 1\n", encoding="utf-8")
    runs_dir = tmp_path / "runs"

    # 1. Inline [generate] + bare `ploidies = "ploidies.txt"` next to the TOML
    toml_path = exp_dir / "gen_exp.toml"
    toml_path.write_text(
        f'name = "gen_inline"\n'
        f'runs_dir = "{runs_dir.as_posix()}"\n'
        f'procs = 1\n'
        f'ploidies = "ploidies.txt"\n'
        f'common = "-v 0"\n\n'
        f'[generate]\n'
        f'species_tree = "spectree.tre"\n'
        f'seed = 7\n'
        f'n = 6\n'
        f'rates = {{ h_err = 0.0, dup_err = 0.0, loss_err = 0.0 }}\n\n'
        f'[generate.datasets]\n'
        f'none = []\n'
        f'notw = [["<2>", "b"]]\n\n'
        f'[configs]\n'
        f'single = "-m single"\n'
        f'full_pl = "-m full --nesting i -x {{ploidies}}"\n',
        encoding="utf-8",
    )

    # Dry-run must NOT create generated datasets, yet must resolve all jobs and {ploidies}
    dry = _call_runner("run", str(toml_path), "--dry-run").stdout
    assert "Generate (dry-run): 2/2 dataset(s)" in dry, dry
    assert "4 jobs (4 selected, 4 to run)" in dry, dry
    assert not (runs_dir / "gen_inline" / "_generated").exists()
    man_dry = json.loads((runs_dir / "gen_inline" / "manifest.json").read_text(encoding="utf-8"))
    pl_job = next(j for j in man_dry["jobs"] if j["config"] == "full_pl")
    x_idx = pl_job["args"].index("-x")
    assert Path(pl_job["args"][x_idx + 1]).resolve() == (exp_dir / "ploidies.txt").resolve()

    # Real run generates datasets, executes all 4 jobs, and writes distance report
    csv_out = tmp_path / "gen_inline.csv"
    out = _call_runner("run", str(toml_path), "-j", "2", "--csv", str(csv_out)).stdout
    assert "Generating 2/2 dataset(s)" in out, out
    assert (runs_dir / "gen_inline" / "_generated" / "notw" / "true_mul_tree.tre").is_file()
    with open(csv_out, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4 and all(r["status"] == "ok" for r in rows), rows
    notw_single = next(r for r in rows if r["dataset"] == "notw" and r["config"] == "single")
    assert float(notw_single["distance"]) == 0.0
    # ploidies.txt caps `x` at 1, so full_pl must NOT duplicate clade <2>=(x,(y,z))
    pl_tree = (runs_dir / "gen_inline" / "notw" / "full_pl" / "final_multree.tre").read_text(encoding="utf-8")
    assert pl_tree.count("x") == 1, pl_tree

    # Re-run skips BOTH generation and finished jobs
    again = _call_runner("run", str(toml_path), "--no-report").stdout
    assert "Generating " not in again and "0 to run" in again, again

    # 2. `[generate]` pointing at an existing JSON with `"task": "e"` (auto-picks spectree.tre beside JSON)
    json_cfg = exp_dir / "to_generate.json"
    json_cfg.write_text(json.dumps({
        "task": "e", "n": 5, "rates": 0.0,
        "datasets": {"none": [], "notw": [["<2>", "b"]]},
    }), encoding="utf-8")
    toml_json = exp_dir / "from_json.toml"
    toml_json.write_text(
        f'name = "gen_from_json"\n'
        f'runs_dir = "{runs_dir.as_posix()}"\n'
        f'ploidies = "ploidies.txt"\n\n'
        f'[generate]\n'
        f'config = "to_generate.json"\n'
        f'seed = 9\n\n'
        f'[configs]\n'
        f'full_pl = "-m full --nesting i -x {{ploidies}} -v 0"\n',
        encoding="utf-8",
    )
    out2 = _call_runner("run", str(toml_json), "--no-report").stdout
    assert "Generating 2/2 dataset(s)" in out2 and "2 jobs (2 selected, 2 to run)" in out2, out2
    assert (runs_dir / "gen_from_json" / "notw" / "full_pl" / "final_multree.tre").is_file()

    # 3. Missing `ploidies` when `{ploidies}` is referenced fails cleanly
    bad_toml = exp_dir / "bad_pl.toml"
    bad_toml.write_text(
        f'name = "bad_pl"\n'
        f'runs_dir = "{runs_dir.as_posix()}"\n'
        f'datasets = ["{(EXAMPLE / "notw").as_posix()}"]\n\n'
        f'[configs]\n'
        f'c = "-m single -x {{ploidies}}"\n',
        encoding="utf-8",
    )
    bad = _call_runner("run", str(bad_toml), "--dry-run", check=False)
    assert bad.returncode != 0 and "{ploidies}" in (bad.stderr + bad.stdout)


# ================================================================================================
# Benchmark report scripts (`scripts/engine_*_report.py`)
# ================================================================================================

def test_regression_report_micro_bits_ablation():
    """engine_regression_report._compute_micro_bits_ablation tallies +3 wins across all 8 macro families."""
    mod_path = REPO / "scripts" / "engine_regression_report.py"
    spec = importlib.util.spec_from_file_location("engine_regression_report", mod_path)
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)

    tot_rows, rec_rows = {}, {}
    for d_idx in range(5):
        ds = f"ds_{d_idx}"
        tr, rr = {}, {}
        for i in range(32):
            val = {0: 15.0, 1: 12.0, 2: 11.0, 3: 10.0}[i & 3] + 0.1 * d_idx
            tr[f"optim_{i}"] = val
            rr[f"optim_{i}"] = val * 0.5
        tot_rows[ds], rec_rows[ds] = tr, rr
    out = br._compute_micro_bits_ablation(pd.DataFrame.from_dict(tot_rows, orient="index"),
                                          pd.DataFrame.from_dict(rec_rows, orient="index"))
    assert len(out) == 10
    all8 = out[out["macro_family"] == "ALL 8 macro families"].iloc[0]
    assert int(all8["tot_best_3"]) == 40 and int(all8["n_datasets"]) == 40
    assert abs(all8["med_speedup_0_vs_3"] - 1.5) < 0.05


def test_depth_report_cohort_parity_handles_iter0_cap_split(tmp_path, monkeypatch):
    """Depth report groups exact engines by cumulative filtered GTs so depth-0 cap filtering is logged
    as an informational cohort split at depths >= 1 rather than a parity error, while true within-cohort
    mismatches still fail."""
    mod_path = REPO / "scripts" / "engine_depth_report.py"
    spec = importlib.util.spec_from_file_location("engine_depth_report", mod_path)
    edr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(edr)

    def _write_run(runs_root: Path, ds: str, eng: str, depths_spec):
        rdir = runs_root / ds / eng
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "final_multree.tre").write_text("((a,b),c);\n")
        (rdir / "grandma.log").write_text("# Done!\n")
        for d, kept, filt, score in depths_spec:
            odir = rdir / f"{d}.0" / "output"
            odir.mkdir(parents=True, exist_ok=True)
            (odir / "grandma-benchmarks.txt").write_text("Step\tSeconds\nSweeping candidate placements\t1.0\n")
            (odir / "grandma.log").write_text(
                f"# Success: 100 single- & {d * 50} multi-MTs\n"
                f"# Success: {kept} gene trees written\n"
                f"# Success: {filt} gts over cap\n"
                f"# Success: 1 event accepted\n"
                f"# Total execution time: 1.500 seconds.\n"
                f"# Score = {score}\n"
            )

    runs_ok = tmp_path / "runs_ok"
    for eng in ("pw", "sw-dp"):
        _write_run(runs_ok, "mb_250_gts_15_lvs", eng, [(0, 248, 2, 10216.0), (1, 248, 0, 9940.0)])
    for eng in ("dp", "mswdp"):
        _write_run(runs_ok, "mb_250_gts_15_lvs", eng, [(0, 250, 0, 10455.0), (1, 250, 0, 10173.0)])

    # First call exercises full report + plot rendering end-to-end
    out_ok = tmp_path / "out_ok"
    mismatches = edr.generate_depth_report(runs_ok, out_ok)
    assert mismatches == 0
    assert list((out_ok / "plots").glob("*.png")), "Expected depth report to emit PNG plots under plots/"
    md_ok = (out_ok / "depth_verification.md").read_text(encoding="utf-8")
    assert "Cap-Induced Cohort Splits (Informational" in md_ok
    assert "cum_filt=0" in md_ok and "cum_filt=2" in md_ok and "MISMATCH" not in md_ok

    # Skip redundant PNG rendering on the mismatch / --strict checks
    monkeypatch.setattr(edr, "_make_plots", lambda *a, **kw: None)
    _write_run(runs_ok, "mb_250_gts_15_lvs", "mswdp", [(0, 250, 0, 10455.0), (1, 250, 0, 10170.0)])
    out_bad = tmp_path / "out_bad"
    assert edr.generate_depth_report(runs_ok, out_bad) == 1
    assert edr.main(["--runs", str(runs_ok), "--out", str(out_bad), "--strict"]) == 1
