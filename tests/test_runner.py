"""scripts/runner.py: a small experiment run locally, its report, and a SLURM script (not submitted)."""
import csv
import json
import sys

from conftest import EXAMPLE, REPO, run

RUNNER = REPO / "scripts" / "runner.py"


def test_run_report_and_sbatch(tmp_path):
    common = ["--name", "t", "--data", str(EXAMPLE / "n*"), "--config", "single=-m single",
              "--config", "split=-m split", "--runs-dir", str(tmp_path / "runs")]
    out = run([sys.executable, RUNNER, "run", *common, "-j", "2", "--csv", tmp_path / "t.csv",
               "--pair", "single", "split"]).stdout
    assert "4 to run" in out and "Status: ok 4." in out, out
    rows = list(csv.DictReader(open(tmp_path / "t.csv")))
    assert {(r["dataset"], r["config"]) for r in rows} == {(d, c) for d in ("none", "notw") for c in ("single", "split")}
    assert all(r["status"] == "ok" for r in rows)
    assert all(float(r["distance"]) == 0 for r in rows if r["dataset"] == "notw" and r["config"] == "split")
    rec = json.loads((tmp_path / "runs" / "t" / "notw" / "split" / "runner.json").read_text())
    assert rec["returncode"] == 0 and rec["command"][-2:] == ["-p", "1"]

    # finished jobs are skipped; a changed configuration is run again
    out = run([sys.executable, RUNNER, "run", *common, "--no-report"]).stdout
    assert "0 to run" in out, out
    changed = [a if a != "split=-m split" else "split=-m split -w 2 1" for a in common]
    out = run([sys.executable, RUNNER, "run", *changed, "--dry-run"]).stdout
    assert "2 to run" in out and "-w 2 1" in out, out

    # report on its own, and a SLURM array script for the jobs that are not done
    run([sys.executable, RUNNER, "report", tmp_path / "runs" / "t", "--csv", tmp_path / "t2.csv"])
    out = run([sys.executable, RUNNER, "sbatch", *changed, "--dry-run", "--partition", "p1", "--time", "1:00:00",
               "--cpus", "4"]).stdout
    script = next((tmp_path / "runs" / "t" / "slurm").glob("*.sbatch")).read_text()
    assert "#SBATCH --array=0-1" in script and "#SBATCH --partition=p1" in script
    assert "#SBATCH --cpus-per-task=4" in script and " task " in script


def test_report_on_a_generator_batch(tmp_path):
    """A generator layout (no runner.json: no wall time or memory) - all-empty numeric columns."""
    import shutil
    ds = tmp_path / "gen" / "notw"
    run_dir = ds / "out3_m_single"
    run_dir.mkdir(parents=True)
    for f in ("species_tree.tre", "gene_trees.tre", "true_mul_tree.tre"):
        shutil.copy(EXAMPLE / "notw" / f, ds / f)
    shutil.copy(EXAMPLE / "notw" / "true_mul_tree.tre", run_dir / "final_multree.tre")
    (run_dir / "grandma.log").write_text("# The program was called as:          gran.py -m single\n"
                                         "# Total execution time:            1.5 seconds.\n")
    out = run([sys.executable, RUNNER, "report", tmp_path / "gen", "--csv", tmp_path / "g.csv"]).stdout
    assert "Status: ok 1." in out, out
    row = next(csv.DictReader(open(tmp_path / "g.csv")))
    assert row["config"] == "m_single" and float(row["time_s"]) == 1.5 and float(row["distance"]) == 0


def test_dataset_group_prefix_and_args(tmp_path):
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
    out = run([sys.executable, RUNNER, "run", str(toml_path), "--dry-run"]).stdout
    assert "4 jobs (4 selected, 4 to run)" in out, out
    man = json.loads((tmp_path / "runs" / "regdemo" / "manifest.json").read_text(encoding="utf-8"))
    by_id = {j["id"]: j["args"] for j in man["jobs"]}
    assert set(by_id) == {"r1__notw/mswdp", "r1__notw/pw", "r5b__notw/mswdp", "r5b__notw/pw"}
    assert by_id["r1__notw/mswdp"][-2:] == ["-n", "1"]
    assert by_id["r5b__notw/mswdp"][-2:] == ["-n", "-4"]
    assert by_id["r5b__notw/pw"][-2:] == ["-n", "-4"]


def test_post_run_report_script(tmp_path):
    """[report] script/args in TOML (and CLI --report-script / --report-args) run right after jobs finish."""
    import subprocess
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

    # 1. --dry-run shows the resolved post-run report command (auto-filling --runs & --toml)
    dry = run([sys.executable, RUNNER, "run", str(toml_path), "--dry-run"]).stdout
    assert "Report script:" in dry and "--runs" in dry and "--toml" in dry and "--strict" in dry, dry

    # 2. Real run executes jobs AND launches TOML [report].script automatically
    res = run([sys.executable, RUNNER, "run", str(toml_path), "--csv", str(tmp_path / "r.csv")]).stdout
    assert "Running report script" in res, res
    got = json.loads(out_marker.read_text(encoding="utf-8"))
    assert got["runs"] == str((tmp_path / "runs" / "rep_test").resolve())
    assert got["toml"] == str(toml_path.resolve())
    assert got["out"].endswith("toml_out") and got["strict"] is True

    # 3. Updating [report].args in the TOML is picked up by `runner.py report exp.toml`
    out_marker.unlink()
    toml_path.write_text(toml_path.read_text(encoding="utf-8").replace("toml_out", "toml_out_v2"), encoding="utf-8")
    run([sys.executable, RUNNER, "report", str(toml_path), "--csv", str(tmp_path / "r_rep.csv")])
    got_rep = json.loads(out_marker.read_text(encoding="utf-8"))
    assert got_rep["out"].endswith("toml_out_v2") and got_rep["strict"] is True

    # 4. CLI --report-script / --report-args (space-separated leading-dash string) overrides TOML
    out_marker.unlink()
    cli_out = (tmp_path / "cli_out").as_posix()
    run([sys.executable, RUNNER, "run", str(toml_path),
         "--report-script", str(fake_script),
         "--report-args", f"--out {cli_out} --strict",
         "--csv", str(tmp_path / "r2.csv")])
    got2 = json.loads(out_marker.read_text(encoding="utf-8"))
    assert got2["out"] == cli_out and got2["strict"] is True

    # 5. --no-report skips the report script too
    out_marker.unlink()
    run([sys.executable, RUNNER, "run", str(toml_path), "--no-report"])
    assert not out_marker.exists()

    # 6. Non-zero exit code from the report script propagates cleanly
    bad = subprocess.run(
        [sys.executable, str(RUNNER), "report", str(tmp_path / "runs" / "rep_test"),
         "--report-script", str(fake_script),
         "--report-args", f"--out {cli_out} --fail",
         "--csv", str(tmp_path / "r3.csv")],
        capture_output=True, text=True,
    )
    assert bad.returncode != 0 and "exited with code 2" in bad.stderr, bad.stderr


