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
