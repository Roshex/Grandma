"""End-to-end checks of the installed command line and Python API on the example data."""
import json
import sys

import pytest

from conftest import EXAMPLE, MODES, TESTS, canon_file, grandma, run


def test_version():
    import grandma as pkg
    out = grandma("--version").stdout
    assert out.strip() == f"grandma {pkg.__version__}"


@pytest.mark.parametrize("mode", MODES)
def test_mode_finds_the_true_tree(example_runs, mode):
    """Every search mode recovers the one event of data/example/notw."""
    out = example_runs[mode]
    log = (out / "grandma.log").read_text()
    assert "FATAL EXCEPTION" not in log
    assert "Total execution time" in log
    assert canon_file(out / "final_multree.tre") == canon_file(EXAMPLE / "notw" / "true_mul_tree.tre")


def test_final_trees_glue_properties(example_runs):
    """Prop. 6.2 (G1-G3) on the final trees of the iterative modes (tests/verify_glue.py)."""
    root = example_runs["serial"].parent
    res = run([sys.executable, TESTS / "verify_glue.py", root])
    stats = json.loads(res.stdout.splitlines()[0])
    assert sum(v for k, v in stats.items() if k.endswith("_runs")) == len(MODES) - 1
    assert not [k for k in stats if k.endswith("_BAD")], res.stdout


def test_python_api(tmp_path):
    from grandma import main
    ds = EXAMPLE / "notw"
    res = main(["-s", str(ds / "species_tree.tre"), "-g", str(ds / "gene_trees.tre"), "-o", str(tmp_path),
                "-m", "serial", "-v", "0"], return_results=True)
    assert set(res) >= {"final_tree", "history"}
    assert res["final_tree"] is not None
    assert canon_file(tmp_path / "final_multree.tre") == canon_file(ds / "true_mul_tree.tre")


def test_repair_mode(tmp_path):
    ds = EXAMPLE / "notw"
    grandma("-s", ds / "species_tree.tre", "-g", ds / "gene_trees.tre", "-o", tmp_path, "-m", "repair", "-v", "0")
    repaired = [p.name for p in tmp_path.iterdir() if "repaired" in p.name]
    assert len(repaired) == 2, repaired                       # the species tree and the gene trees


def test_mul_tree_input_is_recovered(tmp_path):
    """A MUL-tree as the species tree: its events are recovered, and -m st-only stops there."""
    from ete3 import Tree
    t = Tree((EXAMPLE / "notw" / "true_mul_tree.tre").read_text().strip(), format=1)
    for n in t.traverse():
        n.name = n.name.split("|", 1)[0] if n.is_leaf() else ""
    mul = tmp_path / "mul.tre"
    mul.write_text(t.write(format=9))
    out = tmp_path / "out"
    grandma("-s", mul, "-g", EXAMPLE / "notw" / "gene_trees.tre", "-o", out, "-m", "st-only", "-v", "0")
    assert "RECOVERING THE EVENTS OF THE INPUT MUL-TREE" in (out / "grandma.log").read_text()
    assert canon_file(out / "final_multree.tre") == canon_file(mul)


def test_generator(tmp_path):
    """--generate: simulate a dataset (task g) and run GRANDMA on it (task e)."""
    cfg = tmp_path / "gen.json"
    cfg.write_text(json.dumps({"task": "g+e", "executions": ["-m single"], "n": 5,
                               "rates": {"h_err": 0.2, "dup_err": 0.005, "loss_err": 0.01},
                               "datasets": {"one": [["<2>", "b"]]}}))
    out = tmp_path / "gen"
    grandma("-s", EXAMPLE / "none" / "species_tree.tre", "--generate", cfg, "-o", out, "-v", "0")
    ds = out / "one"
    for f in ("species_tree.tre", "gene_trees.tre", "true_mul_tree.tre"):
        assert (ds / f).is_file(), f
    assert len((ds / "gene_trees.tre").read_text().split()) == 5
    assert (ds / "out3_m_single" / "final_multree.tre").is_file()


def test_unknown_mode_is_an_error(tmp_path):
    """An unknown -m stops the run with the valid modes listed, and one traceback (not three)."""
    import subprocess
    from conftest import env
    ds = EXAMPLE / "notw"
    res = subprocess.run([sys.executable, "-m", "grandma", "-s", str(ds / "species_tree.tre"), "-g",
                          str(ds / "gene_trees.tre"), "-o", str(tmp_path), "-m", "no-such-mode"],
                         env=env(), capture_output=True, text=True, timeout=300)
    out = res.stdout + res.stderr
    assert res.returncode != 0
    assert "Unknown mode 'no-such-mode'. Valid modes:" in out
    assert out.count("Traceback (most recent call last)") == 1 and "Error in sys.excepthook" not in out


def test_generator_folder_names():
    from grandma.generator import exec_dir_name
    assert exec_dir_name("-m full --nesting r") == "out3_m_full_nesting_r"
    assert exec_dir_name("") == "out3_default"
    assert exec_dir_name("-m full -x data/gen_test/ploidies.txt") == "out3_m_full_x_data-gen_test-ploidies.txt"


def test_run_finished(tmp_path):
    """A run is finished at its final tree (or, without one, at the end report of a no-tree mode):
    the per-task "Total execution time" lines of an interrupted iterative run do not count."""
    from grandma.generator import run_finished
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


def test_generator_continues_a_batch(tmp_path):
    """task "e" with "skip_finished": finished executions are skipped, missing ones are run."""
    plan = {"n": 5, "rates": {"h_err": 0.2, "dup_err": 0.005, "loss_err": 0.01},
            "datasets": {"one": [["<2>", "b"]]}}
    out = tmp_path / "gen"
    cfg = tmp_path / "gen.json"
    cfg.write_text(json.dumps({**plan, "task": "g+e", "executions": ["-m single"]}))
    grandma("-s", EXAMPLE / "none" / "species_tree.tre", "--generate", cfg, "-o", out, "-v", "0")
    done = out / "one" / "out3_m_single" / "grandma.log"
    before = done.stat().st_mtime_ns
    cfg.write_text(json.dumps({**plan, "task": "e", "skip_finished": True, "executions": ["-m single", "-m st-only"]}))
    grandma("-s", EXAMPLE / "none" / "species_tree.tre", "--generate", cfg, "-o", out, "-v", "0")
    assert done.stat().st_mtime_ns == before                     # not run again
    assert (out / "one" / "out3_m_st-only" / "final_multree.tre").is_file()
