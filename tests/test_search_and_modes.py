"""CLI & Python API, search modes, beam/lookahead, resume, input parsing, logging, pickles, and WorkPool."""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys

import pytest
from ete3 import Tree

from conftest import EXAMPLE, MODES, PROOFS, REPO, canon_file, env, grandma, grandma_cli, run
from grandma.config import GlobalContext, TaskConfig
from grandma.flow import BeamTracker, FlowManager
from grandma.logger import GranLogger, command_line, split_command_line
from grandma.models import NameRegistry, SmrtTree
from grandma.ops import CommonOps, GeneTreeManager, MulTreeManager, TreeLoader
from grandma.parallel import WorkPool

RESUMED_FILES = ("final_multree.tre", "final_single_label_form.tre", "final_enriched_newick.tre", "history.json")
BEAM_FILES = ("best_history.json", "beam_tracker.json")


# ================================================================================================
# CLI entry point, Python API, and search modes
# ================================================================================================

def test_version():
    """True CLI subprocess smoke check for `python -m grandma --version`."""
    import grandma as pkg
    out = grandma_cli("--version").stdout
    assert out.strip() == f"grandma {pkg.__version__}"


def test_unknown_mode_is_an_error(tmp_path):
    """An unknown -m stops the CLI with the valid modes listed, and one traceback (not three)."""
    ds = EXAMPLE / "notw"
    res = grandma_cli(
        "-s", ds / "species_tree.tre", "-g", ds / "gene_trees.tre",
        "-o", tmp_path, "-m", "no-such-mode", check=False,
    )
    out = res.stdout + res.stderr
    assert res.returncode != 0
    assert "Unknown mode 'no-such-mode'. Valid modes:" in out
    assert out.count("Traceback (most recent call last)") == 1 and "Error in sys.excepthook" not in out


@pytest.mark.parametrize("mode", MODES)
def test_mode_finds_the_true_tree(example_runs, mode):
    """Every search mode recovers the one event of data/example/notw."""
    out = example_runs[mode]
    log = (out / "grandma.log").read_text()
    assert "FATAL EXCEPTION" not in log
    assert "Total execution time" in log
    assert canon_file(out / "final_multree.tre") == canon_file(EXAMPLE / "notw" / "true_mul_tree.tre")


def test_final_trees_glue_properties(example_runs):
    """Prop. 6.2 (G1-G3) on the final trees of the iterative modes (tests/proofs/verify_glue.py)."""
    root = example_runs["serial"].parent
    res = run([sys.executable, PROOFS / "verify_glue.py", root])
    stats = json.loads(res.stdout.splitlines()[0])
    assert sum(v for k, v in stats.items() if k.endswith("_runs")) == len(MODES) - 1
    assert not [k for k in stats if k.endswith("_BAD")], res.stdout


def test_python_api(tmp_path):
    from grandma import main
    ds = EXAMPLE / "notw"
    res = main(
        ["-s", str(ds / "species_tree.tre"), "-g", str(ds / "gene_trees.tre"),
         "-o", str(tmp_path), "-m", "serial", "-v", "0"],
        return_results=True,
    )
    assert set(res) >= {"final_tree", "history"}
    assert res["final_tree"] is not None
    assert canon_file(tmp_path / "final_multree.tre") == canon_file(ds / "true_mul_tree.tre")


def test_repair_mode(tmp_path):
    ds = EXAMPLE / "notw"
    grandma("-s", ds / "species_tree.tre", "-g", ds / "gene_trees.tre", "-o", tmp_path, "-m", "repair", "-v", "0")
    repaired = [p.name for p in tmp_path.iterdir() if "repaired" in p.name]
    assert len(repaired) == 2, repaired


# ================================================================================================
# Beam search & lookahead pruning
# ================================================================================================

def test_beam_off_suppresses_beam_outputs_and_logging_cleanup(tmp_path):
    """When beam search is off (-n 1), beam files and multiverse plots are not written and beam
    headers are omitted; when beam is on (-n 2), all are produced."""
    ds = EXAMPLE / "notw"

    off_dir = tmp_path / "serial_off"
    grandma("-s", ds / "species_tree.tre", "-g", ds / "gene_trees.tre",
            "-o", off_dir, "-m", "serial", "-n", "1", "-v", "0", suppress_plots=False)
    for unwanted in ("beam_tracker.json", "best_history.json", "multiverse_evolution.png", "multiverse_rankings.png"):
        assert not (off_dir / unwanted).exists(), f"Unexpected beam file when beam is off: {unwanted}"
    log_off = (off_dir / "grandma.log").read_text()
    assert "Beam search:" in log_off and "Off (greedy: 1 MT/task)" in log_off
    assert "[Not Implemented Yet]" not in log_off and "(inf mode)" not in log_off
    assert "BEAM / UNIVERSE EVALUATION:" not in log_off
    assert "FINAL TREE (eNewick):" in log_off and "Depth 0 complete:" in log_off
    task1_log = (off_dir / "1.0" / "output" / "grandma.log").read_text()
    assert task1_log.count("Writing filtered gene trees to file") == 1

    on_dir = tmp_path / "serial_on"
    grandma("-s", ds / "species_tree.tre", "-g", ds / "gene_trees.tre",
            "-o", on_dir, "-m", "serial", "-n", "2", "-v", "0", suppress_plots=False)
    for expected in ("beam_tracker.json", "best_history.json", "multiverse_evolution.png"):
        assert (on_dir / expected).exists(), f"Missing beam file when beam is on: {expected}"
    log_on = (on_dir / "grandma.log").read_text()
    assert "Beam search:" in log_on and "On (MTs/task: 2;" in log_on
    assert "BEAM / UNIVERSE EVALUATION:" in log_on


def test_lookahead_prunes_depth_zero_and_blocks_descendants(tmp_path):
    """Lookahead (-l) prunes depth-0 losing branches and blocks all descendants while keeping
    split-mode AND-siblings independent."""
    ctx = GlobalContext(root_dir=tmp_path, lookahead=1, breadth_max=0, verbosity=0, nolog=True)
    fm = FlowManager(ctx, "full", GranLogger.dummy())

    ctx.history[(0, 0)]["S0"]["In"] = {"score": 100.0, "sp_tree": "", "num_gts": 1}
    s1 = fm.tracker.spawn_child("S0", "0.0", 1)
    s2 = fm.tracker.spawn_child("S0", "0.0", 2)
    ctx.history[(0, 0)]["S0"][s1] = {"score": 90.0, "passed": True}
    ctx.history[(0, 0)]["S0"][s2] = {"score": 95.0, "passed": True}

    ctx.history[(1, 0)][s1]["In"] = {"score": 90.0, "sp_tree": "", "num_gts": 1}
    s3 = fm.tracker.spawn_child(s1, "1.0", 3)
    s4 = fm.tracker.spawn_child(s1, "1.0", 4)
    ctx.history[(1, 0)][s1][s3] = {"score": 80.0, "passed": True}
    ctx.history[(1, 0)][s1][s4] = {"score": 85.0, "passed": True}

    ctx.history[(1, 0)][s2]["In"] = {"score": 95.0, "sp_tree": "", "num_gts": 1}
    s5 = fm.tracker.spawn_child(s2, "1.0", 5)
    ctx.history[(1, 0)][s2][s5] = {"score": 94.0, "passed": True}

    fm.apply_universe_filters(depth=1, current_active_states=[s3, s4, s5])
    assert not fm.is_blocked(s1) and not fm.is_blocked(s3)
    assert fm.is_blocked(s2) and fm.is_blocked(s5)

    ctx.history[(2, 0)][s3]["In"] = {"score": 80.0, "sp_tree": "", "num_gts": 1}
    s7 = fm.tracker.spawn_child(s3, "2.0", 7)
    ctx.history[(2, 0)][s3][s7] = {"score": 70.0, "passed": True}
    ctx.history[(2, 0)][s4]["In"] = {"score": 85.0, "sp_tree": "", "num_gts": 1}
    s8 = fm.tracker.spawn_child(s4, "2.0", 8)
    ctx.history[(2, 0)][s4][s8] = {"score": 84.0, "passed": True}

    fm.apply_universe_filters(depth=2, current_active_states=[s7, s8])
    assert fm.is_blocked(s4) and fm.is_blocked(s8) and not fm.is_blocked(s7)

    bt = BeamTracker(tmp_path / "split_beam.json")
    a = bt.spawn_child("S0", "0.0", 1)
    c_out = bt.spawn_child(a, "1.0", 1)
    c_in = bt.spawn_child(a, "1.1", 1)
    bt.block_branch(c_out)
    assert bt.state["nodes"][c_out].get("blocked", False) is True
    assert not bt.state["nodes"][c_in].get("blocked", False)


# ================================================================================================
# Checkpointing & resume
# ================================================================================================

@pytest.mark.parametrize("ds, mode", [
    ("semi", ["-m", "serial", "-i", "3"]),
    ("inpd", ["-m", "split", "-i", "3", "-n", "2"]),
    ("semi", ["-m", "mixed-1", "-i", "3", "-n", "2"]),
])
def test_resume_reproduces_the_uninterrupted_run(tmp_path, ds, mode):
    """--start N from every saved frontier, and --start auto after losing later depths,
    reproduce the files of the uninterrupted run."""
    d = EXAMPLE / ds
    full = tmp_path / "full"
    grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", full, *mode, "--optim", "15", "-v", "0")
    is_beam = "-n" in mode
    expected_files = RESUMED_FILES + (BEAM_FILES if is_beam else ())
    if not is_beam:
        for bf in BEAM_FILES:
            assert not (full / bf).exists()
    saved = sorted(int(p.stem.split("_")[1]) for p in (full / "checkpoints").glob("frontier_*.pkl"))
    assert saved and saved[0] == 1
    for n in saved:
        again = tmp_path / f"s{n}"
        shutil.copytree(full, again)
        assert grandma("-o", again, "--start", n, "-v", "0", check=False).returncode == 0
        for f in expected_files:
            assert (again / f).read_text() == (full / f).read_text(), (n, f)

    cut = tmp_path / "cut"
    shutil.copytree(full, cut)
    for p in (cut / "checkpoints").glob("frontier_*.pkl"):
        if p.name != "frontier_1.pkl":
            p.unlink()
    for f in ("final_multree.tre", "final_single_label_form.tre", "final_enriched_newick.tre"):
        (cut / f).unlink()
    assert grandma("-o", cut, "--start", "auto", "-v", "0", check=False).returncode == 0
    for f in expected_files:
        assert (cut / f).read_text() == (full / f).read_text(), f


def test_previous_run_needs_start(tmp_path):
    """Without --start a previous run exits with code 2 (warning in log); --start auto on a
    finished run does nothing; --overwrite starts over."""
    d = EXAMPLE / "notw"
    out = tmp_path / "o"
    args = ["-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", out, "-m", "serial", "-i", "2",
            "--optim", "15", "-v", "0"]
    grandma(*args)
    final = (out / "final_multree.tre").read_text()
    res = grandma(*args, check=False)
    assert res.returncode == 2 and "holds a previous run" in res.stderr
    log = (out / "grandma.log").read_text()
    assert "FATAL" not in log and "holds a previous run" in log
    assert grandma(*args, "--start", "auto", check=False).returncode == 0
    assert "complete: nothing to resume" in (out / "grandma.log").read_text()
    assert grandma(*args, "--overwrite", check=False).returncode == 0
    assert (out / "final_multree.tre").read_text() == final
    assert (out / "grandma.log").read_text().count("Welcome to GRANDMA") == 1


def test_resume_uses_the_original_settings(tmp_path):
    """A resumed run reads its settings from the log; a differing option is warned and ignored."""
    d = EXAMPLE / "full"
    full = tmp_path / "full"
    grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", full, "-m", "serial", "-i", "3",
            "-n", "2", "--optim", "15", "-v", "0")
    again = tmp_path / "again"
    shutil.copytree(full, again)
    assert grandma("-o", again, "--start", "1", "-n", "5", "-v", "0", check=False).returncode == 0
    assert "--n-best 5 differs from the original run (2)" in (again / "grandma.log").read_text()
    assert (again / "final_multree.tre").read_text() == (full / "final_multree.tre").read_text()


def test_split_starts_over_with_start_0(tmp_path):
    """--start 0 over a shallower split run is a fresh run."""
    d = EXAMPLE / "semi"
    common = ["-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-m", "split", "--optim", "15", "-v", "0"]
    grandma(*common, "-o", tmp_path / "fresh", "-i", "3")
    grandma(*common, "-o", tmp_path / "again", "-i", "1")
    grandma(*common, "-o", tmp_path / "again", "-i", "3", "--start", "0")
    assert canon_file(tmp_path / "again" / "final_multree.tre") == canon_file(tmp_path / "fresh" / "final_multree.tre")


def test_text_inputs_and_their_resume(tmp_path):
    """-s as Newick text and -x as ploidy text match file inputs and resume cleanly from the log."""
    d = EXAMPLE / "notw"
    (tmp_path / "ploidy.txt").write_text("a 1\nb 1\n# comment\nc 1\n")
    common = ["-g", d / "gene_trees.tre", "-m", "serial", "-i", "2", "-v", "0"]
    grandma("-s", d / "species_tree.tre", "-x", tmp_path / "ploidy.txt", "-o", tmp_path / "files", *common)
    grandma("-s", (d / "species_tree.tre").read_text().strip(), "-x", "a 1\nb 1\n# comment\nc 1",
            "-o", tmp_path / "text", *common)
    for f in RESUMED_FILES:
        assert (tmp_path / "text" / f).read_text() == (tmp_path / "files" / f).read_text(), f
    shutil.copytree(tmp_path / "text", tmp_path / "again")
    assert grandma("-o", tmp_path / "again", "--start", 1, "-v", "0", check=False).returncode == 0
    for f in RESUMED_FILES:
        assert (tmp_path / "again" / f).read_text() == (tmp_path / "text" / f).read_text(), f


# ================================================================================================
# Input parsing, quotas, pickles, logging, and WorkPool hygiene
# ================================================================================================

def test_ploidy_file_with_blank_lines(tmp_path):
    st = SmrtTree(newick="((a,b),(c,d));", frmt=1)
    f = tmp_path / "ploidies.txt"
    f.write_text("# comment\n\na 2\n\n   \nc 4\n")
    assert MulTreeManager._parse_ploidy_file(str(f), st, GranLogger.dummy()) == {"a": 2, "c": 4}


def test_raw_newick_gene_tree_string_and_empty_dir_file(tmp_path):
    """Raw Newick string -g splits by lines (not chars), and empty files in a directory do not
    misalign origin labels."""
    for st_nwk, raw_gt, expected_leaves in [
        ("((SpA,SpB),SpC);", "((1_SpA,1_SpB),1_SpC);\n((2_SpA,2_SpC),2_SpB);",
         [{"1_SpA", "1_SpB", "1_SpC"}, {"2_SpA", "2_SpB", "2_SpC"}]),
        ("((A,B),C);", "((1_A,1_B),1_C);", [{"1_A", "1_B", "1_C"}]),
    ]:
        st = SmrtTree(newick=st_nwk, frmt=1)
        out_val, origins = CommonOps._load_multi_content(raw_gt, "gene trees", GranLogger.dummy())
        assert isinstance(out_val, list) and origins is None
        tcf = TaskConfig(st=st, gts=raw_gt, output_dir=tmp_path, mode="single")
        gts = TreeLoader.gene_trees(tcf, GranLogger(tmp_path / "g.log", verbosity=0), st, registry=NameRegistry())
        assert len(gts) == len(expected_leaves)
        for idx, exp in enumerate(expected_leaves):
            assert set(gts[idx].ete_tree.iter_leaf_names()) == exp

    d = tmp_path / "gt_dir"
    d.mkdir()
    (d / "a_empty.tre").write_text("   \n")
    (d / "b_valid.tre").write_text("((1_A,1_B),1_C);\n")
    content, origins = CommonOps._load_multi_content(str(d), "gene trees", GranLogger.dummy())
    assert len(content) == len(origins) == 1 and origins == ["from b_valid.tre"]


def test_harmonic_quota_counts_unique_species():
    """calculate_Q computes taxon occupancy O = unique_species / N using splitSpec."""
    gt = SmrtTree(tree_obj=Tree("((g1_A,g2_A)0.9,(g3_A,g4_B)0.8);", format=0))
    O, R, Q, has_sup = gt.calculate_Q(total_species=3)
    assert abs(O - 2.0 / 3.0) < 1e-9 and 0.0 <= O <= 1.0 and has_sup is True
    assert abs(R - (0.9 + 0.8) / 2.0) < 1e-9
    assert abs(Q - (2 * O * R / (O + R))) < 1e-9


def test_unrooted_and_nonbinary_gene_trees_get_a_repair_hint(tmp_path):
    """Without -r, unrooted/non-binary GTs are filtered with a hint pointing to -r best;
    with -r best all are kept."""
    (tmp_path / "st.tre").write_text("(((a,b),c),d);\n")
    (tmp_path / "gt.tre").write_text(
        "(((1_a,1_b),1_c),1_d);\n((1_a,1_b,1_c),1_d);\n"
        "((1_a,1_b),(1_c,1_d));\n(1_a,1_b,(1_c,1_d));\n"
    )
    common = ["-s", tmp_path / "st.tre", "-g", tmp_path / "gt.tre", "-m", "single", "-v", "0"]
    grandma(*common, "-o", tmp_path / "plain")
    log = (tmp_path / "plain" / "grandma.log").read_text()
    assert ("2 gene tree(s) were filtered for being unrooted or non-binary: engine mswdp, like every "
            "engine, reconciles rooted binary gene trees only") in log and "-r best" in log
    grandma(*common, "-r", "best", "-o", tmp_path / "repaired")
    log = (tmp_path / "repaired" / "grandma.log").read_text()
    assert "were filtered for being unrooted" not in log and "Success: 4 gene trees read" in log


def test_pickle_archive_unpack_and_store_cleanup(tmp_path):
    """unpack_archive_ does not nest pkls/pkls/, supports legacy flat tar, and --pickles store
    removes the uncompressed pkls/ directory."""
    import tarfile

    tcf = TaskConfig(st=None, gts=None, output_dir=tmp_path, mode="single")
    logger = GranLogger(tmp_path / "g.log", verbosity=0)

    pkl_dir = tcf.pickle_dir
    pkl_dir.mkdir(parents=True)
    sentinel = pkl_dir / "grandma_1_groups.pickle"
    sentinel.write_bytes(b"payload")

    mgr_arch = GeneTreeManager(tcf, logger, pickle_action="archive")
    mgr_arch.handle_pickles()
    assert not pkl_dir.exists() and (tmp_path / "pkls.tar.gz").is_file()

    mgr_arch.unpack_archive_(pkl_dir)
    assert sentinel.is_file() and sentinel.read_bytes() == b"payload"
    assert not (pkl_dir / "pkls").exists()

    shutil.rmtree(pkl_dir)
    (tmp_path / "pkls.tar.gz").unlink()
    flat_file = tmp_path / "grandma_2_groups.pickle"
    flat_file.write_bytes(b"flat")
    with tarfile.open(tmp_path / "pkls.tar", "w") as tf:
        tf.add(flat_file, arcname="grandma_2_groups.pickle")
    flat_file.unlink()
    mgr_arch.unpack_archive_(pkl_dir)
    assert (pkl_dir / "grandma_2_groups.pickle").read_bytes() == b"flat"

    (tmp_path / "pkls.tar").unlink()
    mgr_store = GeneTreeManager(tcf, logger, pickle_action="store")
    mgr_store.handle_pickles()
    assert (tmp_path / "pkls.tar").is_file() and not pkl_dir.exists()


def test_logger_start_info_formatting(tmp_path):
    """start_info formats ploidy behavior, valley n_best labels, and custom -f/--prefix log names."""
    log_path = tmp_path / "custom_pref.log"
    ctx = GlobalContext(root_dir=tmp_path, log_file=log_path, strict_max=False, verbosity=0)
    for n_best, expected_str in [
        (0, "Up to input ST (inclusive)"),
        (-1, "Up to first valley"),
        (-2, "Up to valley left of input ST"),
        (-3, "Up to valley right of input ST"),
        (-4, "All"),
    ]:
        lp = tmp_path / f"pref_{abs(n_best)}.log"
        lg = GranLogger(lp, verbosity=0, debug=True)
        tcf = TaskConfig(
            st="st.tre", gts="gts.tre", output_dir=tmp_path,
            run_prefix=f"pref_{abs(n_best)}", mode="single", ploidies="A 2", n_best=n_best,
        )
        lg.start_info(ctx, tcf)
        txt = lp.read_text()
        assert "Ploidy constraint behavior:" in txt and "Lineage-based" in txt
        assert "\n# Lineage-based\n" not in txt
        assert f"pref_{abs(n_best)}.log" in txt and "grandma.log" not in txt
        assert expected_str in txt


def test_logged_command_reads_back():
    """logger.command_line stays single-line, and split_command_line inverts it."""
    rng = random.Random(3)
    cases = [["grandma", "-x", "a 1\nb 2", "-s", "((a,b),c);", "-o", "x y"]]
    cases += [
        ["p"] + ["".join(rng.choice("ab '\"\\$\n\t;()") for _ in range(rng.randint(0, 6)))
                 for _ in range(rng.randint(1, 4))]
        for _ in range(2000)
    ]
    for c in cases:
        line = command_line(c)
        assert "\n" not in line and split_command_line(line) == c, c


def test_lazy_multree_import_and_workpool_serial_fastpath(tmp_path):
    """Worker imports must not pull in multree/matplotlib/pyvis, and WorkPool.map_unordered
    must skip spilling state pickles when running serially."""
    probe = (
        "import sys, grandma.ops, grandma.reconcile, grandma.core; "
        "bad = [m for m in ('multree', 'pyvis', 'matplotlib') if m in sys.modules]; "
        "assert not bad, f'Unexpected heavy imports in worker path: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", probe], env=env(), capture_output=True, text=True)
    assert proc.returncode == 0, f"Worker import hygiene failed:\n{proc.stderr}"

    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()
    pool = WorkPool(n_procs=4, spill_dir=spill_dir, name="serialtest")
    try:
        out = list(pool.map_unordered(lambda st, x: st["k"] + x, [1, 2, 3], state={"k": 10}, min_parallel=10))
        assert out == [11, 12, 13]
        assert list(spill_dir.glob("*.pickle")) == []
    finally:
        pool.cleanup()
