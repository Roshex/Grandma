"""Regression tests for all verified bugs found in the v2.6.6 codebase & benchmark audit.

Run with pytest (`pytest tests/test_audit_fixes.py`) or directly (`python tests/test_audit_fixes.py`).
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from ete3 import Tree

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from grandma.config import DEFAULT_ENGINE, ENGINES, GlobalContext, MAP_OVERHEAD_DP, MAP_OVERHEAD_ENUM, SWEEP_TO_PW_FAST_THRESHOLD, TaskConfig
from grandma.core import MAXIMAL_RULE
from grandma.flow import BeamTracker, FlowManager
from grandma.generator import DatasetGenerator
from grandma.logger import GranLogger
from grandma.main import Task
from grandma.models import NameRegistry, SmrtTree
from grandma.ops import CommonOps, GeneTreeManager, MulTreeManager, TreeLoader
from grandma.reconcile import Reconciler
import runner as runner_mod


def test_run_sweep_syncs_light_and_heavy_after_multi_mt_cull(tmp_path):
    """Bug 1: run_sweep must construct light/heavy AFTER multi-MT cull() so gene trees
    deleted by cull() are not still scored on single-target MTs."""
    st_nwk = "((a,(b|0.1,f|0.1)),(d,(b,f)));"
    gt0_nwk = "((1_a,1_f|0.1),(2_a,2_f|0.1));"
    gt1_nwk = "((1_d,1_b),(1_f,1_b|0.1));"

    st_obj = SmrtTree(tree_obj=Tree(st_nwk, format=1))
    for n in st_obj.ete_tree.traverse():
        n.pure = n.name.replace("*", "").split("|", 1)[0]
        if not n.is_leaf() and not n.pure.endswith(">"):
            n.pure += ">"
    st_obj.match_map = {}

    results = {}
    for name, optim, auto_route in (("pw_o11", 11, False), ("sw_o15", 15, False), ("auto", 31, True)):
        out = tmp_path / name
        out.mkdir()
        reg = NameRegistry()
        st_copy = st_obj.copy()
        gts = {
            0: SmrtTree(tree_obj=Tree(gt0_nwk, format=0)),
            1: SmrtTree(tree_obj=Tree(gt1_nwk, format=0)),
        }
        tcf = TaskConfig(
            st=st_copy, gts=gts, output_dir=out, mode="single",
            optim=optim, unit_rule=MAXIMAL_RULE, group_cap=1,
            auto_route=auto_route,
            weights=(1, 1), h1_nodes=["a"], h2_nodes=["d", "b"],
        )
        logger = GranLogger(out / "grandma.log", verbosity=0, debug=True)
        mul_mgr = MulTreeManager(tcf, st_copy, logger)
        gene_mgr = GeneTreeManager(tcf, logger, num_processes=1, pickle_action="clean")
        reconciler = Reconciler(tcf, logger, num_processes=1, pickle_action="clean")

        if optim & 4:
            mt_space, *_ = mul_mgr.index("model", False, False, sweep_mode=True)
            res = reconciler.run_sweep(mt_space, st_copy, gts, reg, gene_mgr, mul_mgr)
        else:
            mts, *_ = mul_mgr.index("model", False, False, sweep_mode=False)
            gene_mgr.cull(mts, gts, reg)
            reconciler.rep_of = gene_mgr.rep_of
            res = reconciler.run_recon(mts, gts, reg)

        results[name] = (dict(res.sorted_scores), sorted(res.gene_trees.keys()))

    assert results["pw_o11"][1] == results["sw_o15"][1] == results["auto"][1] == [1]
    assert results["pw_o11"][0] == results["sw_o15"][0] == results["auto"][0]


def test_lookahead_prunes_depth_zero_and_blocks_descendants(tmp_path):
    """Bug 2: lookahead (-l) must prune depth-0 branches (target_prune_depth == 0)
    and block all descendants of a pruned branch."""
    ctx = GlobalContext(root_dir=tmp_path, lookahead=1, breadth_max=0, verbosity=0, nolog=True)
    fm = FlowManager(ctx, "full", GranLogger.dummy())

    # Depth 0: S1 (good: -10) vs S2 (worse: -5)
    ctx.history[(0, 0)]["S0"]["In"] = {"score": 100.0, "sp_tree": "", "num_gts": 1}
    s1 = fm.tracker.spawn_child("S0", "0.0", 1)
    s2 = fm.tracker.spawn_child("S0", "0.0", 2)
    ctx.history[(0, 0)]["S0"][s1] = {"score": 90.0, "passed": True}
    ctx.history[(0, 0)]["S0"][s2] = {"score": 95.0, "passed": True}

    # Depth 1 under S1 -> S3 (80), S4 (85); under S2 -> S5 (94)
    ctx.history[(1, 0)][s1]["In"] = {"score": 90.0, "sp_tree": "", "num_gts": 1}
    s3 = fm.tracker.spawn_child(s1, "1.0", 3)
    s4 = fm.tracker.spawn_child(s1, "1.0", 4)
    ctx.history[(1, 0)][s1][s3] = {"score": 80.0, "passed": True}
    ctx.history[(1, 0)][s1][s4] = {"score": 85.0, "passed": True}

    ctx.history[(1, 0)][s2]["In"] = {"score": 95.0, "sp_tree": "", "num_gts": 1}
    s5 = fm.tracker.spawn_child(s2, "1.0", 5)
    ctx.history[(1, 0)][s2][s5] = {"score": 94.0, "passed": True}

    # At depth=1 with l=1 -> target_prune_depth=0: S2 AND its descendant S5 must be blocked!
    fm.apply_universe_filters(depth=1, current_active_states=[s3, s4, s5])
    assert not fm.is_blocked(s1)
    assert not fm.is_blocked(s3)
    assert fm.is_blocked(s2), "Depth-0 losing branch S2 must be pruned by lookahead"
    assert fm.is_blocked(s5), "Descendant S5 of blocked branch S2 must also be blocked"

    # Depth 2 under S3 and S4; at depth=2 with l=1 -> target_prune_depth=1: S4 and child S8 blocked!
    ctx.history[(2, 0)][s3]["In"] = {"score": 80.0, "sp_tree": "", "num_gts": 1}
    s7 = fm.tracker.spawn_child(s3, "2.0", 7)
    ctx.history[(2, 0)][s3][s7] = {"score": 70.0, "passed": True}

    ctx.history[(2, 0)][s4]["In"] = {"score": 85.0, "sp_tree": "", "num_gts": 1}
    s8 = fm.tracker.spawn_child(s4, "2.0", 8)
    ctx.history[(2, 0)][s4][s8] = {"score": 84.0, "passed": True}

    fm.apply_universe_filters(depth=2, current_active_states=[s7, s8])
    assert fm.is_blocked(s4)
    assert fm.is_blocked(s8), "Descendant S8 of blocked state S4 must be blocked"
    assert not fm.is_blocked(s7)

    # Also verify split-mode AND-siblings (different tasks under same parent) are NOT pruned against each other
    bt = BeamTracker(tmp_path / "split_beam.json")
    a = bt.spawn_child("S0", "0.0", 1)
    c_out = bt.spawn_child(a, "1.0", 1)
    c_in = bt.spawn_child(a, "1.1", 1)
    bt.block_branch(c_out)
    assert bt.state["nodes"][c_out].get("blocked", False) is True
    assert not bt.state["nodes"][c_in].get("blocked", False)


def test_raw_newick_gene_tree_string_and_empty_dir_file(tmp_path):
    """Bug 3 & Bug 7a: raw Newick string -g must split by lines (not chars), and empty
    files in a gene-tree directory must not misalign origin labels."""
    # Bug 3: multi-char and 1-char species names
    for st_nwk, raw_gt, expected_leaves in [
        ("((SpA,SpB),SpC);", "((1_SpA,1_SpB),1_SpC);\n((2_SpA,2_SpC),2_SpB);", [{"1_SpA", "1_SpB", "1_SpC"}, {"2_SpA", "2_SpB", "2_SpC"}]),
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

    # Bug 7a: directory containing an empty file + a valid file
    d = tmp_path / "gt_dir"
    d.mkdir()
    (d / "a_empty.tre").write_text("   \n")
    (d / "b_valid.tre").write_text("((1_A,1_B),1_C);\n")
    content, origins = CommonOps._load_multi_content(str(d), "gene trees", GranLogger.dummy())
    assert len(content) == len(origins) == 1
    assert origins == ["from b_valid.tre"]


def test_harmonic_quota_counts_unique_species(tmp_path):
    """Bug 4: calculate_Q must compute taxon occupancy O = unique_species / N using splitSpec."""
    gt = SmrtTree(tree_obj=Tree("((g1_A,g2_A)0.9,(g3_A,g4_B)0.8);", format=0))
    O, R, Q, has_sup = gt.calculate_Q(total_species=3)
    assert abs(O - 2.0 / 3.0) < 1e-9, f"Expected O=2/3, got {O}"
    assert 0.0 <= O <= 1.0
    assert has_sup is True
    assert abs(R - (0.9 + 0.8) / 2.0) < 1e-9
    expected_Q = 2 * O * R / (O + R)
    assert abs(Q - expected_Q) < 1e-9


def test_pickle_archive_unpack_and_store_cleanup(tmp_path):
    """Bug 5: unpack_archive_ must not nest pkls/pkls/, and --pickles store must remove pkls/."""
    tcf = TaskConfig(st=None, gts=None, output_dir=tmp_path, mode="single")
    logger = GranLogger(tmp_path / "g.log", verbosity=0)

    # 5a: archive + unpack roundtrip
    pkl_dir = tcf.pickle_dir
    pkl_dir.mkdir(parents=True)
    sentinel = pkl_dir / "grandma_1_groups.pickle"
    sentinel.write_bytes(b"payload")

    mgr_arch = GeneTreeManager(tcf, logger, pickle_action="archive")
    mgr_arch.handle_pickles()
    assert not pkl_dir.exists()
    assert (tmp_path / "pkls.tar.gz").is_file()

    mgr_arch.unpack_archive_(pkl_dir)
    assert sentinel.is_file() and sentinel.read_bytes() == b"payload"
    assert not (pkl_dir / "pkls").exists()

    # Also verify legacy flat archive (without 'pkls/' prefix) still unpacks into pkls/
    import shutil
    shutil.rmtree(pkl_dir)
    (tmp_path / "pkls.tar.gz").unlink()
    flat_file = tmp_path / "grandma_2_groups.pickle"
    flat_file.write_bytes(b"flat")
    with tarfile.open(tmp_path / "pkls.tar", "w") as tf:
        tf.add(flat_file, arcname="grandma_2_groups.pickle")
    flat_file.unlink()
    mgr_arch.unpack_archive_(pkl_dir)
    assert (pkl_dir / "grandma_2_groups.pickle").read_bytes() == b"flat"

    # 5b: --pickles store removes uncompressed pkls/ directory after creating pkls.tar
    (tmp_path / "pkls.tar").unlink()
    mgr_store = GeneTreeManager(tcf, logger, pickle_action="store")
    mgr_store.handle_pickles()
    assert (tmp_path / "pkls.tar").is_file()
    assert not pkl_dir.exists()


def test_logger_start_info_formatting(tmp_path):
    """Bug 6: start_info must print full label when strict_max=False, correct n_best valley
    labels, and the actual log file name (respecting -f/--prefix)."""
    log_path = tmp_path / "custom_pref.log"
    logger = GranLogger(log_path, verbosity=0, debug=True)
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
            run_prefix=f"pref_{abs(n_best)}", mode="single",
            ploidies="A 2", n_best=n_best,
        )
        lg.start_info(ctx, tcf)
        txt = lp.read_text()
        assert "Ploidy constraint behavior:" in txt and "Lineage-based" in txt
        assert "\n# Lineage-based\n" not in txt
        assert f"pref_{abs(n_best)}.log" in txt
        assert "grandma.log" not in txt
        assert expected_str in txt


def test_equal_spacing_generator_and_mixed_plot_metrics(tmp_path):
    """Bug 7b, 7c, 7d: _equal_spacing returns items (not indices), DatasetGenerator handles
    unknown h2 without AttributeError, and plot_metrics renders mixed mode cleanly."""
    # 7b: _equal_spacing with sample >= len(iterable)
    ctx = GlobalContext(root_dir=tmp_path, debug=True, seed=0, sample=5, verbosity=0, nolog=True)
    fm = FlowManager(ctx, "full", GranLogger.dummy())
    assert fm.sample(["gt_10", "gt_20"]) == ["gt_10", "gt_20"]

    # 7c: DatasetGenerator with nonexistent h2 node logs warning instead of AttributeError
    st_f = tmp_path / "st.tre"
    st_f.write_text("((a,b),c);\n")
    cfg_f = tmp_path / "gen.json"
    cfg_f.write_text('{"task": "g", "n": 2, "datasets": {"bad_h2": [["a", "NONEXISTENT_NODE"]]}}')

    class _GenArgs:
        spec_input = str(st_f)
        generate = str(cfg_f)
        seed = 42

    gen = DatasetGenerator(_GenArgs(), tmp_path / "gen", GranLogger.dummy())
    gen.run()
    assert (tmp_path / "gen" / "bad_h2" / "gt.tre").is_file() or any((tmp_path / "gen" / "bad_h2").iterdir())

    # 7d: plot_metrics in mixed mode switches cleanly at mixed_switch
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


def test_runner_windows_liveness_and_peak_rss():
    """Bug 7e: runner.still_alive detects exited local processes and _win_peak_rss_mb reports
    peak memory on Windows (and stays safe on POSIX)."""
    p = subprocess.Popen([sys.executable, "-c", "x = bytearray(8_000_000)"])
    rc = p.wait()
    assert rc == 0
    rec = {"pid": p.pid, "host": socket.gethostname(), "status": "running"}
    assert runner_mod.still_alive(rec) is False
    rec_self = {"pid": os.getpid(), "host": socket.gethostname(), "status": "running"}
    assert runner_mod.still_alive(rec_self) is True
    if os.name == "nt":
        rss = runner_mod._win_peak_rss_mb(p)
        assert rss is not None and rss > 5.0


def test_windows_spawn_guard_preserves_exact_scores(tmp_path):
    """Windows spawn tiny-workload guard must match single-process results bit-for-bit."""
    st = SmrtTree(newick="(((a,b),(c,d)),(e,f));", frmt=1)
    gts_nwk = [
        "(((1_a,1_b),(1_c,1_d)),(1_e,1_f));",
        "(((1_a,1_c),(1_b,1_d)),(1_e,1_f));",
        "((((1_a,2_a),1_b),(1_c,1_d)),(1_e,1_f));",
    ]
    scores = {}
    for procs in (1, 4):
        out = tmp_path / f"p{procs}"
        out.mkdir()
        reg = NameRegistry()
        st_c = st.copy()
        gts = {i: SmrtTree(tree_obj=Tree(s, format=0)) for i, s in enumerate(gts_nwk)}
        tcf = TaskConfig(st=st_c, gts=gts, output_dir=out, mode="single", optim=15, group_cap=8)
        lg = GranLogger(out / "grandma.log", verbosity=0)
        mm = MulTreeManager(tcf, st_c, lg)
        gm = GeneTreeManager(tcf, lg, num_processes=procs, pickle_action="clean")
        rc = Reconciler(tcf, lg, num_processes=procs, pickle_action="clean", pool=gm.pool)
        mt_space, *_ = mm.index("model", False, False, sweep_mode=True)
        res = rc.run_sweep(mt_space, st_c, gts, reg, gm, mm)
        gm.cleanup()
        scores[procs] = dict(res.sorted_scores)
    assert scores[1] == scores[4]


def test_use_dp_bit_unifies_scores_and_canonical_maps(tmp_path):
    """Bit 4 (+16, use_dp) must govern BOTH scoring and winner mapping symmetrically,
    replacing the separate dp_maps flag, while -e grampa uses optim=3 (no bit 16)."""
    assert not hasattr(TaskConfig, "dp_maps")
    assert DEFAULT_ENGINE == "mswdp"
    assert ENGINES["grampa"] == (1 | 2, True, False)
    assert ENGINES["pw"] == (1 | 2 | 8, True, False)
    assert ENGINES["sw-pw"] == (1 | 2 | 4 | 8, True, False)
    assert ENGINES["dp"] == (1 | 2 | 8 | 16, False, False)
    assert ENGINES["sw-dp"] == (1 | 2 | 4 | 8 | 16, True, False)
    assert ENGINES["routed"] == (1 | 2 | 4 | 8 | 16, False, True)
    assert ENGINES["mswdp"] == (1 | 4 | 8 | 16, False, False)

    # Verify symmetric retmap=True dispatch on a tree with tied optimal maps:
    # use_dp=False enumerates all tied maps (n_maps is None); use_dp=True returns
    # [canonical alpha*] + n_maps (both forced DP and auto-routed small pair).
    st = SmrtTree(newick="((a,b),(c,d));", frmt=1)
    gts_nwk = ["((1_a,1_c),(2_a,1_d));"]
    out_res = {}
    for label, optim, auto in (("enum", 11, False), ("dp", 27, False), ("auto", 27, True)):
        out = tmp_path / label
        out.mkdir()
        reg = NameRegistry()
        st_c = st.copy()
        gts = {0: SmrtTree(tree_obj=Tree(gts_nwk[0], format=0))}
        tcf = TaskConfig(st=st_c, gts=gts, output_dir=out, mode="single",
                         optim=optim, auto_route=auto, group_cap=8)
        lg = GranLogger(out / "grandma.log", verbosity=0)
        mm = MulTreeManager(tcf, st_c, lg)
        gm = GeneTreeManager(tcf, lg, num_processes=1, pickle_action="clean")
        rc = Reconciler(tcf, lg, num_processes=1, pickle_action="clean")
        mts, *_ = mm.index("model", False, False, sweep_mode=False)
        gm.cull(mts, gts, reg)
        res = rc.run_recon(mts, gts, reg)
        best_mt = res.mt_idx()
        detail_rec = rc.recon_lowest_maps([best_mt], mts, gts, reg)[best_mt][0]
        out_res[label] = (res.sorted_scores, best_mt, detail_rec, (out / "grandma-detailed.txt").read_text())

    assert out_res["enum"][0] == out_res["dp"][0] == out_res["auto"][0]
    rec_enum, rec_dp, rec_auto = out_res["enum"][2], out_res["dp"][2], out_res["auto"][2]
    assert rec_enum.n_maps is None
    assert len(rec_dp.maps) == 1 and rec_dp.n_maps == len(rec_enum.maps)
    assert len(rec_auto.maps) == 1 and rec_auto.n_maps == rec_dp.n_maps
    assert rec_dp.maps[0].dups == rec_auto.maps[0].dups
    assert rec_dp.maps[0].losses == rec_auto.maps[0].losses
    assert out_res["dp"][3] == out_res["auto"][3]


def test_adaptive_high_demand_thresholds_and_auto_sweep_fallback(tmp_path):
    """Verify:
      1. main.Task._maps_for_most uses SWEEP_TO_PW_FAST_THRESHOLD (0.7).
      2. Reconciler._pairwise_high_demand adapts to dedup ratio and DP vs enum overhead.
      3. Reconciler._sweep_high_demand_auto triggers 1-pass pairwise inside run_sweep()
         when below 0.7 if AUTO_COST favours it, producing identical scores & detailed maps."""
    assert SWEEP_TO_PW_FAST_THRESHOLD == 0.7

    # 1. main.py cheap 0.7 threshold
    for nb, expected in [(1, False), (0, False), (-1, False), (-3, False), (50, False), (70, False), (71, True), (-4, True)]:
        tcf = TaskConfig(st=None, gts=None, output_dir=tmp_path, mode="single", n_best=nb)
        assert Task._maps_for_most(tcf, 99) is expected, (nb, expected)

    # 2. run_recon adaptive pairwise break-even f* = 1 - r_dedup / rho_map
    gts_4 = {i: SmrtTree(tree_obj=Tree("((1_a,1_b),1_c);", format=0)) for i in range(4)}
    tcf_enum = TaskConfig(st=None, gts=None, output_dir=tmp_path, mode="single", optim=11)
    rc_enum = Reconciler(tcf_enum, GranLogger.dummy())
    # No dedup (r=1.0), enum (rho=1.4) -> f* = 1 - 1/1.4 ~= 0.2857
    hd_low, f_enum = rc_enum._pairwise_high_demand(25, 100, gts_4)
    hd_hi, _ = rc_enum._pairwise_high_demand(35, 100, gts_4)
    assert abs(f_enum - (1.0 - 1.0 / MAP_OVERHEAD_ENUM)) < 1e-9
    assert hd_low is False and hd_hi is True

    # With 50% dedup (4 GTs -> 2 unique reps, r=0.5), enum -> f* = 1 - 0.5/1.4 ~= 0.6429
    rc_enum.rep_of = {0: 0, 1: 0, 2: 2, 3: 2}
    hd_mid, f_dedup = rc_enum._pairwise_high_demand(50, 100, gts_4)
    assert abs(f_dedup - (1.0 - 0.5 / MAP_OVERHEAD_ENUM)) < 1e-9
    assert hd_mid is False

    # DP (rho=2.2), no dedup -> f* = 1 - 1/2.2 ~= 0.5455
    tcf_dp = TaskConfig(st=None, gts=None, output_dir=tmp_path, mode="single", optim=27)
    rc_dp = Reconciler(tcf_dp, GranLogger.dummy())
    hd_dp_50, f_dp = rc_dp._pairwise_high_demand(50, 100, gts_4)
    hd_dp_60, _ = rc_dp._pairwise_high_demand(60, 100, gts_4)
    assert abs(f_dp - (1.0 - 1.0 / MAP_OVERHEAD_DP)) < 1e-9
    assert hd_dp_50 is False and hd_dp_60 is True

    # 3. Precise AUTO_COST check inside run_sweep() for engine 'auto'
    st = SmrtTree(newick="((a,b),(c,d));", frmt=1)
    gt_str = "((1_a,1_c),(2_a,1_d));"
    outputs = {}
    for mode_lbl, fake_costs in (("normal_sweep", {'hybrid_score_ms': 1.0, 'pw_1pass_ms': 100.0}),
                                 ("auto_1pass",   {'hybrid_score_ms': 80.0, 'pw_1pass_ms': 100.0})):
        out = tmp_path / mode_lbl
        out.mkdir()
        reg = NameRegistry()
        st_c = st.copy()
        gts = {0: SmrtTree(tree_obj=Tree(gt_str, format=0))}
        tcf = TaskConfig(st=st_c, gts=gts, output_dir=out, mode="single",
                         optim=31, auto_route=True, group_cap=8, n_best=10)
        lg = GranLogger(out / "grandma.log", verbosity=0)
        mm = MulTreeManager(tcf, st_c, lg)
        gm = GeneTreeManager(tcf, lg, num_processes=1, pickle_action="clean")
        orig_route = gm.route_by_sweep_work
        def _route_with_costs(*a, _fc=fake_costs, _orig=orig_route, **kw):
            res_h = _orig(*a, **kw)
            gm.last_route_costs = dict(_fc)
            return res_h
        gm.route_by_sweep_work = _route_with_costs
        rc = Reconciler(tcf, lg, num_processes=1, pickle_action="clean")
        mt_space, *_ = mm.index("model", False, False, sweep_mode=True)
        res = rc.run_sweep(mt_space, st_c, gts, reg, gm, mm)
        outputs[mode_lbl] = (
            res.sorted_scores,
            (out / "grandma-scores.txt").read_text(),
            (out / "grandma-detailed.txt").read_text(),
            (out / "grandma.log").read_text(),
        )

    assert "adaptive high map demand" not in outputs["normal_sweep"][3]
    assert "adaptive high map demand" in outputs["auto_1pass"][3]
    assert outputs["normal_sweep"][0] == outputs["auto_1pass"][0]
    _score_cols = lambda txt: [tuple(l.split("\t")[:4]) for l in txt.splitlines()[1:] if l.strip()]
    assert _score_cols(outputs["normal_sweep"][1]) == _score_cols(outputs["auto_1pass"][1])
    assert outputs["normal_sweep"][2] == outputs["auto_1pass"][2]


def test_polsolver_exact_against_brute_force_and_large_polytomies(tmp_path):
    """PolytomySolver (grandma.polsolver / TreeLoader.resolve_polytomies_by_recon) must
    match exhaustive brute force over all (2d-3)!! topologies across leaf & internal-node
    mappings and arbitrary (dup, loss) weights, handle nested & large polytomies (d=120),
    and integrate cleanly through TreeLoader.gene_trees(-r best)."""
    import itertools
    import random
    from grandma.core import PairwiseRecon
    from grandma.polsolver import resolve_polytomies

    rng = random.Random(123)

    def rand_st(n_taxa):
        nodes = [Tree(name=f"S{i}") for i in range(n_taxa)]
        while len(nodes) > 1:
            a, b = rng.sample(range(len(nodes)), 2)
            p = Tree()
            p.add_child(nodes[a]); p.add_child(nodes[b])
            nodes = [x for k, x in enumerate(nodes) if k not in (a, b)] + [p]
        return nodes[0]

    def clade_for(sn, ctr):
        if sn.is_leaf():
            ctr[0] += 1
            return Tree(name=f"g{ctr[0]}_{sn.name}")
        l1 = rng.choice(list(sn.children[0].iter_leaves()))
        l2 = rng.choice(list(sn.children[1].iter_leaves()))
        t = Tree()
        ctr[0] += 1; t.add_child(Tree(name=f"g{ctr[0]}_{l1.name}"))
        ctr[0] += 1; t.add_child(Tree(name=f"g{ctr[0]}_{l2.name}"))
        return t

    def all_bin(idxs):
        if len(idxs) == 1: return [idxs[0]]
        if len(idxs) == 2: return [(idxs[0], idxs[1])]
        out = []
        f, rest = idxs[0], idxs[1:]
        for sz in range(len(rest)):
            for lr in itertools.combinations(rest, sz):
                l = [f] + list(lr); ls = set(l)
                r = [x for x in rest if x not in ls]
                for lt in all_bin(l):
                    for rt in all_bin(r):
                        out.append((lt, rt))
        return out

    def mat(spec, chs):
        if isinstance(spec, int): return chs[spec].copy()
        n = Tree(); n.add_child(mat(spec[0], chs)); n.add_child(mat(spec[1], chs)); return n

    # 1. Exhaustive brute-force parity for d in {3, 4, 5}, mixed internal mappings, 5 weight pairs
    for trial in range(12):
        st = SmrtTree(tree_obj=rand_st(rng.randint(4, 10)))
        reg = NameRegistry()
        st.make_lca(reg)
        pool = list(st.ete_tree.traverse())
        for d in (3, 4, 5):
            chosen = [rng.choice(pool) for _ in range(d)]
            ctr = [0]
            chs = [clade_for(sn, ctr) for sn in chosen]
            for cd, cl in ((1, 1), (3, 1), (1, 3), (0, 1), (1, 0)):
                pr = PairwiseRecon(cd, cl, True)
                gt = Tree()
                for c in chs:
                    gt.add_child(c.copy())
                TreeLoader.resolve_polytomies_by_recon(gt, st, (cd, cl), reg)
                assert all(len(n.children) in (0, 2) for n in gt.traverse())
                gw = SmrtTree(tree_obj=gt); gw.make_flat(reg)
                pol_sc, _ = pr.reconcile_sl(gw.flat_tree, st.flat_tree, registry=reg)

                bf_sc = float("inf")
                for topo in all_bin(list(range(d))):
                    tw = SmrtTree(tree_obj=mat(topo, chs)); tw.make_flat(reg)
                    sc, _ = pr.reconcile_sl(tw.flat_tree, st.flat_tree, registry=reg)
                    if sc < bf_sc: bf_sc = sc
                assert pol_sc == bf_sc

    # 2. Nested polytomies + large polytomy (d=120) + identical-species paralog cluster (d=50)
    st20 = SmrtTree(tree_obj=rand_st(20))
    leaves20 = list(st20.ete_tree.iter_leaves())
    gt_big = Tree()
    nested = Tree()
    for i in range(25):
        nested.add_child(Tree(name=f"n{i}_{rng.choice(leaves20).name}"))
    gt_big.add_child(nested)
    for i in range(120):
        gt_big.add_child(Tree(name=f"b{i}_{rng.choice(leaves20).name}"))
    orig_leaves = set(gt_big.iter_leaf_names())
    resolve_polytomies(gt_big, st20, (2, 1))
    assert set(gt_big.iter_leaf_names()) == orig_leaves
    assert all(len(n.children) in (0, 2) for n in gt_big.traverse())

    # Paralog-only cluster (50 copies of same species) + extreme d=1500 stress + zero-cost weights
    gt_para = Tree()
    for i in range(50):
        gt_para.add_child(Tree(name=f"p{i}_{leaves20[0].name}"))
    cost_para = resolve_polytomies(gt_para, st20, (2, 1))
    assert cost_para == 49 * 2.0
    assert all(len(n.children) in (0, 2) for n in gt_para.traverse())

    # Deep caterpillar species tree (1200 taxa) + d=1200 polytomy: verifies zero RecursionError
    cat = Tree(name="T0")
    for i in range(1, 1200):
        p = Tree()
        p.add_child(cat)
        p.add_child(Tree(name=f"T{i}"))
        cat = p
    st_cat = SmrtTree(tree_obj=cat)
    gt_cat = Tree()
    for i in range(1200):
        gt_cat.add_child(Tree(name=f"g{i}_T{i}"))
    cost_cat = resolve_polytomies(gt_cat, st_cat, (1, 1))
    assert cost_cat == 0.0
    assert all(len(n.children) in (0, 2) for n in gt_cat.traverse())
    assert len(list(gt_cat.iter_leaves())) == 1200

    # Zero-cost edge case (0, 0) must still produce a valid binary tree preserving all leaves
    gt_zero = Tree("(1_A,1_B,1_C,2_A,2_B);", format=1)
    st_e2e = SmrtTree(newick="(((A,B),C),(D,E));", frmt=1)
    assert resolve_polytomies(gt_zero, st_e2e, (0, 0)) == 0.0
    assert all(len(n.children) in (0, 2) for n in gt_zero.traverse())
    assert set(gt_zero.iter_leaf_names()) == {"1_A", "1_B", "1_C", "2_A", "2_B"}

    # 3. End-to-end TreeLoader.gene_trees with repair='best' on raw polytomic Newick
    #    (rooted gene tree with an internal 5-way polytomy; exact optimal score = 1 dup + 0 losses = 1)
    reg_e2e = NameRegistry()
    st_e2e.make_lca(reg_e2e)
    poly_nwk = "((1_A,1_B,1_C,2_A,2_B),(1_D,1_E));"
    tcf = TaskConfig(st=st_e2e, gts=poly_nwk, output_dir=tmp_path, mode="single", repair="best", weights=(1, 1))
    gts_loaded = TreeLoader.gene_trees(tcf, GranLogger(tmp_path / "r.log", verbosity=0), st_e2e, registry=reg_e2e)
    assert len(gts_loaded) == 1
    gts_loaded[0].assert_topology
    gts_loaded[0].make_flat(reg_e2e)
    sc_e2e, _ = PairwiseRecon(1, 1, True).reconcile_sl(gts_loaded[0].flat_tree, st_e2e.flat_tree, registry=reg_e2e)
    assert sc_e2e == 1


def test_polsolver_joint_root_and_resolve_exact_for_unrooted_and_star_trees(tmp_path):
    """Exact joint rooting + polytomy resolution (root_and_resolve / TreeLoader.root_by_recon)
    handles star/root polytomies (deg >= 4) and unrooted non-binary trees identically to
    exhaustive brute force over all rooted binary refinements."""
    import random
    from itertools import combinations
    from ete3 import Tree
    from grandma.config import TaskConfig
    from grandma.core import PairwiseRecon
    from grandma.logger import GranLogger
    from grandma.models import NameRegistry, SmrtTree
    from grandma.ops import TreeLoader
    from grandma.polsolver import root_and_resolve, score_with_polsolver

    # 1. End-to-end star/root polytomy (deg=7) via TreeLoader.gene_trees(repair='best'):
    #    Optimal rooted binary tree has non-singleton root split {A,B,C,A2,B2}|{D,E} with score = 1.
    #    Edge-only rooting could NEVER reach score 1 (forced a single-leaf outgroup).
    st_e2e = SmrtTree(newick="(((A,B),C),(D,E));", frmt=1)
    reg_e2e = NameRegistry()
    st_e2e.make_lca(reg_e2e)

    star_nwk = "(1_A,1_B,1_C,1_D,1_E,2_A,2_B);"
    tcf = TaskConfig(st=st_e2e, gts=star_nwk, output_dir=tmp_path, mode="single", repair="best", weights=(1, 1))
    gts = TreeLoader.gene_trees(tcf, GranLogger(tmp_path / "star.log", verbosity=0), st_e2e, registry=reg_e2e)
    assert len(gts) == 1
    gts[0].assert_topology
    gts[0].make_flat(reg_e2e)
    sc_star, _ = PairwiseRecon(1, 1, True).reconcile_sl(gts[0].flat_tree, st_e2e.flat_tree, registry=reg_e2e)
    assert sc_star == 1

    # 2. Unrooted tree with internal degree-5 polytomy where optimal root is inside the internal polytomy
    unr_nwk = "(1_A,1_B,(1_C,1_D,1_E,2_A,2_B));"
    tcf2 = TaskConfig(st=st_e2e, gts=unr_nwk, output_dir=tmp_path, mode="single", repair="best", weights=(1, 1))
    gts2 = TreeLoader.gene_trees(tcf2, GranLogger(tmp_path / "unr.log", verbosity=0), st_e2e, registry=reg_e2e)
    assert len(gts2) == 1
    gts2[0].assert_topology
    gts2[0].make_flat(reg_e2e)
    sc_unr, _ = PairwiseRecon(1, 1, True).reconcile_sl(gts2[0].flat_tree, st_e2e.flat_tree, registry=reg_e2e)
    # 1_A and 1_B are already sisters -> optimal resolution is (((1_A,1_B),(2_A,2_B)),1_C),(1_D,1_E) -> score = 1!
    assert sc_unr == 1

    # 3. Exhaustive brute-force parity on 30 random unrooted non-binary trees (n=5, 105 topologies) x 2 weights
    rng = random.Random(31415)

    def all_bin(items):
        if len(items) == 1:
            yield items[0]; return
        if len(items) == 2:
            yield (items[0], items[1]); return
        n = len(items)
        for r in range(1, n):
            for lidx in combinations(range(n), r):
                if 0 not in lidx: continue
                ls = set(lidx)
                for lt in all_bin([items[i] for i in lidx]):
                    for rt in all_bin([items[i] for i in range(n) if i not in ls]):
                        yield (lt, rt)

    def mat(topo):
        if isinstance(topo, str): return Tree(name=topo)
        t = Tree(); t.add_child(mat(topo[0])); t.add_child(mat(topo[1])); return t

    def splits(t):
        al = frozenset(t.iter_leaf_names())
        out = set()
        for n in t.traverse():
            if n.is_root() or n.is_leaf(): continue
            s = frozenset(n.iter_leaf_names()); o = al - s
            if len(s) >= 2 and len(o) >= 2:
                out.add(min(s, o, key=lambda x: (len(x), sorted(x))))
        return out

    def rand_st(n):
        nodes = [Tree(name=f"S{i}") for i in range(n)]
        while len(nodes) > 1:
            a = nodes.pop(rng.randrange(len(nodes)))
            b = nodes.pop(rng.randrange(len(nodes)))
            p = Tree(); p.add_child(a); p.add_child(b); nodes.append(p)
        return nodes[0]

    topos5 = list(all_bin([f"g{i}" for i in range(5)]))
    for _ in range(30):
        st_t = rand_st(rng.randint(3, 6))
        st = SmrtTree(tree_obj=st_t); reg = NameRegistry(); st.make_lca(reg)
        sp_names = [l.name for l in st_t.iter_leaves()]
        nmap = {f"g{i}": f"g{i}_{rng.choice(sp_names)}" for i in range(5)}

        base = mat(rng.choice(topos5))
        for l in base.iter_leaves(): l.name = nmap[l.name]
        base.unroot()
        internals = [n for n in base.traverse() if not n.is_root() and not n.is_leaf()]
        for cn in rng.sample(internals, rng.randint(1, len(internals))):
            cn.delete(prevent_nondicotomic=False)
        req = splits(base)

        for w in [(1, 1), (2, 1)]:
            pr = PairwiseRecon(w[0], w[1], True)
            bf_min = float("inf")
            for tp in topos5:
                c = mat(tp)
                for l in c.iter_leaves(): l.name = nmap[l.name]
                if not req.issubset(splits(c)): continue
                cw = SmrtTree(tree_obj=c); cw.make_flat(reg)
                sc, _ = pr.reconcile_sl(cw.flat_tree, st.flat_tree, registry=reg)
                if sc < bf_min: bf_min = sc

            gt_work = base.copy()
            alg_sc = root_and_resolve(gt_work, st, w)
            assert all(len(n.children) in (0, 2) for n in gt_work.traverse())
            assert req.issubset(splits(gt_work))
            assert score_with_polsolver(gt_work, st, w) == alg_sc
            gw = SmrtTree(tree_obj=gt_work); gw.make_flat(reg)
            real_sc, _ = pr.reconcile_sl(gw.flat_tree, st.flat_tree, registry=reg)
            assert alg_sc == real_sc == bf_min

    # 4. Dominated-edge pruning performance check: d=200 star tree evaluates only 1 candidate
    st20 = SmrtTree(tree_obj=rand_st(20))
    lvs20 = [l.name for l in st20.ete_tree.iter_leaves()]
    star200 = Tree()
    for i in range(200):
        star200.add_child(Tree(name=f"x{i}_{rng.choice(lvs20)}"))
    sc200 = root_and_resolve(star200, st20, (1, 1))
    assert all(len(n.children) in (0, 2) for n in star200.traverse())
    assert len(list(star200.iter_leaves())) == 200
    assert sc200 == score_with_polsolver(star200, st20, (1, 1))


def test_enewick_output_st_compliance_and_roundtrip(tmp_path):
    """eNewick (#H) serialization complies with input ST backbone (even under mutual grafts,
    autopolyploidy, and nested events) and round-trips losslessly through -m st-only."""
    from ete3 import Tree
    from grandma.main import main
    from grandma.models import SmrtTree
    from grandma.recover import tree_canon

    def _strip_refs(en_str: str) -> Tree:
        t = Tree(en_str, format=1)
        for l in list(t.iter_leaves()):
            if l.name.startswith("#"):
                l.detach()
        changed = True
        while changed:
            changed = False
            for n in list(t.traverse("postorder")):
                if not n.is_root() and not n.children and (not n.name or n.name.startswith("#")):
                    n.detach(); changed = True
        while len(t.children) == 1 and not t.is_leaf():
            c = t.children[0].detach(); t.children = []
            for gc in list(c.children): t.add_child(gc.detach())
            t.name = c.name if c.is_leaf() else ""
        for n in list(t.traverse("postorder")):
            if not n.is_root() and len(n.children) == 1:
                n.delete(prevent_nondicotomic=False)
            elif not n.is_leaf():
                n.name = ""
        return t

    # 1. Mutual graft torture case: ST = ((A,C),(B,D)), B grafted onto A AND A grafted onto B
    st_mut = Tree("((A,C),(B,D));", format=1)
    mt_mut = SmrtTree(newick="(((A,B|1.1),C),((B,A|2.1),D));", frmt=1)
    en_mut = mt_mut.to_enewick()
    assert tree_canon(SmrtTree.unfold_enewick(en_mut)) == tree_canon(mt_mut.ete_tree)
    assert tree_canon(_strip_refs(en_mut)) == tree_canon(st_mut)

    # 2. Nested autopolyploidy + allopolyploidy: ST = ((A,B),C)
    st_auto = Tree("((A,B),C);", format=1)
    mt_auto = SmrtTree(newick="(((A,A|0.1),B),(C,(A|1.1,A|1.2)));", frmt=1)
    en_auto = mt_auto.to_enewick()
    assert tree_canon(SmrtTree.unfold_enewick(en_auto)) == tree_canon(mt_auto.ete_tree)
    assert tree_canon(_strip_refs(en_auto)) == tree_canon(st_auto)

    # 3. 0-event ST emits clean Newick without #H
    st_plain = SmrtTree(newick="((A,B),(C,D));", frmt=1)
    assert "#" not in st_plain.to_enewick()
    assert tree_canon(Tree(st_plain.to_enewick(), format=1)) == tree_canon(st_plain.ete_tree)

    # 4. Validation catches cyclic and undefined #H references
    for bad in ("((#H1,A)#H1,B);", "((A,B),(C,#H9));"):
        try:
            SmrtTree.unfold_enewick(bad)
            raise AssertionError(f"Expected ValueError for {bad}")
        except ValueError:
            pass

    # 5. End-to-end round-trip on data/example/notw: single & serial -> -m st-only
    ds = Path(__file__).resolve().parent.parent / "data" / "example" / "notw"
    st_orig = Tree((ds / "species_tree.tre").read_text().strip(), format=1)
    for mode in ("single", "serial"):
        out = tmp_path / mode
        main(["-s", str(ds / "species_tree.tre"), "-g", str(ds / "gene_trees.tre"),
              "-o", str(out), "-m", mode, "-v", "0"], return_results=True)
        en_file = out / "final_enriched_newick.tre"
        assert en_file.is_file()
        en_str = en_file.read_text().strip()
        assert "#H1" in en_str
        assert tree_canon(_strip_refs(en_str)) == tree_canon(st_orig)
        rt_out = tmp_path / f"{mode}_rt"
        main(["-s", str(en_file), "-g", str(ds / "gene_trees.tre"),
              "-o", str(rt_out), "-m", "st-only", "-v", "0"], return_results=True)
        mul1 = Tree((out / "final_multree.tre").read_text().strip(), format=1)
        mul2 = Tree((rt_out / "final_multree.tre").read_text().strip(), format=1)
        assert tree_canon(mul1) == tree_canon(mul2)


def test_beam_off_suppresses_beam_outputs_and_logging_cleanup(tmp_path):
    """When beam search is off (-n 1), beam_tracker.json, best_history.json, and multiverse_*.png
    must not be written and beam/universe headers must not be logged; when beam is on (-n 2),
    they must all be produced. Also checks clean inter-task logging and no duplicate filtered writes."""
    from grandma.main import main
    ds = Path(__file__).resolve().parent.parent / "data" / "example" / "notw"

    # Beam OFF (-m serial -n 1)
    off_dir = tmp_path / "serial_off"
    main(["-s", str(ds / "species_tree.tre"), "-g", str(ds / "gene_trees.tre"),
          "-o", str(off_dir), "-m", "serial", "-n", "1", "-v", "0"], return_results=True)
    for unwanted in ("beam_tracker.json", "best_history.json", "multiverse_evolution.png", "multiverse_rankings.png"):
        assert not (off_dir / unwanted).exists(), f"Unexpected beam file when beam is off: {unwanted}"
    log_off = (off_dir / "grandma.log").read_text()
    assert "Beam search:" in log_off and "Off (greedy: 1 MT/task)" in log_off
    assert "[Not Implemented Yet]" not in log_off
    assert "(inf mode)" not in log_off
    assert "BEAM / UNIVERSE EVALUATION:" not in log_off
    assert "FINAL TREE (eNewick):" in log_off
    assert "Depth 0 complete:" in log_off
    # Depth 1 has multi-MTs: must write filtered gene trees only once per task (not twice!)
    task1_log = (off_dir / "1.0" / "output" / "grandma.log").read_text()
    assert task1_log.count("Writing filtered gene trees to file") == 1

    # Beam ON (-m serial -n 2)
    on_dir = tmp_path / "serial_on"
    main(["-s", str(ds / "species_tree.tre"), "-g", str(ds / "gene_trees.tre"),
          "-o", str(on_dir), "-m", "serial", "-n", "2", "-v", "0"], return_results=True)
    for expected in ("beam_tracker.json", "best_history.json", "multiverse_evolution.png"):
        assert (on_dir / expected).exists(), f"Missing beam file when beam is on: {expected}"
    log_on = (on_dir / "grandma.log").read_text()
    assert "Beam search:" in log_on and "On (MTs/task: 2;" in log_on
    assert "BEAM / UNIVERSE EVALUATION:" in log_on


def test_recovery_maximal_peeling_and_prep_step_table(tmp_path):
    """RecoveryPlan.from_tree peels only maximal repeated subtrees (eliminating 2^k chimeric
    sub-clade peels), and _load_mul_input logs a formatted step/benchmark table."""
    from ete3 import Tree
    from grandma.main import main
    from grandma.models import SmrtTree
    from grandma.recover import RecoveryPlan, tree_canon

    # 1. Single allopolyploid event duplicating a 4-leaf clade ((w,x),(y,z)):
    #    must yield exactly 2 backbones (not 2^4 = 16), 1 graft, 3 intermediate trees.
    en_1ev = "(((e,f),a),((((((w,x),(y,z))#H1,b),c),d),#H1));"
    mt_1ev = SmrtTree.unfold_enewick(en_1ev)
    plan = RecoveryPlan.from_tree(mt_1ev)
    assert len(plan.backbones) == 2, f"Expected 2 backbones, got {len(plan.backbones)}"
    assert plan.n_events == (1, 1), f"Expected (1, 1) events, got {plan.n_events}"
    assert len(plan.nodes) == 3, f"Expected 3 DAG trees, got {len(plan.nodes)}"

    # 2. Nested 2-event MUL-tree (4-leaf clade copied, then 2-leaf sub-clade copied again):
    #    exact original ST must remain among the recovered backbones with <=2 grafts.
    st_2ev = Tree("(((e,f),a),(((((w,x),(y,z)),b),c),d));", format=1)
    mt_2ev = Tree("(((e,f),(a,(w,x))),((((((w,x),(y,z)),b),c),d),((w,x),(y,z))));", format=1)
    plan2 = RecoveryPlan.from_tree(mt_2ev)
    assert tree_canon(st_2ev) in plan2.backbones
    assert plan2.n_events[0] == 2

    # 3. End-to-end -m st-only --bench from eNewick:
    #    verifies formatted PREPARING INPUT MUL-TREE / NETWORK table, prep benchmarks file,
    #    real Species tree input path (not Memory object), and zero spurious warnings.
    ds = Path(__file__).resolve().parent.parent / "data" / "example" / "inpd"
    en_file = tmp_path / "inpd_net.tre"
    en_file.write_text(en_1ev + "\n")
    out_dir = tmp_path / "from_mt_bench"
    main(["-s", str(en_file), "-g", str(ds / "gene_trees.tre"),
          "-o", str(out_dir), "-m", "st-only", "--bench", "-v", "0"], return_results=True)
    log = (out_dir / "grandma.log").read_text()
    assert f"Species tree input:                   {en_file}" in log
    assert "--- PREPARING INPUT MUL-TREE / NETWORK ---" in log
    assert "Current step" in log and "Step time (s)" in log
    assert "Decomposing input MUL-tree" in log
    assert "Scoring candidate backbones" in log
    assert "1 graft(s) per decomposition, 2 possible backbone(s), 3 intermediate trees." in log
    assert "[WARNING]" not in log
    bench_file = out_dir / "grandma-prep-benchmarks.txt"
    assert bench_file.is_file()
    bench_txt = bench_file.read_text()
    for step_name in ("Reading species tree", "Decomposing input MUL-tree", "Scoring candidate backbones"):
        assert step_name in bench_txt


def test_recover_exact_astar_blocks_beam_and_maximal_toggle():
    """Verifies RecoveryPlan.from_tree Exact Prime-Block A*, canonical symmetry breaking,
    upward graft reachability, autopolyploidy/nested blocks, maximal_only=False toggle,
    and Tier-2 Beam-A* fallback."""
    import random
    from ete3 import Tree
    from grandma.models import SmrtTree
    from grandma.recover import RecoveryPlan, backbone_tree, tree_canon

    def _can_reach_target_upward(plan: RecoveryPlan, bb_canon: str) -> bool:
        """BFS upward from a backbone using plan.candidates() + uniquely tagged SmrtTrees
        (mirroring GRANDMA's relabeling) to confirm exact reachability to plan.target."""
        from collections import deque
        seen = {bb_canon}
        q = deque([(bb_canon, SmrtTree(tree_obj=backbone_tree(bb_canon)))])
        step_id = 0
        while q:
            cur, t_sm = q.popleft()
            if cur == plan.target:
                return True
            for h1, h2 in plan.candidates(t_sm.ete_tree):
                mt_w, _h1o, hx = t_sm.to_multi_mul_tree(h1, [h2])
                if mt_w is None or not hx:
                    continue
                step_id += 1
                t_nxt = mt_w.ete_tree.copy()
                for n in t_nxt.traverse():
                    if "*" in n.name:
                        n.name = n.name.replace("*", f"|{step_id}.1")
                sm_nxt = SmrtTree(tree_obj=t_nxt)
                nxt = tree_canon(sm_nxt.ete_tree)
                if nxt in plan.nodes and nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, sm_nxt))
        return False

    # 1. 0-event singly-labelled tree
    sl = Tree("((A,B),(C,D));", format=1)
    p0 = RecoveryPlan.from_tree(sl)
    assert p0.n_events == (0, 0) and p0.backbones == (tree_canon(sl),) and not p0.is_heuristic

    # 2. Autopolyploidy, internal autopolyploidy, nested auto+allo, and nested species-closed blocks
    special_cases = [
        ("((a,b),(a,b));", 1, {"(a,b)"}),
        ("(((a,b),(a,b)),c);", 1, {"((a,b),c)"}),
        ("(((a,a),b),((a,a),c));", 2, {"((a,b),c)", "((a,c),b)"}),
        ("(((((x,y),(x,y)),a),b),a);", 2, {"(((x,y),a),b)", "(((x,y),b),a)"}),
    ]
    for nwk, exp_k, exp_bbs in special_cases:
        exp_canon = {tree_canon(Tree(s + ";", format=1)) for s in exp_bbs}
        p = RecoveryPlan.from_tree(Tree(nwk, format=1))
        assert not p.is_heuristic
        assert p.n_events == (exp_k, exp_k), f"{nwk}: expected k*={exp_k}, got {p.n_events}"
        assert p.backbone_set == exp_canon, f"{nwk}: expected {exp_canon}, got {p.backbone_set}"
        for b in p.backbones:
            assert _can_reach_target_upward(p, b), f"{nwk}: backbone {b} cannot reach target upward"

    # 3. maximal_only=True vs maximal_only=False toggle on 4-leaf duplicated clade
    en_1ev = "(((e,f),a),((((((w,x),(y,z))#H1,b),c),d),#H1));"
    mt_1ev = SmrtTree.unfold_enewick(en_1ev)
    p_max = RecoveryPlan.from_tree(mt_1ev, maximal_only=True)
    p_all = RecoveryPlan.from_tree(mt_1ev, maximal_only=False)
    assert len(p_max.backbones) == 2 and p_max.n_events == (1, 1) and len(p_max.nodes) == 3
    assert len(p_all.backbones) == 16 and p_all.n_events == (1, 4) and len(p_all.nodes) == 81

    # 4. Exact parity vs full BFS on 40 random k=1..3 MUL-trees + upward reachability
    rng = random.Random(2026)

    def _rand_st(n):
        nodes = [Tree(name=f"S{i}") for i in range(n)]
        while len(nodes) > 1:
            a = nodes.pop(rng.randrange(len(nodes)))
            b = nodes.pop(rng.randrange(len(nodes)))
            pr = Tree(); pr.add_child(a); pr.add_child(b); nodes.append(pr)
        return nodes[0]

    def _graft(t):
        t = t.copy()
        y = rng.choice([n for n in t.traverse() if not n.is_root()])
        ins = set(y.iter_descendants())
        s = rng.choice([n for n in t.traverse() if n not in ins])
        cp = y.copy(); pr = Tree()
        if s.is_root():
            pr.add_child(s); pr.add_child(cp); return pr
        par = s.up; s.detach(); pr.add_child(s); pr.add_child(cp); par.add_child(pr)
        return t

    for _ in range(40):
        mt = _rand_st(rng.randint(4, 8))
        for _ in range(rng.randint(1, 3)):
            mt = _graft(mt)
        p_astar = RecoveryPlan.from_tree(mt, maximal_only=True, min_events_only=True)
        p_bfs = RecoveryPlan.from_tree(mt, maximal_only=True, min_events_only=False)
        assert not p_astar.is_heuristic
        assert p_astar.n_events == (p_bfs.n_events[0], p_bfs.n_events[0])
        assert p_astar.backbone_set.issubset(p_bfs.backbone_set)
        for b in p_astar.backbones[:4]:
            assert _can_reach_target_upward(p_astar, b)

    # 5. Canonical block-order symmetry breaking on a 6-event disjoint MUL-tree (3^6 = 729 unfactorized)
    blks = [f"((((T{i}_0,T{i}_1),T{i}_2),T{i}_3),(T{i}_0,T{i}_1))" for i in range(6)]
    t6_str = blks[0]
    for b in blks[1:]:
        t6_str = f"({t6_str},{b})"
    p6 = RecoveryPlan.from_tree(Tree(t6_str + ";", format=1))
    assert not p6.is_heuristic
    assert p6.n_events == (6, 6)
    assert len(p6.backbones) == 64
    assert len(p6.nodes) < 200  # canonical block order avoids 3^6 = 729 interleavings
    assert _can_reach_target_upward(p6, p6.backbones[0])

    # 6. Tier-2 Beam-A* fallback triggers cleanly when max_nodes is tight, and stays reachable upward
    p_beam = RecoveryPlan.from_tree(Tree(t6_str + ";", format=1), max_nodes=10, beam_width=16)
    assert p_beam.is_heuristic
    assert p_beam.n_events == (6, 6)
    assert len(p_beam.backbones) >= 1
    assert _can_reach_target_upward(p_beam, p_beam.backbones[0])


def test_post_run_assess_backbone_end_to_end(tmp_path):
    """End-to-end verification of --assess-backbone across chimeric ST recovery, re-run
    confirmation, 0-event skip, --repair best + -q harmonic, split mode, and MUL-tree recovery."""
    from ete3 import Tree
    from grandma.main import main
    from grandma.recover import tree_canon

    # Case A: Chimeric input ST ((e,f),((((x,y),b),c),(d,z))) where true hybrid clade is ((x,y),z)
    wrong_st = "((e,f),((((x,y),b),c),(d,z)));"
    true_st1 = "((e,f),(((((x,y),z),b),c),d));"
    true_mt = "((e,f),(((((x,y),z),b),c),(d,((x,y),z))));"
    gts = (
        ["((1_e,1_f),((((((1_x,1_y),1_z),1_b),1_c),(1_d,((2_x,2_y),2_z)))));"] * 15
        + ["((1_e,1_f),((((1_x,1_y),1_b),1_c),(1_d,1_z)));"] * 10
        + ["((1_e,1_f),(((((1_x,1_y),1_z),1_b),1_c),1_d));"] * 3
        + ["((1_e,1_f),((1_b,1_c),(1_d,((1_x,1_y),1_z))));"] * 2
    )
    st_f = tmp_path / "wrong_st.tre"
    gt_f = tmp_path / "gts.tre"
    st_f.write_text(wrong_st + "\n")
    gt_f.write_text("\n".join(gts) + "\n")

    out_wrong = tmp_path / "wrong_run"
    res1 = main(["-s", str(st_f), "-g", str(gt_f), "-o", str(out_wrong),
                 "-m", "full", "--assess-backbone", "-v", "0"], return_results=True)
    ba1 = res1["backbone_assessment"]
    assert ba1 is not None and ba1["status"] == "ok"
    assert ba1["verdict"] == "BETTER_BACKBONE_FOUND"
    assert ba1["best_backbone_score"] < ba1["input_st_score"]
    assert ba1["alt_backbone_file"] is not None and ba1["alt_backbone_file"].is_file()
    assert ba1["report_file"].is_file()
    assert tree_canon(Tree(ba1["alt_backbone_file"].read_text().strip(), format=1)) == tree_canon(Tree(true_st1, format=1))
    log1 = (out_wrong / "grandma.log").read_text()
    assert "Post-run backbone assessment:" in log1 and "On" in log1
    assert "--- POST-RUN BACKBONE ASSESSMENT ---" in log1
    assert "Consider re-running GRANDMA with -s" in log1

    # Re-run GRANDMA from the suggested alt-backbone.tre -> recovers exact 1-event true MUL-tree!
    out_fixed = tmp_path / "fixed_run"
    res2 = main(["-s", str(ba1["alt_backbone_file"]), "-g", str(gt_f), "-o", str(out_fixed),
                 "-m", "full", "--assess-backbone", "-v", "0"], return_results=True)
    assert tree_canon(res2["final_tree"].ete_tree) == tree_canon(Tree(true_mt, format=1))
    ba2 = res2["backbone_assessment"]
    assert ba2["status"] == "ok" and ba2["verdict"] == "INPUT_ST_CONSISTENT"
    assert ba2["min_events"] == 1 and ba2["inferred_events"] == 1
    assert ba2["alt_backbone_file"] is None

    # Case B: 0-event run skips cleanly
    sl_gt = tmp_path / "sl_gts.tre"
    sl_gt.write_text("((1_e,1_f),(((((1_x,1_y),1_z),1_b),1_c),1_d));\n" * 5)
    out_zero = tmp_path / "zero_ev"
    res_z = main(["-s", str(ba1["alt_backbone_file"]), "-g", str(sl_gt), "-o", str(out_zero),
                  "-m", "single", "--assess-backbone", "-v", "0"], return_results=True)
    assert res_z["backbone_assessment"]["status"] == "skipped_singly_labelled"

    # Case C: --repair best + -q harmonic + --assess-backbone on unrooted/polytomic GTs
    poly_gt = tmp_path / "poly_gts.tre"
    poly_gt.write_text("(1_e,1_f,((((1_x,1_y,1_z),1_b),1_c),(1_d,((2_x,2_y),2_z))));\n" * 5)
    out_rep = tmp_path / "repair_assess"
    res_r = main(["-s", str(ba1["alt_backbone_file"]), "-g", str(poly_gt), "-o", str(out_rep),
                  "-m", "single", "-r", "best", "-q", "harmonic", "--assess-backbone", "-v", "0"],
                 return_results=True)
    assert res_r["backbone_assessment"]["status"] == "ok"

    # Case D: split mode + --assess-backbone on data/example/notw
    ds = Path(__file__).resolve().parent.parent / "data" / "example" / "notw"
    out_sp = tmp_path / "split_assess"
    res_sp = main(["-s", str(ds / "species_tree.tre"), "-g", str(ds / "gene_trees.tre"),
                   "-o", str(out_sp), "-m", "split", "--assess-backbone", "-v", "0"], return_results=True)
    assert res_sp["backbone_assessment"]["status"] == "ok"
    assert res_sp["backbone_assessment"]["report_file"].is_file()


def test_lazy_multree_import_and_workpool_serial_fastpath(tmp_path):
    """v2.7.1: Worker-side imports must not pull in multree/matplotlib/pyvis, and
    WorkPool.map_unordered must skip spilling state pickles when running serially."""
    import os
    import subprocess
    import sys
    from grandma.parallel import WorkPool

    # 1. Fresh subprocess check: importing worker modules never loads multree/pyvis/matplotlib
    repo_root = str(Path(__file__).resolve().parent.parent)
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    probe = (
        "import sys, grandma.ops, grandma.reconcile, grandma.core; "
        "bad = [m for m in ('multree', 'pyvis', 'matplotlib') if m in sys.modules]; "
        "assert not bad, f'Unexpected heavy imports in worker path: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Worker import hygiene failed:\n{proc.stderr}"

    # 2. Serial WorkPool fast-path: zero spill pickle files created when n_procs=1 or len < min_parallel
    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()
    pool = WorkPool(n_procs=4, spill_dir=spill_dir, name="serialtest")
    try:
        out = list(pool.map_unordered(lambda st, x: st["k"] + x, [1, 2, 3],
                                      state={"k": 10}, min_parallel=10))
        assert out == [11, 12, 13]
        assert list(spill_dir.glob("*.pickle")) == [], "Serial fast-path should not spill state pickles to disk"
    finally:
        pool.cleanup()


def test_route_by_sweep_work_two_phase_exact_parity():
    """v2.7.1: Two-phase short-circuit in route_by_sweep_work (Phase 1 unpinned UB,
    Phase 2 exact pin_states on candidates only) produces identical heavy_sigs to full pinning."""
    import random
    from ete3 import Tree
    from grandma.config import TaskConfig, NO_CAP, AUTO_COST
    from grandma.core import compute_units, sweep_engine
    from grandma.logger import GranLogger
    from grandma.models import SmrtTree, NameRegistry
    from grandma.ops import GeneTreeManager, MulTreeManager

    rng = random.Random(19)
    st_ete = Tree()
    st_ete.populate(12, names_library=[f"S{i}" for i in range(12)])
    st_ete.resolve_polytomy(recursive=True)
    reg = NameRegistry()
    st = SmrtTree(newick=st_ete.write(format=9))
    st.make_lca(reg)
    st_flat = st.flat_tree

    # Mix of genuinely heavy (14-16 dispersed copies of clade species, triggering DP routing)
    # and light (0-2 copies) gene trees
    target_clade_sp = sorted(l.name for l in st_ete.get_children()[0].iter_leaves())[:3]
    gts = {}
    for g in range(30):
        t = st_ete.copy()
        for l in t.iter_leaves():
            l.name = f"g{g}_{l.name}"
        extra = rng.randint(14, 16) if g < 8 else rng.randint(0, 2)
        for k in range(extra):
            cur = list(t.iter_leaves())
            sp = target_clade_sp[k % len(target_clade_sp)] if g < 8 else rng.choice(cur).name.split("_", 1)[1]
            tgt = rng.choice(cur)
            if tgt.up is None:
                continue
            p = tgt.up
            ni = Tree()
            ni.add_child(tgt.detach())
            ni.add_child(Tree(name=f"g{g}x{k}_{sp}"))
            p.add_child(ni)
        t.resolve_polytomy(recursive=True)
        sm = SmrtTree(newick=t.write(format=9))
        sm.make_flat(reg)
        gts[g] = sm

    tcf = TaskConfig(st=st, gts=gts, optim=31, engine="routed", auto_route=True, group_cap=NO_CAP)
    log = GranLogger.dummy()
    mm = MulTreeManager(tcf, st, log)
    mt_space = mm.index("model", False, False, sweep_mode=True)[0]
    meta, single, _ = mt_space

    name_to_id = {reg.get_name(st_flat.node_to_name_id[i]): i for i in range(st_flat.num_nodes)}
    clade_ids, h_id, valid_t = {}, {}, {}
    for c_idx in single:
        h1_node, h2_nodes = meta[c_idx]
        h1_name = h1_node if isinstance(h1_node, str) else h1_node.name
        if h1_name not in clade_ids:
            clade_ids[h1_name] = {reg.get_id(l.pure) for l in st.get_node(h1_name).iter_leaves()}
            h_id[h1_name] = name_to_id[h1_name]
            valid_t[h1_name] = []
        t_node = h2_nodes[0]
        t_name = t_node if isinstance(t_node, str) else t_node.name
        valid_t[h1_name].append(name_to_id[t_name])

    gm = GeneTreeManager(tcf, log, num_processes=1)
    heavy_2phase = gm.route_by_sweep_work(gts, st_flat, clade_ids, h_id, valid_t, reg, n_mts=len(single))

    # Reference oracle: full unconditional pin_states_ over every (donor, GT)
    sw = sweep_engine(st_flat, *tcf.weights)
    k = AUTO_COST
    sw_ms = {g: 0.0 for g in gts}
    dp_ms = {g: 0.0 for g in gts}
    for h1_name, h in h_id.items():
        sp_ids, targets = clade_ids[h1_name], valid_t[h1_name]
        for g, gt in gts.items():
            units = compute_units(gt.flat_tree, sp_ids, rule=tcf.unit_rule)
            ns = [3 if (tcf.use_exact and len(u) > 1) else 2 for u in units]
            w = 1
            for x in ns:
                w *= x
            if units and targets:
                st_map, _ = sw.pin_states(gt.flat_tree, h, units, st_flat, targets)
                per_pat = 0
                for pat in set(st_map.values()):
                    r = 1
                    for i, x in enumerate(pat):
                        if x is None:
                            r *= ns[i]
                    per_pat += r
                w = min(w, per_pat)
            sw_ms[g] += k["SWEEP_PAIR"] + k["SWEEP_COMB"] * (w if units else 0)
            dp_ms[g] += len(targets) * (k["DP_MT"] + k["DP_UNIT"] * len(units) + k["COLLAPSE_MT"])
    heavy_cand = [g for g in gts if dp_ms[g] < sw_ms[g]]
    if sum(sw_ms[g] - dp_ms[g] for g in heavy_cand) <= k["BUILD_MT"] * len(single):
        heavy_cand = []
    assert heavy_2phase == set(heavy_cand), f"2-phase routing mismatch: {heavy_2phase} != {set(heavy_cand)}"
    assert len(heavy_2phase) > 0, "Stress fixture should trigger at least one heavy GT"


def test_reconcile_dp_fastpath_exact_score_and_map_parity():
    """v2.7.1: Optimized reconcile_dp (_dp_score + 0-unit + 1-leaf-unit fast paths) and
    reconcile_dp_map match Gray-code enumeration bit-for-bit across weights and exact/const modes."""
    import random
    from ete3 import Tree
    from grandma.core import PairwiseRecon, compute_groups, map_order_key
    from grandma.models import SmrtTree, NameRegistry
    from grandma.ops import MulTreeManager
    from grandma.config import TaskConfig
    from grandma.logger import GranLogger

    rng = random.Random(271)
    st_ete = Tree()
    st_ete.populate(8, names_library=[f"T{i}" for i in range(8)])
    st_ete.resolve_polytomy(recursive=True)
    reg = NameRegistry()
    st = SmrtTree(newick=st_ete.write(format=9))
    tcf = TaskConfig(st=st, gts={}, optim=27, group_cap=15)
    mts, *_ = MulTreeManager(tcf, st, GranLogger.dummy()).index("model", False, False)

    # Generate 20 diverse gene trees covering 0-unit, 1-leaf-unit, multi-leaf-unit, and root-unit cases
    gts = []
    for g in range(20):
        t = st_ete.copy()
        for l in t.iter_leaves():
            l.name = f"g{g}_{l.name}"
        for k in range(rng.randint(0, 5)):
            cur = list(t.iter_leaves())
            src, tgt = rng.choice(cur), rng.choice(cur)
            if src is tgt or tgt.up is None:
                continue
            sp = src.name.split("_", 1)[1]
            p = tgt.up
            ni = Tree()
            ni.add_child(tgt.detach())
            ni.add_child(Tree(name=f"g{g}d{k}_{sp}"))
            p.add_child(ni)
        t.resolve_polytomy(recursive=True)
        sm = SmrtTree(newick=t.write(format=9))
        sm.make_flat(reg)
        gts.append(sm)

    sample_mts = [mts[k] for k in sorted(mts) if k != 0][::max(1, len(mts) // 12)][:12]
    for md in sample_mts:
        md.mt.make_lca(reg)
    for dup_c, loss_c in [(1, 1), (2, 1), (1, 3)]:
        pr = PairwiseRecon(dup_c, loss_c, True)
        for use_exact in (False, True):
            for md in sample_mts[:6]:
                tmap = pr.build_target_map(md.mt.flat_tree, reg)
                h1s, hxs = md.get_sister_clades()
                for gt in gts:
                    gd = compute_groups(gt, md, reg, h1s, hxs, rule=1)
                    sc_enum, maps_enum = pr.reconcile_permutation(
                        gt.flat_tree, md.mt.flat_tree, reg, gd, tmap,
                        retmap=True, use_gray=True, use_exact=use_exact)
                    sc_dp = pr.reconcile_dp(gt.flat_tree, md.mt.flat_tree, gd, tmap, use_exact=use_exact)
                    assert sc_dp == sc_enum, f"DP score mismatch ({dup_c},{loss_c},exact={use_exact}): {sc_dp} != {sc_enum}"
                    sc_map, m_dp, n_dp = pr.reconcile_dp_map(
                        gt.flat_tree, md.mt.flat_tree, reg, gd, tmap, use_exact=use_exact)
                    maps_enum.sort(key=map_order_key)
                    assert sc_map == sc_enum
                    assert n_dp == len(maps_enum)
                    assert map_order_key(m_dp) == map_order_key(maps_enum[0])


def test_benchmark_report_micro_bits_ablation_and_plus3_plot():
    """v2.7.1: benchmark_report._compute_micro_bits_ablation accurately tallies +3 wins across
    all 8 macro families and distinguishes Gray-active families from pure PW DP families."""
    import importlib.util
    import pandas as pd

    mod_path = Path(__file__).resolve().parent.parent / "scripts" / "engine_regression_report.py"
    spec = importlib.util.spec_from_file_location("benchmark_report", mod_path)
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)

    # Synthetic 5-dataset matrix where +3 is strictly fastest in every Gray-active family
    ds_names = [f"ds_{i}" for i in range(5)]
    tot_rows, rec_rows = {}, {}
    for d_idx, ds in enumerate(ds_names):
        tr, rr = {}, {}
        for i in range(32):
            micro = i & 3
            # Make +3 fastest (10.0), +2 next (11.0), +1 next (12.0), +0 slowest (15.0)
            val = {0: 15.0, 1: 12.0, 2: 11.0, 3: 10.0}[micro] + 0.1 * d_idx
            tr[f"optim_{i}"] = val
            rr[f"optim_{i}"] = val * 0.5
        tot_rows[ds] = tr
        rec_rows[ds] = rr
    piv_t = pd.DataFrame.from_dict(tot_rows, orient="index")
    piv_r = pd.DataFrame.from_dict(rec_rows, orient="index")
    out = br._compute_micro_bits_ablation(piv_t, piv_r)
    assert len(out) == 10  # 8 families + 2 aggregate rows
    all8 = out[out["macro_family"] == "ALL 8 macro families"].iloc[0]
    assert int(all8["tot_best_3"]) == 40 and int(all8["n_datasets"]) == 40
    assert abs(all8["med_speedup_0_vs_3"] - 1.5) < 0.05


if __name__ == "__main__":
    tests = [
        test_run_sweep_syncs_light_and_heavy_after_multi_mt_cull,
        test_lookahead_prunes_depth_zero_and_blocks_descendants,
        test_raw_newick_gene_tree_string_and_empty_dir_file,
        test_harmonic_quota_counts_unique_species,
        test_pickle_archive_unpack_and_store_cleanup,
        test_logger_start_info_formatting,
        test_equal_spacing_generator_and_mixed_plot_metrics,
        test_runner_windows_liveness_and_peak_rss,
        test_windows_spawn_guard_preserves_exact_scores,
        test_use_dp_bit_unifies_scores_and_canonical_maps,
        test_adaptive_high_demand_thresholds_and_auto_sweep_fallback,
        test_polsolver_exact_against_brute_force_and_large_polytomies,
        test_polsolver_joint_root_and_resolve_exact_for_unrooted_and_star_trees,
        test_enewick_output_st_compliance_and_roundtrip,
        test_beam_off_suppresses_beam_outputs_and_logging_cleanup,
        test_recovery_maximal_peeling_and_prep_step_table,
        test_recover_exact_astar_blocks_beam_and_maximal_toggle,
        test_post_run_assess_backbone_end_to_end,
        test_lazy_multree_import_and_workpool_serial_fastpath,
        test_route_by_sweep_work_two_phase_exact_parity,
        test_reconcile_dp_fastpath_exact_score_and_map_parity,
        test_benchmark_report_micro_bits_ablation_and_plus3_plot,
    ]
    for fn in tests:
        with tempfile.TemporaryDirectory() as td:
            import inspect
            if "tmp_path" in inspect.signature(fn).parameters:
                fn(Path(td))
            else:
                fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} REGRESSION TESTS PASSED.")
