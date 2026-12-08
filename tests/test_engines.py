"""Reconciliation engines, scoring math, DP, routing, caps, `mswdp`, `rescore`, and `compound_additivity`."""
from __future__ import annotations

import contextlib
import io
import json
import random
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from ete3 import Tree

from conftest import EXAMPLE, grandma, scores_dict
from grandma.config import (
    AUTO_COST,
    DEFAULT_ENGINE,
    ENGINES,
    MAP_OVERHEAD_DP,
    MAP_OVERHEAD_ENUM,
    NO_CAP,
    SWEEP_TO_PW_FAST_THRESHOLD,
    TaskConfig,
)
from grandma.core import (
    ENGINE_RULE,
    MAXIMAL_RULE,
    MultiTargetSweepDP,
    PairwiseRecon,
    SpeciesIndex,
    compute_groups,
    compute_units,
    decompose_target_blocks,
    group_units,
    map_order_key,
    sweep_engine,
    unpinned_groups,
)
from grandma.logger import GranLogger
from grandma.main import Task
from grandma.models import MulTree, NameRegistry, SmrtTree
from grandma.ops import GeneTreeManager, MulTreeManager
from grandma.reconcile import Reconciler

LOG = GranLogger.dummy()


def _rand_tree(leaves: Sequence[str], rng: random.Random) -> Tree:
    nodes = [Tree(name=x) for x in leaves]
    while len(nodes) > 1:
        a = nodes.pop(rng.randrange(len(nodes)))
        b = nodes.pop(rng.randrange(len(nodes)))
        p = Tree()
        p.add_child(a)
        p.add_child(b)
        nodes.append(p)
    return nodes[0]


def _make_smrt(t: Tree) -> SmrtTree:
    idx = 1
    for n in t.traverse("postorder"):
        if not n.is_leaf():
            n.name = f"<{idx}>"
            idx += 1
    return SmrtTree(tree_obj=t)


def _gene_tree(labels: Sequence[str], rng: random.Random, reg: NameRegistry) -> SmrtTree:
    g = _make_smrt(_rand_tree(labels, rng))
    g.make_flat(reg)
    return g


def _rand_gt(species: Sequence[str], extra_from: Sequence[str], n_extra: int, rng: random.Random) -> SmrtTree:
    bag = list(species)
    for _ in range(n_extra):
        bag.append(rng.choice(extra_from))
    return _make_smrt(_rand_tree([f"g{i}_{sp}" for i, sp in enumerate(bag)], rng))


def _candidates(st: SmrtTree):
    tcf = TaskConfig(st=st, gts=None, output_dir=Path(tempfile.gettempdir()) / "engine_tests", mode="single")
    mts, *_ = MulTreeManager(tcf, st, LOG).index(nesting="model", strict_constraint=False, allow_redundant_mts=False)
    return {k: v for k, v in mts.items() if k != 0}


# ================================================================================================
# Engine `mswdp` (Unified Multi-Graft Target-Swept DP, Theorems 4.6-4.8, Prop. 4.9)
# ================================================================================================

def test_mswdp_exact_parity_m1_to_m4_and_prop21_prop28():
    """Verify MultiTargetSweepDP (including single-leaf fast path, sparse active-ancestor walk,
    and block-level bx_cache reuse) matches unpinned PairwiseRecon.reconcile_dp across m=1..4,
    weights (1,1)/(3,1)/(1,3), Prop. 2.1, and Prop. 2.8."""
    rng = random.Random(28001)

    for m in (1, 2, 3, 4):
        outgroup = _rand_tree([f"O{i}" for i in range(5)], rng)
        tmpl = _rand_tree([f"X{i}" for i in range(4)], rng)
        t = outgroup
        for ci in range(m):
            sub = tmpl.copy("deepcopy") if (ci % 2 == 0) else _rand_tree([f"X{i}" for i in range(4)], rng)
            for lf in sub.get_leaves():
                lf.name = f"C{ci}x{lf.name}"
            p = Tree()
            p.add_child(t)
            p.add_child(sub)
            t = p
        smrt = _make_smrt(t)
        reg = NameRegistry()
        smrt.make_lca(reg)
        st_f = smrt.flat_tree
        S = SpeciesIndex(st_f)

        if m == 1:
            tuples = [(v,) for v in range(S.n)]
        else:
            copy_lists = []
            for ci in range(m):
                r = smrt.ete_tree.get_common_ancestor(
                    [n for n in smrt.ete_tree.get_leaves() if n.name.startswith(f"C{ci}x")]
                )
                copy_lists.append([st_f.name_id_to_node_id[reg.get_id(x.name)] for x in r.traverse("postorder")])
            tuples = list(zip(*copy_lists))

        blocks = decompose_target_blocks(S, tuples)
        assert len(blocks) == 1
        roots, _, _ = blocks[0]
        id2n = {st_f.name_id_to_node_id[reg.get_id(n.name)]: n.name for n in smrt.ete_tree.traverse()}
        all_leaves = smrt.ete_tree.get_leaf_names()

        h_nodes = [
            smrt.ete_tree.get_common_ancestor("O0", "O1"),
            smrt.get_node("O2"),
            smrt.ete_tree.get_common_ancestor("C0xX0", "C0xX1"),
        ]
        for dc, lc in ((1, 1), (3, 1), (1, 3)):
            eng = MultiTargetSweepDP(S, dc, lc)
            pr = PairwiseRecon(dc, lc)
            for hn in h_nodes:
                hid = st_f.name_id_to_node_id[reg.get_id(hn.name)]
                hlvs = hn.get_leaf_names()
                h_sp = {st_f.name_id_to_node_id[reg.get_id(x)] for x in hlvs}
                valid = [tup for tup in tuples if not any(S.is_desc(tk, hid) and tk != hid for tk in tup)]
                if not valid:
                    continue
                blk = eng.get_block(roots, np.array(valid, dtype=np.int64))
                pcache = {}
                for n_extra in (0, 1, 6):
                    gt = _rand_gt(all_leaves, hlvs, n_extra, rng)
                    gt.make_lca(reg)
                    gf = gt.flat_tree
                    spm = {
                        u: S.node_of_species[gf.node_to_name_id[u]]
                        for u in gf.postorder
                        if gf.children_start[u] == gf.children_start[u + 1]
                    }
                    gt_meta = eng.prepare_gt(gf, spm)
                    by_sp = gt_meta[0]
                    fw, fc = eng.precompute_gt_fixed(gf, spm, blk)
                    mov_leaves = []
                    for sp in h_sp:
                        lv = by_sp.get(sp)
                        if lv:
                            mov_leaves.extend(lv)
                    root = gf.postorder[-1]
                    bvec = fc[root] + lc * blk["bb_depth"][fw[root]]
                    pred_fast = eng.score_gt_for_donor(
                        gf, hid, spm, h_sp, blk, fw, fc, pcache,
                        gt_meta=gt_meta, base_vec=bvec, mov_leaves=mov_leaves,
                    )
                    # Also verify dense path (no mov_leaves / no parent) agrees bit-for-bit
                    pred_dense = eng.score_gt_for_donor(gf, hid, spm, h_sp, blk, fw, fc, pcache)
                    assert np.allclose(pred_fast, pred_dense, atol=1e-9), (pred_fast, pred_dense)
                    for q in rng.sample(range(len(valid)), min(3, len(valid))):
                        tnames = sorted(id2n[int(tk)] for tk in valid[q])
                        mt_w, h1_o, hx_o = smrt.to_multi_mul_tree(hn.name, tnames)
                        mt = MulTree(mt_w, hlvs, h1_o, hx_nodes=hx_o)
                        mt.mt.make_lca(reg)
                        gd = unpinned_groups(compute_groups(gt, mt, reg, rule=MAXIMAL_RULE))
                        tmap = PairwiseRecon.build_target_map(mt.mt.flat_tree, reg)
                        ref = pr.reconcile_dp(gf, mt.mt.flat_tree, gd, tmap, use_exact=True)
                        assert abs(pred_fast[q] - ref) < 1e-6, f"m={m} w=({dc},{lc}): {pred_fast[q]} != {ref}"

    # Proposition 2.1 (pure-movable gene tree under full-tree autopolyploidy: constant=5, exact=3)
    st_p21 = _make_smrt(Tree("(A,(B,C));"))
    reg = NameRegistry()
    st_p21.make_lca(reg)
    S21 = SpeciesIndex(st_p21.flat_tree)
    eng21 = MultiTargetSweepDP(S21, 1, 1)
    blk21 = eng21.get_block((S21.root,), np.array([[S21.root]], dtype=np.int64))
    gt_p21 = _make_smrt(Tree("((g1_A,g2_B),g3_C);"))
    gt_p21.make_lca(reg)
    gf21 = gt_p21.flat_tree
    spm21 = {
        u: S21.node_of_species[gf21.node_to_name_id[u]]
        for u in gf21.postorder
        if gf21.children_start[u] == gf21.children_start[u + 1]
    }
    fw21, fc21 = eng21.precompute_gt_fixed(gf21, spm21, blk21)
    h_sp21 = {S21.node_of_species[reg.get_id(x)] for x in ("A", "B", "C")}
    sc21 = eng21.score_gt_for_donor(gf21, S21.root, spm21, h_sp21, blk21, fw21, fc21, {})
    assert sc21[0] == 3.0, sc21

    # Proposition 2.8 (c=3 counterexample where pinning gives 5, true exact optimum is 4)
    st_p28 = _make_smrt(Tree("((a,(b,(c0,d0))),(c,d));"))
    reg28 = NameRegistry()
    st_p28.make_lca(reg28)
    sf28 = st_p28.flat_tree
    S28 = SpeciesIndex(sf28)
    n2id = {n.name: sf28.name_id_to_node_id[reg28.get_id(n.name)] for n in st_p28.ete_tree.traverse()}
    h_n = st_p28.ete_tree.get_common_ancestor("c", "d")
    t1_n = st_p28.ete_tree.get_common_ancestor("c0", "d0")
    eng28 = MultiTargetSweepDP(S28, 1, 1)
    blk28 = eng28.get_block(
        (n2id[t1_n.name], n2id[h_n.name]),
        np.array([[n2id[t1_n.name], n2id[h_n.name]]], dtype=np.int64),
    )
    gt_p28 = _make_smrt(Tree("(((g1_c,g2_d),(g3_c,g4_d)),g5_c0);"))
    gt_p28.make_lca(reg28)
    gf28 = gt_p28.flat_tree
    spm28 = {
        u: S28.node_of_species[gf28.node_to_name_id[u]]
        for u in gf28.postorder
        if gf28.children_start[u] == gf28.children_start[u + 1]
    }
    fw28, fc28 = eng28.precompute_gt_fixed(gf28, spm28, blk28)
    sc28 = eng28.score_gt_for_donor(gf28, n2id[h_n.name], spm28, {n2id["c"], n2id["d"]}, blk28, fw28, fc28, {})
    assert sc28[0] == 4.0, sc28


def _slice_gts(src_dir: Path, dst_file: Path, count: int) -> Path:
    """Write the first `count` gene trees from `src_dir/gene_trees.tre` to `dst_file`."""
    lines = [l for l in (src_dir / "gene_trees.tre").read_text(encoding="utf-8").splitlines() if l.strip()]
    dst_file.write_text("\n".join(lines[:count]) + "\n", encoding="utf-8")
    return dst_file


def test_mswdp_single_mode_variants(tmp_path):
    """End-to-end parity for -e mswdp vs -e dp across default, -c 8, -n -4, no-st, and harmonic weights."""
    d = EXAMPLE / "notw"
    gts = _slice_gts(d, tmp_path / "gts8.tre", 8)
    variants = [
        ("default", ["-m", "single"]),
        ("capped", ["-m", "single", "-c", "8"]),
        ("map_all", ["-m", "single", "-n", "-4"]),
        ("no_st", ["-m", "no-st"]),
        ("harmonic", ["-m", "single", "-q", "harmonic"]),
    ]
    for tag, extra in variants:
        o_ms = tmp_path / f"{tag}_mswdp"
        o_dp = tmp_path / f"{tag}_dp"
        grandma("-s", d / "species_tree.tre", "-g", gts, "-o", o_ms, "-e", "mswdp", "-v", "3", *extra)
        grandma("-s", d / "species_tree.tre", "-g", gts, "-o", o_dp, "-e", "dp", "-v", "0", *extra)
        assert scores_dict(o_ms) == scores_dict(o_dp), f"Score mismatch in {tag}"
        assert (o_ms / "grandma-detailed.txt").read_text() == (o_dp / "grandma-detailed.txt").read_text(), tag
        log_txt = (o_ms / "grandma.log").read_text(encoding="utf-8", errors="replace")
        if tag == "map_all":
            assert "scored and mapped in one pairwise pass" in log_txt, log_txt
        else:
            assert "Engine mswdp:" in log_txt and "Building eager" not in log_txt, log_txt


def test_mswdp_full_mode_multidepth_c3(tmp_path):
    """In -m full -i 2 --nesting model, default (mswdp) sweeps BOTH single- and multi-target (c >= 3)
    candidates with delayed MT construction (zero eager multi-MT builds) and matches -e dp & -e routed."""
    d = EXAMPLE / "full"
    gts = _slice_gts(d, tmp_path / "full_gts10.tre", 10)
    grandma("-s", d / "species_tree.tre", "-g", gts, "-o", tmp_path / "mswdp",
            "-m", "full", "-i", "2", "-v", "3")
    for eng in ("dp", "routed"):
        grandma("-s", d / "species_tree.tre", "-g", gts, "-o", tmp_path / eng,
                "-m", "full", "-i", "2", "-e", eng, "-v", "3")

    assert (tmp_path / "mswdp" / "final_multree.tre").read_text() == (tmp_path / "dp" / "final_multree.tre").read_text()
    assert (tmp_path / "mswdp" / "final_multree.tre").read_text() == (tmp_path / "routed" / "final_multree.tre").read_text()

    root_log = (tmp_path / "mswdp" / "grandma.log").read_text(encoding="utf-8", errors="replace")
    assert "Multi-graft target-swept DP (TS-DP)" in root_log, root_log
    assert "On (TS-DP scores & DP canonical maps)" in root_log, root_log

    depth_dirs = sorted(p.name for p in (tmp_path / "mswdp").iterdir() if p.is_dir() and "." in p.name)
    assert len(depth_dirs) >= 2, f"Expected >= 2 depths in full mode, got {depth_dirs}"
    saw_multi_swept = False
    for dd in depth_dirs:
        ms_out = tmp_path / "mswdp" / dd / "output"
        dp_out = tmp_path / "dp" / dd / "output"
        assert scores_dict(ms_out) == scores_dict(dp_out), f"Depth {dd} score mismatch"
        assert (ms_out / "grandma-detailed.txt").read_text() == (dp_out / "grandma-detailed.txt").read_text(), dd
        log_txt = (ms_out / "grandma.log").read_text(encoding="utf-8", errors="replace")
        assert "Building eager" not in log_txt, f"Depth {dd} unexpectedly built eager multi-MTs"
        assert "multi-graft target-swept DP (scores) and DP canonical maps" in log_txt, log_txt
        if "multi-target candidates across" in log_txt and "and 0 multi-target" not in log_txt:
            saw_multi_swept = True
    assert saw_multi_swept, "Expected at least one depth >= 1 with multi-target (c >= 3) candidates swept by mswdp"


def test_mswdp_serial_dedup_latch_propagates(tmp_path):
    """run_mswdp must propagate dedup_latch_next=False from _ensure_dedup to gene_mgr when duplicate
    gene trees exist (>=5%), so depth >= 1 in -m full does not falsely disable dedup."""
    d = EXAMPLE / "full"
    gt_lines = [l for l in (d / "gene_trees.tre").read_text().splitlines() if l.strip()]
    dup_gts = tmp_path / "dup_gts.tre"
    dup_gts.write_text("\n".join(gt_lines * 3) + "\n", encoding="utf-8")

    out = tmp_path / "dedup_full"
    grandma("-s", d / "species_tree.tre", "-g", dup_gts, "-o", out, "-m", "full", "-i", "2", "-v", "3")
    d0_log = (out / "0.0" / "output" / "grandma.log").read_text(encoding="utf-8", errors="replace")
    d1_log = (out / "1.0" / "output" / "grandma.log").read_text(encoding="utf-8", errors="replace")
    d0_lines = [l for l in d0_log.splitlines() if "De-duplicating gene trees" in l]
    d1_lines = [l for l in d1_log.splitlines() if "De-duplicating gene trees" in l]
    assert len(d0_lines) == 1 and "labelled topologies (" in d0_lines[0], d0_log
    assert len(d1_lines) == 1 and "labelled topologies (" in d1_lines[0], f"Dedup falsely latched off at depth 1!\n{d1_log}"


def test_dedup_logs_once_as_task_step_across_engines(tmp_path, monkeypatch):
    """Every engine with dedup enabled logs 'De-duplicating gene trees' with
    'Success: x labelled topologies (y%)' exactly once per task — including routed with
    both light and heavy gene trees across single-only and multi-MT depths — while dedup-off
    (--optim 28) logs it zero times."""
    import re
    import grandma.ops as ops_mod

    step_re = re.compile(r"De-duplicating gene trees\s+Success: (\d+) labelled topologies \((\d+\.\d+)%\)")
    d = EXAMPLE / "full"
    gt_lines = [l for l in (d / "gene_trees.tre").read_text().splitlines() if l.strip()]
    dup_gts = tmp_path / "dup.tre"
    dup_gts.write_text("\n".join(gt_lines * 2) + "\n", encoding="utf-8")

    # 1. All 7 engines on single mode: exactly 1 step line each, identical (kept, pct).
    seen = set()
    for eng in ENGINES:
        out = tmp_path / f"single_{eng}"
        grandma("-s", d / "species_tree.tre", "-g", dup_gts, "-o", out, "-m", "single", "-e", eng, "-v", "0")
        log = (out / "grandma.log").read_text(encoding="utf-8", errors="replace")
        hits = [l for l in log.splitlines() if "De-duplicating" in l or "labelled topologies" in l]
        assert len(hits) == 1, (eng, hits)
        m = step_re.search(hits[0])
        assert m, hits[0]
        seen.add((int(m.group(1)), m.group(2)))
    assert len(seen) == 1, f"Engines disagreed on dedup stats: {seen}"

    # 2. Dedup off (--optim 28): 0 dedup step lines.
    out_off = tmp_path / "single_off"
    grandma("-s", d / "species_tree.tre", "-g", dup_gts, "-o", out_off, "-m", "single", "--optim", "28", "-v", "0")
    log_off = (out_off / "grandma.log").read_text(encoding="utf-8", errors="replace")
    assert "De-duplicating" not in log_off

    # 3. Routed with forced heavy + light split at depth 0 (single-only) and depth 1 (with eager multi-MTs):
    #    exactly 1 dedup step per depth, and exact score parity with mswdp.
    orig_route = ops_mod.GeneTreeManager.route_by_sweep_work

    def _split_half_heavy(self, gts, *a, **kw):
        orig_route(self, gts, *a, **kw)
        by_sig = {}
        for g, t in gts.items():
            by_sig.setdefault(t.canon_sig, []).append(g)
        sigs = list(by_sig)
        return {g for s in sigs[:max(1, len(sigs) // 2)] for g in by_sig[s]}

    monkeypatch.setattr(ops_mod.GeneTreeManager, "route_by_sweep_work", _split_half_heavy)
    out_routed = tmp_path / "routed_heavy"
    grandma("-s", d / "species_tree.tre", "-g", dup_gts, "-o", out_routed,
            "-m", "full", "-i", "2", "-e", "routed", "-v", "0")
    out_mswdp = tmp_path / "mswdp_ref"
    grandma("-s", d / "species_tree.tre", "-g", dup_gts, "-o", out_mswdp,
            "-m", "full", "-i", "2", "-e", "mswdp", "-v", "0")

    for depth in ("0.0", "1.0"):
        dlog = (out_routed / depth / "output" / "grandma.log").read_text(encoding="utf-8", errors="replace")
        hits = [l for l in dlog.splitlines() if "De-duplicating" in l or "labelled topologies" in l]
        assert len(hits) == 1 and step_re.search(hits[0]), (depth, hits)
        assert scores_dict(out_routed / depth / "output") == scores_dict(out_mswdp / depth / "output"), depth


def test_mswdp_with_a_cap_has_no_enumeration_limit(tmp_path):
    """-e mswdp -c N never enumerates, so a gene tree above MAX_LG_COMB allele assignments is
    scored rather than stopped by the enumeration guard."""
    rng = random.Random(1)
    (tmp_path / "st.tre").write_text("(((a,b),c),(d,e));\n")
    lines = []
    for _ in range(2):
        nodes = [f"(g{i}a_a,g{i}c_c)" for i in range(26)] + ["gb_b", "gd_d", "ge_e"]
        while len(nodes) > 1:
            x = nodes.pop(rng.randrange(len(nodes)))
            y = nodes.pop(rng.randrange(len(nodes)))
            nodes.append(f"({x},{y})")
        lines.append(nodes[0] + ";")
    (tmp_path / "gt.tre").write_text("\n".join(lines) + "\n")
    common = ["-s", tmp_path / "st.tre", "-g", tmp_path / "gt.tre", "-m", "single", "-e", "mswdp", "-v", "0"]
    grandma(*common, "-c", "100", "-o", tmp_path / "capped")
    grandma(*common, "-o", tmp_path / "uncapped")
    assert scores_dict(tmp_path / "capped") == scores_dict(tmp_path / "uncapped")


def test_compound_additivity_uses_mswdp_exact_parity(tmp_path):
    """compound_additivity Phase 1 scan defaults to mswdp (delayed MT build) and matches --optim 27
    across all 4 phases (scan, support clustering, compound MUL-tree scoring, JSON output)."""
    from grandma.compound_additivity import main as ca_main

    st_file = tmp_path / "st.tre"
    gt_file = tmp_path / "gts.tre"
    st_file.write_text("(((a,b),(c,d)),((e,f),(g,h)));\n", encoding="utf-8")
    gt_file.write_text(
        "(((1_a,1_b),((2_a,1_c),1_d)),((1_e,1_f),(1_g,1_h)));\n" * 3
        + "(((1_a,1_b),(1_c,1_d)),((1_e,1_f),((2_e,1_g),1_h)));\n" * 3,
        encoding="utf-8",
    )
    o_ms, o_dp = tmp_path / "ca_mswdp", tmp_path / "ca_dp"
    j_ms, j_dp = tmp_path / "ca_mswdp.json", tmp_path / "ca_dp.json"
    for out_dir, jpath, extra in ((o_ms, j_ms, []), (o_dp, j_dp, ["--optim", "27"])):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = ca_main([
                "--st", str(st_file), "--gts", str(gt_file),
                "--out", str(out_dir), "--top-k", "4", "--procs", "1", "--json", str(jpath), *extra,
            ])
        assert rc == 0, buf.getvalue()

    d_ms = json.loads(j_ms.read_text(encoding="utf-8"))
    d_dp = json.loads(j_dp.read_text(encoding="utf-8"))
    assert len(d_ms) > 0, "Expected >= 1 scored compound set on 2-event synthetic dataset"
    assert d_ms == d_dp
    ms_log = (o_ms / "compound_additivity.log").read_text(encoding="utf-8", errors="replace")
    assert "Engine mswdp:" in ms_log and "Building selected MUL-trees" in ms_log, ms_log


# ================================================================================================
# Cross-engine parity, DP scoring/mapping, routing, and cap/workload guards
# ================================================================================================

def test_engines_agree(tmp_path):
    """default (=mswdp), routed, dp, sw-dp, sw-pw and pw give the same scores; default/mswdp, routed,
    dp and sw-dp give the same maps (alpha* and the count), and grampa is --optim 3, GRAMPA's pathway."""
    d = EXAMPLE / "full"
    gts = _slice_gts(d, tmp_path / "full_gts8.tre", 8)
    for name, opts in (
        ("default", []), ("mswdp", ["-e", "mswdp"]), ("routed", ["-e", "routed"]),
        ("dp", ["-e", "dp"]), ("sw-dp", ["-e", "sw-dp"]), ("sw-pw", ["-e", "sw-pw"]),
        ("pw", ["-e", "pw"]), ("grampa", ["-e", "grampa"]), ("o3", ["--optim", "3"]),
    ):
        grandma("-s", d / "species_tree.tre", "-g", gts, "-o", tmp_path / name,
                "-m", "single", "-v", "0", *opts)
    for name in ("mswdp", "routed", "dp", "sw-dp", "sw-pw", "pw"):
        assert scores_dict(tmp_path / name) == scores_dict(tmp_path / "default"), name
    det = lambda n: (tmp_path / n / "grandma-detailed.txt").read_text()
    assert det("default") == det("mswdp") == det("routed") == det("dp") == det("sw-dp")
    for f in ("grandma-scores.txt", "grandma-detailed.txt"):
        assert (tmp_path / "grampa" / f).read_text() == (tmp_path / "o3" / f).read_text()


def test_dp_bit_gives_the_same_run(tmp_path):
    """--optim 3 + 16 and 11 + 16 write the exact scores of --optim 3 and 11, and --optim 27
    (bit 16 ON) writes the same canonical DP detailed maps as -e dp."""
    d = EXAMPLE / "full"
    gts = _slice_gts(d, tmp_path / "full_gts8.tre", 8)
    for base in (3, 11):
        for o in (base, base + 16):
            grandma("-s", d / "species_tree.tre", "-g", gts, "-o", tmp_path / f"o{o}",
                    "-m", "single", "--optim", str(o), "-v", "0")
        assert (tmp_path / f"o{base}" / "grandma-scores.txt").read_text() == (
            tmp_path / f"o{base + 16}" / "grandma-scores.txt"
        ).read_text()
    grandma("-s", d / "species_tree.tre", "-g", gts, "-o", tmp_path / "dp",
            "-m", "single", "-e", "dp", "-v", "0")
    for f in ("grandma-scores.txt", "grandma-detailed.txt"):
        assert (tmp_path / "o27" / f).read_text() == (tmp_path / "dp" / f).read_text()


@pytest.mark.parametrize("route, enum", [("odd", 5.0), ("all", -1.0), ("all", 1e9)])
def test_auto_routing_is_exact(tmp_path, monkeypatch, route, enum):
    """Engine routed writes the same scores and maps however its gene trees are split between the
    sweep and the DP, and however its pairs are split between enumeration and the DP."""
    import grandma.ops as ops
    import grandma.reconcile as rec

    d = "semi"
    gts = _slice_gts(EXAMPLE / d, tmp_path / "semi_gts8.tre", 8)
    args = ["-s", EXAMPLE / d / "species_tree.tre", "-g", gts,
            "-m", "single", "-e", "routed", "-v", "0"]
    grandma(*args, "-o", tmp_path / "ref")

    original = ops.GeneTreeManager.route_by_sweep_work

    def forced(self, gts, *a, **k):
        original(self, gts, *a, **k)
        return {g for g in gts if g % 2} if route == "odd" else set(gts)

    monkeypatch.setattr(ops.GeneTreeManager, "route_by_sweep_work", forced)
    monkeypatch.setattr(rec, "AUTO_ENUM_WORK", float(enum))
    grandma(*args, "-o", tmp_path / "patched")

    log = (tmp_path / "patched" / "grandma.log").read_text()
    assert "heavy MUL-trees built" in log
    for f in ("grandma-scores.txt", "grandma-detailed.txt"):
        assert (tmp_path / "patched" / f).read_text() == (tmp_path / "ref" / f).read_text(), f


def test_dp_scores_equal_the_enumeration():
    """reconcile_dp (--optim bit 16) gives the enumeration's score: both state modes, both rules,
    pinned and unpinned units, several weights."""
    import verify_engine as V

    rng = random.Random(2)
    n = 0
    for _ in range(5):
        st = V.nested_st(rng, rng.choice([0, 1]))
        labels = sorted({l.name.replace("*", "").split("|")[0] for l in st.ete_tree.iter_leaves()})
        for md in V.candidates(st):
            reg = NameRegistry()
            md.mt.make_lca(reg)
            h1s, hxs = md.get_sister_clades()
            gt = SmrtTree(tree_obj=V.rand_gt(labels, rng, rng.randint(2, 12)))
            gt.make_flat(reg)
            for cd, cl in ((1, 1), (3, 1), (1, 2)):
                pr = PairwiseRecon(cd, cl, True)
                tmap = pr.build_target_map(md.mt.flat_tree, reg)
                for exact, rule in ((False, ENGINE_RULE), (True, ENGINE_RULE), (True, MAXIMAL_RULE)):
                    gd = compute_groups(gt, md, reg, h1s, hxs, rule=rule)
                    for g2 in (gd, unpinned_groups(gd)):
                        e = pr.reconcile_permutation(gt.flat_tree, md.mt.flat_tree, None, g2, tmap, use_exact=exact)[0]
                        assert pr.reconcile_dp(gt.flat_tree, md.mt.flat_tree, g2, tmap, use_exact=exact) == e
                        n += 1
    assert n > 1000


def test_dp_maps_equal_the_enumeration():
    """reconcile_dp_map gives the enumeration's score, its canonical map alpha* (least under
    map_order_key, with the same events) and the number of tied maps."""
    import verify_engine as V

    rng = random.Random(5)
    n = 0
    for _ in range(4):
        st = V.nested_st(rng, rng.choice([0, 1]))
        labels = sorted({l.name.replace("*", "").split("|")[0] for l in st.ete_tree.iter_leaves()})
        for md in V.candidates(st):
            reg = NameRegistry()
            md.mt.make_lca(reg)
            h1s, hxs = md.get_sister_clades()
            g = V.rand_gt(labels, rng, rng.randint(2, 10))
            for k, nd in enumerate(x for x in g.traverse("postorder") if not x.is_leaf()):
                nd.name = f"<{k + 1}>"
            gt = SmrtTree(tree_obj=g)
            gt.make_flat(reg)
            for cd, cl in ((1, 1), (3, 1), (1, 2)):
                pr = PairwiseRecon(cd, cl, True)
                tmap = pr.build_target_map(md.mt.flat_tree, reg)
                for exact, rule in ((False, ENGINE_RULE), (True, MAXIMAL_RULE)):
                    gd = compute_groups(gt, md, reg, h1s, hxs, rule=rule)
                    for g2 in (gd, unpinned_groups(gd)):
                        e, maps = pr.reconcile_permutation(
                            gt.flat_tree, md.mt.flat_tree, reg, g2, tmap, retmap=True, use_exact=exact
                        )
                        d, alpha, n_opt = pr.reconcile_dp_map(
                            gt.flat_tree, md.mt.flat_tree, reg, g2, tmap, use_exact=exact
                        )
                        first = min(maps, key=map_order_key)
                        assert d == e and n_opt == len(maps)
                        assert map_order_key(alpha) == map_order_key(first)
                        assert (alpha.dups, alpha.losses) == (first.dups, first.losses)
                        n += 1
    assert n > 300


def test_reconcile_dp_fastpath_exact_score_and_map_parity():
    """Optimized reconcile_dp (0-unit + 1-leaf-unit fast paths) and reconcile_dp_map match
    Gray-code enumeration bit-for-bit across weights and exact/const modes."""
    rng = random.Random(271)
    st_ete = Tree()
    st_ete.populate(8, names_library=[f"T{i}" for i in range(8)])
    st_ete.resolve_polytomy(recursive=True)
    reg = NameRegistry()
    st = SmrtTree(newick=st_ete.write(format=9))
    tcf = TaskConfig(st=st, gts={}, optim=27, group_cap=15)
    mts, *_ = MulTreeManager(tcf, st, LOG).index("model", False, False)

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
    for dup_c, loss_c in ((1, 1), (2, 1), (1, 3)):
        pr = PairwiseRecon(dup_c, loss_c, True)
        for use_exact in (False, True):
            for md in sample_mts[:6]:
                tmap = pr.build_target_map(md.mt.flat_tree, reg)
                h1s, hxs = md.get_sister_clades()
                for gt in gts:
                    gd = compute_groups(gt, md, reg, h1s, hxs, rule=1)
                    sc_enum, maps_enum = pr.reconcile_permutation(
                        gt.flat_tree, md.mt.flat_tree, reg, gd, tmap,
                        retmap=True, use_gray=True, use_exact=use_exact,
                    )
                    sc_dp = pr.reconcile_dp(gt.flat_tree, md.mt.flat_tree, gd, tmap, use_exact=use_exact)
                    assert sc_dp == sc_enum
                    sc_map, m_dp, n_dp = pr.reconcile_dp_map(
                        gt.flat_tree, md.mt.flat_tree, reg, gd, tmap, use_exact=use_exact
                    )
                    maps_enum.sort(key=map_order_key)
                    assert sc_map == sc_enum and n_dp == len(maps_enum)
                    assert map_order_key(m_dp) == map_order_key(maps_enum[0])


def test_use_dp_bit_unifies_scores_and_canonical_maps(tmp_path):
    """Bit 4 (+16, use_dp) governs BOTH scoring and winner mapping symmetrically, while
    ENGINES matches the documented presets."""
    assert not hasattr(TaskConfig, "dp_maps")
    assert DEFAULT_ENGINE == "mswdp"
    assert ENGINES["grampa"] == (1 | 2, True, False)
    assert ENGINES["pw"] == (1 | 2 | 8, True, False)
    assert ENGINES["sw-pw"] == (1 | 2 | 4 | 8, True, False)
    assert ENGINES["dp"] == (1 | 8 | 16, False, False)
    assert ENGINES["sw-dp"] == (1 | 2 | 4 | 8 | 16, True, False)
    assert ENGINES["routed"] == (1 | 2 | 4 | 8 | 16, False, True)
    assert ENGINES["mswdp"] == (1 | 4 | 8 | 16, False, False)

    st = SmrtTree(newick="((a,b),(c,d));", frmt=1)
    gts_nwk = ["((1_a,1_c),(2_a,1_d));"]
    out_res = {}
    for label, optim, auto in (("enum", 11, False), ("dp", 27, False), ("auto", 27, True)):
        out = tmp_path / label
        out.mkdir()
        reg = NameRegistry()
        st_c = st.copy()
        gts = {0: SmrtTree(tree_obj=Tree(gts_nwk[0], format=0))}
        tcf = TaskConfig(st=st_c, gts=gts, output_dir=out, mode="single", optim=optim, auto_route=auto, group_cap=8)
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
    assert (rec_dp.maps[0].dups, rec_dp.maps[0].losses) == (rec_auto.maps[0].dups, rec_auto.maps[0].losses)
    assert out_res["dp"][3] == out_res["auto"][3]


def test_adaptive_high_demand_thresholds_and_auto_sweep_fallback(tmp_path, monkeypatch):
    """Verify SWEEP_TO_PW_FAST_THRESHOLD (0.7), adaptive pairwise break-even f*, and
    auto 1-pass fallback inside run_sweep()."""
    monkeypatch.setattr(Reconciler, "plot_score_distribution", lambda *a, **kw: None)
    assert SWEEP_TO_PW_FAST_THRESHOLD == 0.7

    for nb, expected in [(1, False), (0, False), (-1, False), (-3, False), (50, False), (70, False), (71, True), (-4, True)]:
        tcf = TaskConfig(st=None, gts=None, output_dir=tmp_path, mode="single", n_best=nb)
        assert Task._maps_for_most(tcf, 99) is expected, (nb, expected)

    gts_4 = {i: SmrtTree(tree_obj=Tree("((1_a,1_b),1_c);", format=0)) for i in range(4)}
    rc_enum = Reconciler(TaskConfig(st=None, gts=None, output_dir=tmp_path, mode="single", optim=11), LOG)
    hd_low, f_enum = rc_enum._pairwise_high_demand(25, 100, gts_4)
    hd_hi, _ = rc_enum._pairwise_high_demand(35, 100, gts_4)
    assert abs(f_enum - (1.0 - 1.0 / MAP_OVERHEAD_ENUM)) < 1e-9
    assert hd_low is False and hd_hi is True

    rc_enum.rep_of = {0: 0, 1: 0, 2: 2, 3: 2}
    hd_mid, f_dedup = rc_enum._pairwise_high_demand(50, 100, gts_4)
    assert abs(f_dedup - (1.0 - 0.5 / MAP_OVERHEAD_ENUM)) < 1e-9
    assert hd_mid is False

    rc_dp = Reconciler(TaskConfig(st=None, gts=None, output_dir=tmp_path, mode="single", optim=27), LOG)
    hd_dp_50, f_dp = rc_dp._pairwise_high_demand(50, 100, gts_4)
    hd_dp_60, _ = rc_dp._pairwise_high_demand(60, 100, gts_4)
    assert abs(f_dp - (1.0 - 1.0 / MAP_OVERHEAD_DP)) < 1e-9
    assert hd_dp_50 is False and hd_dp_60 is True

    st = SmrtTree(newick="((a,b),(c,d));", frmt=1)
    gt_str = "((1_a,1_c),(2_a,1_d));"
    outputs = {}
    for mode_lbl, fake_costs in (
        ("normal_sweep", {"hybrid_score_ms": 1.0, "pw_1pass_ms": 100.0}),
        ("auto_1pass", {"hybrid_score_ms": 80.0, "pw_1pass_ms": 100.0}),
    ):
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


def test_route_by_sweep_work_two_phase_exact_parity():
    """Two-phase short-circuit in route_by_sweep_work produces identical heavy_sigs to full pinning."""
    rng = random.Random(19)
    st_ete = Tree()
    st_ete.populate(12, names_library=[f"S{i}" for i in range(12)])
    st_ete.resolve_polytomy(recursive=True)
    reg = NameRegistry()
    st = SmrtTree(newick=st_ete.write(format=9))
    st.make_lca(reg)
    st_flat = st.flat_tree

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
    mm = MulTreeManager(tcf, st, LOG)
    meta, single, _ = mm.index("model", False, False, sweep_mode=True)[0]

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

    gm = GeneTreeManager(tcf, LOG, num_processes=1)
    heavy_2phase = gm.route_by_sweep_work(gts, st_flat, clade_ids, h_id, valid_t, reg, n_mts=len(single))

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
    assert heavy_2phase == set(heavy_cand)
    assert len(heavy_2phase) > 0


def test_run_sweep_syncs_light_and_heavy_after_multi_mt_cull(tmp_path):
    """run_sweep must construct light/heavy AFTER multi-MT cull() so gene trees deleted by cull()
    are not still scored on single-target MTs."""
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
        gts = {0: SmrtTree(tree_obj=Tree(gt0_nwk, format=0)), 1: SmrtTree(tree_obj=Tree(gt1_nwk, format=0))}
        tcf = TaskConfig(
            st=st_copy, gts=gts, output_dir=out, mode="single",
            optim=optim, unit_rule=MAXIMAL_RULE, group_cap=1, auto_route=auto_route,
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


def test_cap_metric_pairwise_equals_sweep():
    """Per candidate MUL-tree and gene tree, the pairwise cap metric equals the sweep's,
    one-leaf donors included."""
    rng = random.Random(3)
    checked = singles = 0
    for _ in range(25):
        sp = [chr(97 + k) for k in range(rng.randint(3, 6))]
        st = SmrtTree(tree_obj=_rand_tree(sp, rng))
        mts = _candidates(st)
        reg = NameRegistry()
        st.make_lca(reg)
        st_flat = st.flat_tree
        n2id = st_flat.name_id_to_node_id
        sw = sweep_engine(st_flat, 1, 1)
        gts = [_gene_tree([f"{i}_{rng.choice(sp)}" for i in range(rng.randint(3, 9))], rng, reg) for _ in range(3)]
        for md in mts.values():
            if len(md.hx_nodes) != 1:
                continue
            h = n2id.get(reg.find_id(st.pure_str(md.h1_node.name)))
            t = n2id.get(reg.find_id(st.pure_str(md.mt.get_sis(md.hx_nodes[0]).name)))
            assert h is not None and t is not None
            clade = {st_flat.node_to_name_id[v] for v in sw._clade_leaves(st_flat, h)}
            h1s, hxs = md.get_sister_clades()
            for g in gts:
                n_pw = len(compute_groups(g, md, reg, h1s, hxs, rule=ENGINE_RULE).ambiguous_groups)
                units = compute_units(g.flat_tree, clade, rule=ENGINE_RULE)
                n_sw = sw.pin_states(g.flat_tree, h, units, st_flat, [t])[1][t] if units else 0
                assert n_pw == n_sw
                checked += 1
                singles += len(clade) == 1
    assert checked > 1000 and singles > 100


def test_group_units_reuse_is_exact():
    """Reusing group_units across the targets of one donor clade yields identical GroupData."""
    rng = random.Random(5)
    n = 0
    for _ in range(15):
        sp = [chr(97 + k) for k in range(rng.randint(3, 6))]
        st = SmrtTree(tree_obj=_rand_tree(sp, rng))
        mts = _candidates(st)
        reg = NameRegistry()
        st.make_lca(reg)
        gts = [_gene_tree([f"{i}_{rng.choice(sp)}" for i in range(rng.randint(3, 9))], rng, reg) for _ in range(3)]
        cache = {}
        for md in mts.values():
            h1s, hxs = md.get_sister_clades()
            for gi, g in enumerate(gts):
                for rule in (ENGINE_RULE, MAXIMAL_RULE):
                    key = (frozenset(md.h_clade), gi, rule)
                    if key not in cache:
                        cache[key] = group_units(g, md.h_clade, reg, rule)
                    a = compute_groups(g, md, reg, h1s, hxs, rule=rule)
                    b = compute_groups(g, md, reg, h1s, hxs, rule=rule, units=cache[key])
                    assert (a.ambiguous_groups, a.fixed_groups) == (b.ambiguous_groups, b.fixed_groups)
                    n += 1
    assert n > 1000


def test_sweep_workload_guard_counts_unpinned_units(monkeypatch):
    """With dup > loss the sweep enumerates pinned units too, so its workload guard counts them."""
    import grandma.ops as ops

    monkeypatch.setattr(ops, "MAX_LG_COMB", 2)
    st = SmrtTree(newick="((a,b),(c,(d,y)));", frmt=1)
    reg = NameRegistry()
    st.make_lca(reg)
    st_flat = st.flat_tree
    n2id = st_flat.name_id_to_node_id
    g = SmrtTree(newick="((1_a,(1_b,1_y)),(1_c,((1_d,2_y),(2_d,3_y))));", frmt=1)
    g.make_flat(reg)
    h, t = n2id[reg.find_id("y")], n2id[reg.find_id("b")]
    sig = b"g"
    state = {
        "st_flat": st_flat, "flats_by_sig": {sig: g.flat_tree},
        "clade_ids": {"y": {reg.find_id("y")}}, "valid_t": {"y": [t]}, "group_cap": 99,
        "rule": ENGINE_RULE, "cap_by_work": False, "use_exact": False,
    }
    assert ops._sweep_filter_task(dict(state, weights=(1, 1)), ("y", h)) == []
    with pytest.raises(RuntimeError, match="MAX_LG_COMB"):
        ops._sweep_filter_task(dict(state, weights=(2, 1)), ("y", h))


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


def test_rescore_exact_vs_brute_force():
    """grandma.rescore exact_score (enumeration and DP) matches independent brute force on 30 random
    compound MUL-trees (Thm. 6.3)."""
    import verify_rescore

    verify_rescore.main(seed=1, cases=30)
