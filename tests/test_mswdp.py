"""Tests for engine `mswdp` (Unified Multi-Graft Target-Swept DP, v2.8, Theorems 4.6-4.8, Prop. 4.9)."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from ete3 import Tree

from conftest import EXAMPLE, REPO, grandma
from grandma.core import (
    MAXIMAL_RULE,
    MultiTargetSweepDP,
    PairwiseRecon,
    SpeciesIndex,
    compute_groups,
    decompose_target_blocks,
    unpinned_groups,
)
from grandma.models import MulTree, NameRegistry, SmrtTree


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


def _rand_gt(species: Sequence[str], extra_from: Sequence[str], n_extra: int, rng: random.Random) -> SmrtTree:
    bag = list(species)
    for _ in range(n_extra):
        bag.append(rng.choice(extra_from))
    names = [f"g{i}_{sp}" for i, sp in enumerate(bag)]
    return _make_smrt(_rand_tree(names, rng))


def _scores_dict(out_dir: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in (out_dir / "grandma-scores.txt").read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 4:
            out[parts[0]] = float(parts[3])
    return out


def test_mswdp_exact_parity_m1_to_m4_and_prop21_prop28():
    """Verify MultiTargetSweepDP matches unpinned PairwiseRecon.reconcile_dp across
    m = 1, 2, 3, 4 (c = 2..5), weights (1,1)/(3,1)/(1,3), Prop. 2.1, and Prop. 2.8."""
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
                r = smrt.ete_tree.get_common_ancestor([n for n in smrt.ete_tree.get_leaves() if n.name.startswith(f"C{ci}x")])
                copy_lists.append([st_f.name_id_to_node_id[reg.get_id(x.name)] for x in r.traverse("postorder")])
            tuples = list(zip(*copy_lists))

        blocks = decompose_target_blocks(S, tuples)
        assert len(blocks) == 1
        roots, _, _ = blocks[0]
        id2n = {st_f.name_id_to_node_id[reg.get_id(n.name)]: n.name for n in smrt.ete_tree.traverse()}
        all_leaves = smrt.ete_tree.get_leaf_names()

        # Test a multi-leaf donor outside block, a single-leaf donor, and a donor inside block 0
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
                for n_extra in (1, 6):
                    gt = _rand_gt(all_leaves, hlvs, n_extra, rng)
                    gt.make_lca(reg)
                    gf = gt.flat_tree
                    spm = {u: S.node_of_species[gf.node_to_name_id[u]]
                           for u in gf.postorder if gf.children_start[u] == gf.children_start[u + 1]}
                    fw, fc = eng.precompute_gt_fixed(gf, spm, blk)
                    pred = eng.score_gt_for_donor(gf, hid, spm, h_sp, blk, fw, fc, {})
                    for q in rng.sample(range(len(valid)), min(3, len(valid))):
                        tnames = sorted(id2n[int(tk)] for tk in valid[q])
                        mt_w, h1_o, hx_o = smrt.to_multi_mul_tree(hn.name, tnames)
                        mt = MulTree(mt_w, hlvs, h1_o, hx_nodes=hx_o)
                        mt.mt.make_lca(reg)
                        gd = unpinned_groups(compute_groups(gt, mt, reg, rule=MAXIMAL_RULE))
                        tmap = PairwiseRecon.build_target_map(mt.mt.flat_tree, reg)
                        ref = pr.reconcile_dp(gf, mt.mt.flat_tree, gd, tmap, use_exact=True)
                        assert abs(pred[q] - ref) < 1e-6, f"m={m} w=({dc},{lc}): {pred[q]} != {ref}"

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
    spm21 = {u: S21.node_of_species[gf21.node_to_name_id[u]]
             for u in gf21.postorder if gf21.children_start[u] == gf21.children_start[u + 1]}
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
    blk28 = eng28.get_block((n2id[t1_n.name], n2id[h_n.name]),
                            np.array([[n2id[t1_n.name], n2id[h_n.name]]], dtype=np.int64))
    gt_p28 = _make_smrt(Tree("(((g1_c,g2_d),(g3_c,g4_d)),g5_c0);"))
    gt_p28.make_lca(reg28)
    gf28 = gt_p28.flat_tree
    spm28 = {u: S28.node_of_species[gf28.node_to_name_id[u]]
             for u in gf28.postorder if gf28.children_start[u] == gf28.children_start[u + 1]}
    fw28, fc28 = eng28.precompute_gt_fixed(gf28, spm28, blk28)
    sc28 = eng28.score_gt_for_donor(gf28, n2id[h_n.name], spm28, {n2id["c"], n2id["d"]}, blk28, fw28, fc28, {})
    assert sc28[0] == 4.0, sc28


def test_mswdp_cli_single_mode_variants(tmp_path):
    """End-to-end CLI parity for -e mswdp vs -e dp across default, -c 8, -n -4, no-st, and harmonic weights."""
    d = EXAMPLE / "notw"
    variants = [
        ("default",  ["-m", "single"]),
        ("capped",   ["-m", "single", "-c", "8"]),
        ("map_all",  ["-m", "single", "-n", "-4"]),
        ("no_st",    ["-m", "no-st"]),
        ("harmonic", ["-m", "single", "-q", "harmonic"]),
    ]
    for tag, extra in variants:
        o_ms = tmp_path / f"{tag}_mswdp"
        o_dp = tmp_path / f"{tag}_dp"
        grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", o_ms, "-e", "mswdp", "-v", "3", *extra)
        grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", o_dp, "-e", "dp", "-v", "0", *extra)
        assert _scores_dict(o_ms) == _scores_dict(o_dp), f"Score mismatch in {tag}"
        assert (o_ms / "grandma-detailed.txt").read_text() == (o_dp / "grandma-detailed.txt").read_text(), tag
        log_txt = (o_ms / "grandma.log").read_text(encoding="utf-8", errors="replace")
        if tag == "map_all":
            assert "scored and mapped in one pairwise pass" in log_txt, log_txt
        else:
            assert "Engine mswdp:" in log_txt and "Building eager" not in log_txt, log_txt


def test_mswdp_cli_full_mode_multidepth_c3(tmp_path):
    """In -m full -i 3 --nesting model, default (mswdp) sweeps BOTH single- and multi-target (c >= 3)
    candidates with delayed MT construction (zero eager multi-MT builds) and matches -e dp & -e routed."""
    d = EXAMPLE / "full"
    # Default invocation (omitting -e) must run mswdp
    grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", tmp_path / "mswdp",
            "-m", "full", "-i", "3", "-v", "3")
    for eng in ("dp", "routed"):
        grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", tmp_path / eng,
                "-m", "full", "-i", "3", "-e", eng, "-v", "3")

    assert (tmp_path / "mswdp" / "final_multree.tre").read_text() == (tmp_path / "dp" / "final_multree.tre").read_text()
    assert (tmp_path / "mswdp" / "final_multree.tre").read_text() == (tmp_path / "routed" / "final_multree.tre").read_text()

    # Verify default-engine logger accurately reports mswdp / TS-DP (not legacy "Sweep" / "Standard")
    root_log = (tmp_path / "mswdp" / "grandma.log").read_text(encoding="utf-8", errors="replace")
    assert "Multi-graft target-swept DP (TS-DP)" in root_log, root_log
    assert "On (TS-DP scores & DP canonical maps)" in root_log, root_log

    # Check per-depth score & detailed map parity across every depth reached
    depth_dirs = sorted(p.name for p in (tmp_path / "mswdp").iterdir() if p.is_dir() and "." in p.name)
    assert len(depth_dirs) >= 2, f"Expected >= 2 depths in full mode, got {depth_dirs}"
    saw_multi_swept = False
    for dd in depth_dirs:
        ms_out = tmp_path / "mswdp" / dd / "output"
        dp_out = tmp_path / "dp" / dd / "output"
        assert _scores_dict(ms_out) == _scores_dict(dp_out), f"Depth {dd} score mismatch"
        assert (ms_out / "grandma-detailed.txt").read_text() == (dp_out / "grandma-detailed.txt").read_text(), dd
        log_txt = (ms_out / "grandma.log").read_text(encoding="utf-8", errors="replace")
        assert "Building eager" not in log_txt, f"Depth {dd} unexpectedly built eager multi-MTs"
        assert "multi-graft target-swept DP (scores) and DP canonical maps" in log_txt, log_txt
        if "multi-target candidates across" in log_txt and "and 0 multi-target" not in log_txt:
            saw_multi_swept = True
    assert saw_multi_swept, "Expected at least one depth >= 1 with multi-target (c >= 3) candidates swept by mswdp"


def test_mswdp_serial_dedup_latch_propagates(tmp_path):
    """Regression: run_mswdp must propagate dedup_latch_next=False from _dedup_views to gene_mgr
    when duplicate gene trees exist (>=5%), so depth >= 1 in -m full does NOT falsely disable dedup."""
    d = EXAMPLE / "full"
    # Duplicate the gene trees 3x so duplicate fraction is ~67% (well above default 5% threshold)
    gt_lines = [l for l in (d / "gene_trees.tre").read_text().splitlines() if l.strip()]
    dup_gts = tmp_path / "dup_gts.tre"
    dup_gts.write_text("\n".join(gt_lines * 3) + "\n", encoding="utf-8")

    out = tmp_path / "dedup_full"
    grandma("-s", d / "species_tree.tre", "-g", dup_gts, "-o", out, "-m", "full", "-i", "2", "-v", "3")
    d0_log = (out / "0.0" / "output" / "grandma.log").read_text(encoding="utf-8", errors="replace")
    d1_log = (out / "1.0" / "output" / "grandma.log").read_text(encoding="utf-8", errors="replace")
    assert "[mswdp] Gene-tree de-duplication:" in d0_log, d0_log
    assert "[mswdp] Gene-tree de-duplication:" in d1_log, f"Dedup falsely latched off at depth 1!\n{d1_log}"


def test_compound_additivity_uses_mswdp_exact_parity(tmp_path):
    """compound_additivity.py Phase 1 scan defaults to mswdp (delayed MT build) and matches --optim 27
    across all 4 phases (scan, support clustering, compound MUL-tree scoring, JSON output)."""
    import json
    import subprocess
    import sys
    # 8-leaf species tree with 2 topologically & support-disjoint allopolyploidy events:
    # Event 1: a grafted to c (supported by gts 0..2); Event 2: e grafted to g (supported by gts 3..5).
    st_file = tmp_path / "st.tre"
    gt_file = tmp_path / "gts.tre"
    st_file.write_text("(((a,b),(c,d)),((e,f),(g,h)));\n", encoding="utf-8")
    gt_file.write_text(
        "(((1_a,1_b),((2_a,1_c),1_d)),((1_e,1_f),(1_g,1_h)));\n" * 3
        + "(((1_a,1_b),(1_c,1_d)),((1_e,1_f),((2_e,1_g),1_h)));\n" * 3,
        encoding="utf-8",
    )
    o_ms = tmp_path / "ca_mswdp"
    o_dp = tmp_path / "ca_dp"
    j_ms = tmp_path / "ca_mswdp.json"
    j_dp = tmp_path / "ca_dp.json"
    for out_dir, jpath, extra in ((o_ms, j_ms, []), (o_dp, j_dp, ["--optim", "27"])):
        r = subprocess.run(
            [sys.executable, "-m", "grandma.compound_additivity",
             "--st", str(st_file), "--gts", str(gt_file),
             "--out", str(out_dir), "--top-k", "4", "--procs", "1", "--json", str(jpath), *extra],
            cwd=str(REPO), capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr + r.stdout

    d_ms = json.loads(j_ms.read_text(encoding="utf-8"))
    d_dp = json.loads(j_dp.read_text(encoding="utf-8"))
    assert len(d_ms) > 0, "Expected >= 1 scored compound set on 2-event synthetic dataset"
    assert d_ms == d_dp
    ms_log = (o_ms / "compound_additivity.log").read_text(encoding="utf-8", errors="replace")
    assert "Engine mswdp:" in ms_log and "Building selected MUL-trees" in ms_log, ms_log
