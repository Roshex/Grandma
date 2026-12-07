"""Tree operations: polytomy solver, MUL-tree recovery, eNewick serialization, backbone assessment, and orthology."""
from __future__ import annotations

import itertools
import random
from collections import deque
from itertools import combinations

from ete3 import Tree

from conftest import EXAMPLE, canon_file, grandma
from grandma.config import TaskConfig
from grandma.core import PairwiseRecon
from grandma.logger import GranLogger
from grandma.main import Engine
from grandma.models import MulTree, NameRegistry, SmrtTree, splitSpec
from grandma.ops import TreeLoader
from grandma.orthology import GeneOrthology, MulIndex, _event_cost
from grandma.polsolver import resolve_polytomies, root_and_resolve, score_with_polsolver
from grandma.recover import RecoveryError, RecoveryPlan, backbone_tree, tree_canon

_SPLIT_COPY_MT = "((a,b),(c,((a,b),d)));"
_SPLIT_COPY_GTS = (
    "((1_a,1_b),(1_c,((2_a,2_b),1_d)));\n((1_b,(1_c,(1_a,1_d))),2_b);\n"
    "((1_a,1_b),(1_c,1_d));\n(((1_a,1_d),1_c),(2_a,1_b));\n"
)


# ================================================================================================
# Polytomy resolution & joint rooting (grandma.polsolver)
# ================================================================================================

def test_polsolver_exact_against_brute_force_and_large_polytomies(tmp_path):
    """PolytomySolver matches exhaustive brute force over all (2d-3)!! topologies across leaf &
    internal-node mappings and arbitrary (dup, loss) weights, handles nested & deep caterpillar
    polytomies (d=1200) without RecursionError, and integrates cleanly via TreeLoader(-r best)."""
    rng = random.Random(123)

    def rand_st(n_taxa):
        nodes = [Tree(name=f"S{i}") for i in range(n_taxa)]
        while len(nodes) > 1:
            a, b = rng.sample(range(len(nodes)), 2)
            p = Tree()
            p.add_child(nodes[a])
            p.add_child(nodes[b])
            nodes = [x for k, x in enumerate(nodes) if k not in (a, b)] + [p]
        return nodes[0]

    def clade_for(sn, ctr):
        if sn.is_leaf():
            ctr[0] += 1
            return Tree(name=f"g{ctr[0]}_{sn.name}")
        l1 = rng.choice(list(sn.children[0].iter_leaves()))
        l2 = rng.choice(list(sn.children[1].iter_leaves()))
        t = Tree()
        ctr[0] += 1
        t.add_child(Tree(name=f"g{ctr[0]}_{l1.name}"))
        ctr[0] += 1
        t.add_child(Tree(name=f"g{ctr[0]}_{l2.name}"))
        return t

    def all_bin(idxs):
        if len(idxs) == 1:
            return [idxs[0]]
        if len(idxs) == 2:
            return [(idxs[0], idxs[1])]
        out = []
        f, rest = idxs[0], idxs[1:]
        for sz in range(len(rest)):
            for lr in itertools.combinations(rest, sz):
                l = [f] + list(lr)
                ls = set(l)
                r = [x for x in rest if x not in ls]
                for lt in all_bin(l):
                    for rt in all_bin(r):
                        out.append((lt, rt))
        return out

    def mat(spec, chs):
        if isinstance(spec, int):
            return chs[spec].copy()
        n = Tree()
        n.add_child(mat(spec[0], chs))
        n.add_child(mat(spec[1], chs))
        return n

    for _ in range(12):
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
                gw = SmrtTree(tree_obj=gt)
                gw.make_flat(reg)
                pol_sc, _ = pr.reconcile_sl(gw.flat_tree, st.flat_tree, registry=reg)

                bf_sc = float("inf")
                for topo in all_bin(list(range(d))):
                    tw = SmrtTree(tree_obj=mat(topo, chs))
                    tw.make_flat(reg)
                    sc, _ = pr.reconcile_sl(tw.flat_tree, st.flat_tree, registry=reg)
                    if sc < bf_sc:
                        bf_sc = sc
                assert pol_sc == bf_sc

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

    gt_para = Tree()
    for i in range(50):
        gt_para.add_child(Tree(name=f"p{i}_{leaves20[0].name}"))
    assert resolve_polytomies(gt_para, st20, (2, 1)) == 49 * 2.0
    assert all(len(n.children) in (0, 2) for n in gt_para.traverse())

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
    assert resolve_polytomies(gt_cat, st_cat, (1, 1)) == 0.0
    assert all(len(n.children) in (0, 2) for n in gt_cat.traverse())
    assert len(list(gt_cat.iter_leaves())) == 1200

    gt_zero = Tree("(1_A,1_B,1_C,2_A,2_B);", format=1)
    st_e2e = SmrtTree(newick="(((A,B),C),(D,E));", frmt=1)
    assert resolve_polytomies(gt_zero, st_e2e, (0, 0)) == 0.0
    assert all(len(n.children) in (0, 2) for n in gt_zero.traverse())
    assert set(gt_zero.iter_leaf_names()) == {"1_A", "1_B", "1_C", "2_A", "2_B"}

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
    """Exact joint rooting + polytomy resolution handles star/root polytomies (deg >= 4) and
    unrooted non-binary trees identically to exhaustive brute force."""
    st_e2e = SmrtTree(newick="(((A,B),C),(D,E));", frmt=1)
    reg_e2e = NameRegistry()
    st_e2e.make_lca(reg_e2e)

    for tag, nwk in (("star", "(1_A,1_B,1_C,1_D,1_E,2_A,2_B);"), ("unr", "(1_A,1_B,(1_C,1_D,1_E,2_A,2_B));")):
        tcf = TaskConfig(st=st_e2e, gts=nwk, output_dir=tmp_path, mode="single", repair="best", weights=(1, 1))
        gts = TreeLoader.gene_trees(tcf, GranLogger(tmp_path / f"{tag}.log", verbosity=0), st_e2e, registry=reg_e2e)
        assert len(gts) == 1
        gts[0].assert_topology
        gts[0].make_flat(reg_e2e)
        sc, _ = PairwiseRecon(1, 1, True).reconcile_sl(gts[0].flat_tree, st_e2e.flat_tree, registry=reg_e2e)
        assert sc == 1

    rng = random.Random(31415)

    def all_bin(items):
        if len(items) == 1:
            yield items[0]
            return
        if len(items) == 2:
            yield (items[0], items[1])
            return
        n = len(items)
        for r in range(1, n):
            for lidx in combinations(range(n), r):
                if 0 not in lidx:
                    continue
                ls = set(lidx)
                for lt in all_bin([items[i] for i in lidx]):
                    for rt in all_bin([items[i] for i in range(n) if i not in ls]):
                        yield (lt, rt)

    def mat(topo):
        if isinstance(topo, str):
            return Tree(name=topo)
        t = Tree()
        t.add_child(mat(topo[0]))
        t.add_child(mat(topo[1]))
        return t

    def splits(t):
        al = frozenset(t.iter_leaf_names())
        out = set()
        for n in t.traverse():
            if n.is_root() or n.is_leaf():
                continue
            s = frozenset(n.iter_leaf_names())
            o = al - s
            if len(s) >= 2 and len(o) >= 2:
                out.add(min(s, o, key=lambda x: (len(x), sorted(x))))
        return out

    def rand_st(n):
        nodes = [Tree(name=f"S{i}") for i in range(n)]
        while len(nodes) > 1:
            a = nodes.pop(rng.randrange(len(nodes)))
            b = nodes.pop(rng.randrange(len(nodes)))
            p = Tree()
            p.add_child(a)
            p.add_child(b)
            nodes.append(p)
        return nodes[0]

    topos5 = list(all_bin([f"g{i}" for i in range(5)]))
    for _ in range(30):
        st_t = rand_st(rng.randint(3, 6))
        st = SmrtTree(tree_obj=st_t)
        reg = NameRegistry()
        st.make_lca(reg)
        sp_names = [l.name for l in st_t.iter_leaves()]
        nmap = {f"g{i}": f"g{i}_{rng.choice(sp_names)}" for i in range(5)}

        base = mat(rng.choice(topos5))
        for l in base.iter_leaves():
            l.name = nmap[l.name]
        base.unroot()
        internals = [n for n in base.traverse() if not n.is_root() and not n.is_leaf()]
        for cn in rng.sample(internals, rng.randint(1, len(internals))):
            cn.delete(prevent_nondicotomic=False)
        req = splits(base)

        for w in ((1, 1), (2, 1)):
            pr = PairwiseRecon(w[0], w[1], True)
            bf_min = float("inf")
            for tp in topos5:
                c = mat(tp)
                for l in c.iter_leaves():
                    l.name = nmap[l.name]
                if not req.issubset(splits(c)):
                    continue
                cw = SmrtTree(tree_obj=c)
                cw.make_flat(reg)
                sc, _ = pr.reconcile_sl(cw.flat_tree, st.flat_tree, registry=reg)
                if sc < bf_min:
                    bf_min = sc

            gt_work = base.copy()
            alg_sc = root_and_resolve(gt_work, st, w)
            assert all(len(n.children) in (0, 2) for n in gt_work.traverse())
            assert req.issubset(splits(gt_work))
            assert score_with_polsolver(gt_work, st, w) == alg_sc
            gw = SmrtTree(tree_obj=gt_work)
            gw.make_flat(reg)
            real_sc, _ = pr.reconcile_sl(gw.flat_tree, st.flat_tree, registry=reg)
            assert alg_sc == real_sc == bf_min

    st20 = SmrtTree(tree_obj=rand_st(20))
    lvs20 = [l.name for l in st20.ete_tree.iter_leaves()]
    star200 = Tree()
    for i in range(200):
        star200.add_child(Tree(name=f"x{i}_{rng.choice(lvs20)}"))
    sc200 = root_and_resolve(star200, st20, (1, 1))
    assert all(len(n.children) in (0, 2) for n in star200.traverse())
    assert len(list(star200.iter_leaves())) == 200
    assert sc200 == score_with_polsolver(star200, st20, (1, 1))


# ================================================================================================
# MUL-tree recovery (grandma.recover) & eNewick serialization (grandma.models)
# ================================================================================================

def test_mul_tree_input_is_recovered(tmp_path):
    """A MUL-tree as the species tree: its events are recovered, and -m st-only stops there."""
    t = Tree((EXAMPLE / "notw" / "true_mul_tree.tre").read_text().strip(), format=1)
    for n in t.traverse():
        n.name = n.name.split("|", 1)[0] if n.is_leaf() else ""
    mul = tmp_path / "mul.tre"
    mul.write_text(t.write(format=9))
    out = tmp_path / "out"
    grandma("-s", mul, "-g", EXAMPLE / "notw" / "gene_trees.tre", "-o", out, "-m", "st-only", "-v", "0")
    assert "RECOVERING THE EVENTS OF THE INPUT MUL-TREE" in (out / "grandma.log").read_text()
    assert canon_file(out / "final_multree.tre") == canon_file(mul)


def test_recovery_maximal_peeling_and_prep_step_table(tmp_path):
    """RecoveryPlan.from_tree peels only maximal repeated subtrees, and _load_mul_input logs
    a formatted step/benchmark table."""
    en_1ev = "(((e,f),a),((((((w,x),(y,z))#H1,b),c),d),#H1));"
    mt_1ev = SmrtTree.unfold_enewick(en_1ev)
    plan = RecoveryPlan.from_tree(mt_1ev)
    assert len(plan.backbones) == 2 and plan.n_events == (1, 1) and len(plan.nodes) == 3

    st_2ev = Tree("(((e,f),a),(((((w,x),(y,z)),b),c),d));", format=1)
    mt_2ev = Tree("(((e,f),(a,(w,x))),((((((w,x),(y,z)),b),c),d),((w,x),(y,z))));", format=1)
    plan2 = RecoveryPlan.from_tree(mt_2ev)
    assert tree_canon(st_2ev) in plan2.backbones and plan2.n_events[0] == 2

    ds = EXAMPLE / "inpd"
    en_file = tmp_path / "inpd_net.tre"
    en_file.write_text(en_1ev + "\n")
    out_dir = tmp_path / "from_mt_bench"
    grandma("-s", en_file, "-g", ds / "gene_trees.tre", "-o", out_dir, "-m", "st-only", "--bench", "-v", "0")
    log = (out_dir / "grandma.log").read_text()
    assert f"Species tree input:                   {en_file}" in log
    assert "--- PREPARING INPUT MUL-TREE / NETWORK ---" in log
    assert "Current step" in log and "Step time (s)" in log
    assert "Decomposing input MUL-tree" in log and "Scoring candidate backbones" in log
    assert "1 graft(s) per decomposition, 2 possible backbone(s), 3 intermediate trees." in log
    assert "[WARNING]" not in log
    bench_file = out_dir / "grandma-prep-benchmarks.txt"
    assert bench_file.is_file()
    bench_txt = bench_file.read_text()
    for step_name in ("Reading species tree", "Decomposing input MUL-tree", "Scoring candidate backbones"):
        assert step_name in bench_txt


def test_recover_exact_astar_blocks_beam_and_maximal_toggle():
    """Exact Prime-Block A*, canonical symmetry breaking, upward graft reachability,
    autopolyploidy/nested blocks, maximal_only=False toggle, and Tier-2 Beam-A* fallback."""
    def _can_reach_target_upward(plan: RecoveryPlan, bb_canon: str) -> bool:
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

    sl = Tree("((A,B),(C,D));", format=1)
    p0 = RecoveryPlan.from_tree(sl)
    assert p0.n_events == (0, 0) and p0.backbones == (tree_canon(sl),) and not p0.is_heuristic

    special_cases = [
        ("((a,b),(a,b));", 1, {"(a,b)"}),
        ("(((a,b),(a,b)),c);", 1, {"((a,b),c)"}),
        ("(((a,a),b),((a,a),c));", 2, {"((a,b),c)", "((a,c),b)"}),
        ("(((((x,y),(x,y)),a),b),a);", 2, {"(((x,y),a),b)", "(((x,y),b),a)"}),
    ]
    for nwk, exp_k, exp_bbs in special_cases:
        exp_canon = {tree_canon(Tree(s + ";", format=1)) for s in exp_bbs}
        p = RecoveryPlan.from_tree(Tree(nwk, format=1))
        assert not p.is_heuristic and p.n_events == (exp_k, exp_k) and p.backbone_set == exp_canon
        for b in p.backbones:
            assert _can_reach_target_upward(p, b)

    en_1ev = "(((e,f),a),((((((w,x),(y,z))#H1,b),c),d),#H1));"
    mt_1ev = SmrtTree.unfold_enewick(en_1ev)
    p_max = RecoveryPlan.from_tree(mt_1ev, maximal_only=True)
    p_all = RecoveryPlan.from_tree(mt_1ev, maximal_only=False)
    assert len(p_max.backbones) == 2 and p_max.n_events == (1, 1) and len(p_max.nodes) == 3
    assert len(p_all.backbones) == 16 and p_all.n_events == (1, 4) and len(p_all.nodes) == 81

    rng = random.Random(2026)

    def _rand_st(n):
        nodes = [Tree(name=f"S{i}") for i in range(n)]
        while len(nodes) > 1:
            a = nodes.pop(rng.randrange(len(nodes)))
            b = nodes.pop(rng.randrange(len(nodes)))
            pr = Tree()
            pr.add_child(a)
            pr.add_child(b)
            nodes.append(pr)
        return nodes[0]

    def _graft(t):
        t = t.copy()
        y = rng.choice([n for n in t.traverse() if not n.is_root()])
        ins = set(y.iter_descendants())
        s = rng.choice([n for n in t.traverse() if n not in ins])
        cp = y.copy()
        pr = Tree()
        if s.is_root():
            pr.add_child(s)
            pr.add_child(cp)
            return pr
        par = s.up
        s.detach()
        pr.add_child(s)
        pr.add_child(cp)
        par.add_child(pr)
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

    blks = [f"((((T{i}_0,T{i}_1),T{i}_2),T{i}_3),(T{i}_0,T{i}_1))" for i in range(6)]
    t6_str = blks[0]
    for b in blks[1:]:
        t6_str = f"({t6_str},{b})"
    p6 = RecoveryPlan.from_tree(Tree(t6_str + ";", format=1))
    assert not p6.is_heuristic and p6.n_events == (6, 6) and len(p6.backbones) == 64 and len(p6.nodes) < 200
    assert _can_reach_target_upward(p6, p6.backbones[0])

    p_beam = RecoveryPlan.from_tree(Tree(t6_str + ";", format=1), max_nodes=10, beam_width=16)
    assert p_beam.is_heuristic and p_beam.n_events == (6, 6) and len(p_beam.backbones) >= 1
    assert _can_reach_target_upward(p_beam, p_beam.backbones[0])


def test_recover_peels_all_keeps_every_decomposition(tmp_path):
    """--recover-peels all keeps split-clade decompositions that default maximal peeling drops."""
    mt = Tree(_SPLIT_COPY_MT, format=9)
    split = {tree_canon(Tree(s, format=9)) for s in ("(b,(c,(a,d)));", "(a,(c,(b,d)));")}
    p_min = RecoveryPlan.from_tree(mt)
    p_all = RecoveryPlan.from_tree(mt, maximal_only=False)
    assert p_min.n_events == (1, 1) and not split & set(p_min.backbones)
    assert p_all.n_events == (1, 2) and split <= set(p_all.backbones)
    assert set(p_min.backbones) < set(p_all.backbones) and len(p_all.backbones) == 4

    (tmp_path / "mt.tre").write_text(_SPLIT_COPY_MT + "\n")
    (tmp_path / "gt.tre").write_text(_SPLIT_COPY_GTS)
    for peels, n_bb, tag in (("min", 2, ""), ("all", 4, " [all peels]")):
        out = tmp_path / peels
        grandma("-s", tmp_path / "mt.tre", "-g", tmp_path / "gt.tre", "-o", out, "-m", "st-only",
                "--recover-peels", peels, "-v", "0")
        log = (out / "grandma.log").read_text()
        assert f"{n_bb} possible backbone(s)" in log and f"intermediate trees{tag}." in log
        assert canon_file(out / "final_multree.tre") == tree_canon(mt)


def test_recover_peels_all_falls_back_to_min(tmp_path, monkeypatch):
    """When the full peel DAG exceeds its node budget, the run warns and recovers with min peels."""
    def overflow(cls, *a, **k):
        raise RecoveryError("more than 0 intermediate trees: too many events to enumerate their orderings")

    monkeypatch.setattr(RecoveryPlan, "_build_full_bfs", classmethod(overflow))
    (tmp_path / "mt.tre").write_text(_SPLIT_COPY_MT + "\n")
    (tmp_path / "gt.tre").write_text(_SPLIT_COPY_GTS)
    grandma("-s", tmp_path / "mt.tre", "-g", tmp_path / "gt.tre", "-o", tmp_path / "o",
            "-m", "st-only", "--recover-peels", "all", "-v", "0")
    log = (tmp_path / "o" / "grandma.log").read_text()
    assert "--recover-peels all: more than 0 intermediate trees" in log
    assert "2 possible backbone(s), 3 intermediate trees." in log and "[all peels]" not in log
    assert canon_file(tmp_path / "o" / "final_multree.tre") == canon_file(tmp_path / "mt.tre")


def test_enewick_output_st_compliance_and_roundtrip(tmp_path):
    """eNewick (#H) serialization complies with input ST backbone (mutual grafts, autopolyploidy,
    nested events) and round-trips losslessly through -m st-only."""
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
                    n.detach()
                    changed = True
        while len(t.children) == 1 and not t.is_leaf():
            c = t.children[0].detach()
            t.children = []
            for gc in list(c.children):
                t.add_child(gc.detach())
            t.name = c.name if c.is_leaf() else ""
        for n in list(t.traverse("postorder")):
            if not n.is_root() and len(n.children) == 1:
                n.delete(prevent_nondicotomic=False)
            elif not n.is_leaf():
                n.name = ""
        return t

    st_mut = Tree("((A,C),(B,D));", format=1)
    mt_mut = SmrtTree(newick="(((A,B|1.1),C),((B,A|2.1),D));", frmt=1)
    en_mut = mt_mut.to_enewick()
    assert tree_canon(SmrtTree.unfold_enewick(en_mut)) == tree_canon(mt_mut.ete_tree)
    assert tree_canon(_strip_refs(en_mut)) == tree_canon(st_mut)

    st_auto = Tree("((A,B),C);", format=1)
    mt_auto = SmrtTree(newick="(((A,A|0.1),B),(C,(A|1.1,A|1.2)));", frmt=1)
    en_auto = mt_auto.to_enewick()
    assert tree_canon(SmrtTree.unfold_enewick(en_auto)) == tree_canon(mt_auto.ete_tree)
    assert tree_canon(_strip_refs(en_auto)) == tree_canon(st_auto)

    st_plain = SmrtTree(newick="((A,B),(C,D));", frmt=1)
    assert "#" not in st_plain.to_enewick()
    assert tree_canon(Tree(st_plain.to_enewick(), format=1)) == tree_canon(st_plain.ete_tree)

    for bad in ("((#H1,A)#H1,B);", "((A,B),(C,#H9));"):
        try:
            SmrtTree.unfold_enewick(bad)
            raise AssertionError(f"Expected ValueError for {bad}")
        except ValueError:
            pass

    ds = EXAMPLE / "notw"
    st_orig = Tree((ds / "species_tree.tre").read_text().strip(), format=1)
    for mode in ("single", "serial"):
        out = tmp_path / mode
        grandma("-s", ds / "species_tree.tre", "-g", ds / "gene_trees.tre", "-o", out, "-m", mode, "-v", "0")
        en_file = out / "final_enriched_newick.tre"
        assert en_file.is_file()
        en_str = en_file.read_text().strip()
        assert "#H1" in en_str and tree_canon(_strip_refs(en_str)) == tree_canon(st_orig)
        rt_out = tmp_path / f"{mode}_rt"
        grandma("-s", en_file, "-g", ds / "gene_trees.tre", "-o", rt_out, "-m", "st-only", "-v", "0")
        assert canon_file(out / "final_multree.tre") == canon_file(rt_out / "final_multree.tre")


# ================================================================================================
# Post-run backbone assessment, orthology, and clade operations
# ================================================================================================

def test_backbone_assessment_counts_grafts():
    """--assess-backbone counts graft references (a clade present three times is two grafts)."""
    three = SmrtTree(newick="(((A,B),(A|0.1,B|0.1)),((A|1.1,B|1.1),C));", frmt=1)
    assert Engine.enewick_grafts(three.to_enewick()) == 2
    nested = SmrtTree(newick="(((A,A|0.1),B),(C,(A|1.1,A|1.2)));", frmt=1)
    assert Engine.enewick_grafts(nested.to_enewick()) == 2


def test_post_run_assess_backbone_end_to_end(tmp_path):
    """End-to-end --assess-backbone across chimeric ST recovery, re-run confirmation, 0-event skip,
    --repair best + -q harmonic, and split mode."""
    wrong_st = "((e,f),((((x,y),b),c),(d,z)));"
    true_st1 = "((e,f),(((((x,y),z),b),c),d));"
    true_mt = "((e,f),(((((x,y),z),b),c),(d,((x,y),z))));"
    gts = (
        ["((1_e,1_f),((((((1_x,1_y),1_z),1_b),1_c),(1_d,((2_x,2_y),2_z)))));"] * 15
        + ["((1_e,1_f),((((1_x,1_y),1_b),1_c),(1_d,1_z)));"] * 10
        + ["((1_e,1_f),(((((1_x,1_y),1_z),1_b),1_c),1_d));"] * 3
        + ["((1_e,1_f),((1_b,1_c),(1_d,((1_x,1_y),1_z))));"] * 2
    )
    st_f, gt_f = tmp_path / "wrong_st.tre", tmp_path / "gts.tre"
    st_f.write_text(wrong_st + "\n")
    gt_f.write_text("\n".join(gts) + "\n")

    out_wrong = tmp_path / "wrong_run"
    res1 = grandma("-s", st_f, "-g", gt_f, "-o", out_wrong, "-m", "full", "--assess-backbone", "-v", "0").result
    ba1 = res1["backbone_assessment"]
    assert ba1 is not None and ba1["status"] == "ok" and ba1["verdict"] == "BETTER_BACKBONE_FOUND"
    assert ba1["best_backbone_score"] < ba1["input_st_score"]
    assert ba1["alt_backbone_file"] is not None and ba1["alt_backbone_file"].is_file() and ba1["report_file"].is_file()
    assert tree_canon(Tree(ba1["alt_backbone_file"].read_text().strip(), format=1)) == tree_canon(Tree(true_st1, format=1))
    log1 = (out_wrong / "grandma.log").read_text()
    assert "Post-run backbone assessment:" in log1 and "--- POST-RUN BACKBONE ASSESSMENT ---" in log1
    assert "Consider re-running GRANDMA with -s" in log1

    out_fixed = tmp_path / "fixed_run"
    res2 = grandma("-s", ba1["alt_backbone_file"], "-g", gt_f, "-o", out_fixed,
                   "-m", "full", "--assess-backbone", "-v", "0").result
    assert tree_canon(res2["final_tree"].ete_tree) == tree_canon(Tree(true_mt, format=1))
    ba2 = res2["backbone_assessment"]
    assert ba2["status"] == "ok" and ba2["verdict"] == "INPUT_ST_CONSISTENT"
    assert ba2["min_events"] == 1 and ba2["inferred_events"] == 1 and ba2["alt_backbone_file"] is None

    sl_gt = tmp_path / "sl_gts.tre"
    sl_gt.write_text("((1_e,1_f),(((((1_x,1_y),1_z),1_b),1_c),1_d));\n" * 5)
    res_z = grandma("-s", ba1["alt_backbone_file"], "-g", sl_gt, "-o", tmp_path / "zero_ev",
                    "-m", "single", "--assess-backbone", "-v", "0").result
    assert res_z["backbone_assessment"]["status"] == "skipped_singly_labelled"

    poly_gt = tmp_path / "poly_gts.tre"
    poly_gt.write_text("(1_e,1_f,((((1_x,1_y,1_z),1_b),1_c),(1_d,((2_x,2_y),2_z))));\n" * 5)
    res_r = grandma("-s", ba1["alt_backbone_file"], "-g", poly_gt, "-o", tmp_path / "repair_assess",
                    "-m", "single", "-r", "best", "-q", "harmonic", "--assess-backbone", "-v", "0").result
    assert res_r["backbone_assessment"]["status"] == "ok"

    ds = EXAMPLE / "notw"
    res_sp = grandma("-s", ds / "species_tree.tre", "-g", ds / "gene_trees.tre", "-o", tmp_path / "split_assess",
                     "-m", "split", "--assess-backbone", "-v", "0").result
    assert res_sp["backbone_assessment"]["status"] == "ok" and res_sp["backbone_assessment"]["report_file"].is_file()


def test_orthologies_output(tmp_path):
    """--orthologies classifies the gene copies of every input gene tree against the final MUL-tree."""
    d = EXAMPLE / "semi"
    out = tmp_path / "o"
    grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", out, "-m", "serial", "-i", "3",
            "--optim", "15", "-v", "0", "--orthologies")
    lines = [l for l in (out / "grandma-orthologies.txt").read_text().splitlines() if not l.startswith("#")]
    assert len(lines) == len([l for l in (d / "gene_trees.tre").read_text().split() if l.strip()])
    assert "1_y-2_y-HOMEOLOG" in lines[0].split("\t") and "1_z-2_z-HOMEOLOG" in lines[0].split("\t")
    assert (out / "grandma-labeled-trees.txt").read_text().count("@") > 0


def test_orthology_dp_equals_brute_force():
    """The orthology DP matches brute force over every allele map: score, tie count, events, and copies."""
    import verify_engine as V

    rng = random.Random(1)
    checked = 0
    for _ in range(6):
        st = V.nested_st(rng, rng.choice([0, 1]))
        labels = sorted({l.name.replace("*", "").split("|")[0] for l in st.ete_tree.iter_leaves()})
        for md in V.candidates(st):
            mi = MulIndex(md.mt)
            g = V.rand_gt(labels, rng, rng.randint(2, 7))
            leaves, post = list(g.iter_leaves()), list(g.traverse("postorder"))
            opts = [mi.copies[splitSpec(l.name)] for l in leaves]
            best, maps = float("inf"), []
            for combo in itertools.product(*opts):
                img, cost, ev = dict(zip(leaves, combo)), 0, {}
                for u in post:
                    if not u.is_leaf():
                        a, b = u.children
                        m, c = _event_cost(mi, img[a], img[b], 1, 1)
                        img[u], cost, ev[u] = m, cost + c, ("dup" if m in (img[a], img[b]) else "spec", m)
                cost += mi.depth[img[post[-1]]]
                if cost < best:
                    best, maps = cost, [(img, ev)]
                elif cost == best:
                    maps.append((img, ev))
            go = GeneOrthology(g, mi, 1, 1)
            assert (go.score, go.n_maps) == (best, len(maps))
            for u in post:
                if u.is_leaf():
                    assert go.copies[u] == sorted({im[u] for im, _ in maps})
                else:
                    assert go.events[u] == {e[u] for _, e in maps}
            checked += 1
    assert checked > 50


def test_one_leaf_donor_clade_is_found():
    """A one-species donor clade must resolve to its leaf node (not the root)."""
    mul = MulTree(mt=SmrtTree(newick="((a,(b,y*)),(c,(d,y)));", frmt=1), h_clade=["y"])
    node = MulTree._find_node_by_clade(mul.mt, {"y"})
    assert node is not None and node.name == "y"
    assert MulTree._find_node_by_clade(mul.mt, {"y*"}).name == "y*"
