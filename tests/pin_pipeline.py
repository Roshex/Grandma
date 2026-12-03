"""
Production-path check of the pinning restriction: GeneTreeManager.cull + Reconciler.recon_all
(pairwise, multi-copy) and the sweep worker (two copies), against brute force.
Usage: python pin_pipeline.py            (the two counterexamples)
       python pin_pipeline.py <seed> <n> (random targeted cases, as pin_search.py)
"""
import os, sys, random, json, tempfile, shutil
from collections import Counter
from pathlib import Path
sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import verify_engine as V
import pin_search as P
from ete3 import Tree
from grampack.config import TaskConfig
from grampack.logger import GranLogger
from grampack.models import SmrtTree, MulTree, NameRegistry
from grampack.ops import GeneTreeManager
from grampack.reconcile import Reconciler, _worker_sweep_single
from grampack.core import MAXIMAL_RULE, ENGINE_RULE

LOG = GranLogger.dummy()

def pairwise_pipeline(md: MulTree, gts, weights, optim, rule):
    """Score ONE candidate through cull + recon_all (no sweep)."""
    out = Path(tempfile.mkdtemp(prefix="pinpipe_"))
    try:
        tcf = TaskConfig(st=md.mt, gts=None, output_dir=out, mode="single", weights=weights,
                         optim=optim, unit_rule=rule, group_cap=99)
        reg = V._REG.setdefault(id(md), (md, NameRegistry()))[1]   # make_lca caches: one registry per tree
        gene_trees = {i: SmrtTree(tree_obj=g.copy()) for i, g in enumerate(gts)}
        for g in gene_trees.values(): g.make_flat(reg)
        md.mt.make_lca(reg)
        mts = {1: md}
        gm = GeneTreeManager(tcf, LOG, 1, 'delete')
        gm.cull(mts, gene_trees, reg)
        rc = Reconciler(tcf, LOG, 1, 'delete', False)
        rc.rep_of = gm.rep_of
        scores, _ = rc.recon_all(mts, gene_trees, reg, retmap=False)
        return dict(scores)[1]
    finally:
        shutil.rmtree(out, ignore_errors=True)

def sweep_worker(st: SmrtTree, md: MulTree, gts, weights, rule):
    reg = V._REG.setdefault(id(st), (st, NameRegistry()))[1]; st.make_lca(reg); stf = st.flat_tree
    n2id = stf.name_id_to_node_id
    h = n2id[reg.get_id(md.h1_node.name)]
    t = n2id[reg.get_id(md.mt.get_sis(md.hx_nodes[0]).name)]
    flats = {}
    for i, g in enumerate(gts):
        s = SmrtTree(tree_obj=g.copy()); s.make_flat(reg); flats[i] = s.flat_tree
    state = dict(st_flat=stf, flat_gts=flats, weights={}, dup_cost=weights[0], loss_cost=weights[1],
                 valid_t={md.h1_node.name: [t]}, use_exact=True, rule=rule, use_gray=True)
    _, vt, totals = _worker_sweep_single(state, (md.h1_node.name, h))
    return float(totals[0])

def brute(md, gts, weights):
    V.CD, V.CL = weights
    R = V.Recon(md.mt.ete_tree, V.mt_label)
    return sum(R.brute(g, V.gene_sp) for g in gts)

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # (1) three copies, unit costs
        from counterexamples import three_copy_example
        st1, md = three_copy_example()
        G = [Tree("(((g1_c,g2_d),(g3_c,g4_d)),g5_c|0.1);")]
        print("3 copies, unit costs: pipeline", pairwise_pipeline(md, G, (1, 1), 11, MAXIMAL_RULE),
              "| brute force", brute(md, G, (1, 1)))
        # (2) two copies, dup = 5 x loss
        st = SmrtTree(tree_obj=Tree("((c,d),(a,b));", format=9))
        md2 = [m for m in V.candidates(st) if m.h1_node.name == "a" and m.mt.get_sis(m.hx_nodes[0]).get_leaf_names() == ["c", "d"]][0]
        G2 = [Tree("((((g1_a,g2_a),(g3_a,g4_a)),(g5_a,g6_a)),g7_b);")]
        for w in ((1, 1), (5, 1)):
            print(f"2 copies, weights {w}: sweep", sweep_worker(st, md2, G2, w, MAXIMAL_RULE),
                  "| pairwise", pairwise_pipeline(md2, G2, w, 11, MAXIMAL_RULE), "| brute force", brute(md2, G2, w))
    else:
        rng = random.Random(int(sys.argv[1])); stats = Counter(); ex = []
        for _ in range(int(sys.argv[2])):
            n_ev = rng.choice([0, 1, 1, 2])
            st = V.nested_st(rng, n_ev) if n_ev else SmrtTree(tree_obj=V.rand_tree([chr(97 + k) for k in range(rng.choice([4, 5]))], rng))
            for md in rng.sample(V.candidates(st), 4):
                gts = P.probe_gts(md, rng, n=2)
                if not gts: continue
                c = 1 + len(md.hx_nodes)
                for w in ((1, 1), (3, 1)):
                    b = brute(md, gts, w)
                    if b is None: continue
                    for rule, rn in ((ENGINE_RULE, "eng"), (MAXIMAL_RULE, "max")):
                        s = pairwise_pipeline(md, gts, w, 11, rule)
                        key = f"c{min(c,3)}_w{w[0]}{w[1]}_{rn}_pair"
                        stats[key + ("_eq" if abs(s - b) < 1e-9 else "_DIFF")] += 1
                        if abs(s - b) > 1e-9 and len(ex) < 5: ex.append((key, md.mt.ete_tree.write(format=9), [g.write(format=9) for g in gts], s, b))
                        if c == 2 and n_ev == 0:
                            sw = sweep_worker(st, md, gts, w, rule)
                            stats[f"c2_w{w[0]}{w[1]}_{rn}_sweep" + ("_eq" if abs(sw - b) < 1e-9 else "_DIFF")] += 1
        print(json.dumps(dict(sorted(stats.items()))))
        for e in ex: print("EX", e)
