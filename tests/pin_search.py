"""
Targeted search: does sister-based pinning ever change the optimum?

For pipeline-built species trees (depth 0, or nested via 'model' events + relabelling), every
candidate MUL-tree with a non-empty (unblanked) sister set for some copy k is probed with gene
trees  ((U, B), w)  where U is a random clade over donor species (repeats allowed) and B a clade
over the labels of copy k's sister set - exactly the pattern check_pin pins to copy k.
Compared: production exact engine WITH pinning vs WITHOUT (unpinned exact == brute force, see
verify_engine.py), both unit rules, several weightings. Also the target sweep (its own pinning,
single-target candidates) against the unpinned pairwise engine.

Usage: python pin_search.py <seed> <n_trees>
"""
import sys, random, json
from collections import Counter
import os; sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import verify_engine as V
from ete3 import Tree
from grampack.models import SmrtTree, NameRegistry
from grampack.core import sweep_engine, ENGINE_RULE, MAXIMAL_RULE

WEIGHTS = [(1, 1), (2, 1), (3, 1), (1, 2)]

def rand_clade(labels, rng, n):
    return V.rand_tree([f"g{rng.randrange(10**6)}_{rng.choice(labels)}" for _ in range(n)], rng)

def probe_gts(md, rng, n=4):
    h1s, hxs = md.get_sister_clades()
    sets = [s for s in [h1s] + list(hxs) if s]
    if not sets:
        return []
    donor = sorted({l.replace("*", "") for l in md.h_clade})
    others = [l.name for l in md.mt.ete_tree.iter_leaves() if l.name.replace("*", "") not in donor]
    out = []
    for _ in range(n):
        sis = sorted(rng.choice(sets))
        U = rand_clade(donor, rng, rng.choice([2, 3, 4, 5, 6]))
        B = rand_clade(sis, rng, rng.choice([1, 1, 2]))
        p = Tree(); p.add_child(U); p.add_child(B)
        if others and rng.random() < 0.6:
            g = Tree(); g.add_child(p); g.add_child(Tree(name=f"g{rng.randrange(10**6)}_{rng.choice(others)}"))
            p = g
        out.append(p)
    return out

def sweep_vs_pairwise(st, md, G, rule, stats, ex, tag):
    """Single-target candidate on a singly labelled st: sweep (with its pinning) vs unpinned pairwise."""
    reg = V._REG.setdefault(id(st), (st, NameRegistry()))[1]   # make_lca caches: one registry per tree
    st.make_lca(reg)
    stf = st.flat_tree
    n2id = stf.name_id_to_node_id
    h = n2id[reg.get_id(md.h1_node.name)]
    t_name = md.mt.get_sis(md.hx_nodes[0]).name
    if reg.get_id(t_name) not in n2id:
        return
    t = n2id[reg.get_id(t_name)]
    gt = SmrtTree(tree_obj=G.copy()); gt.make_flat(reg)
    sw = sweep_engine(stf, V.CD, V.CL)
    vec = sw.score_all_targets(gt.flat_tree, stf, h, valid_targets=[t], rule=rule, exact=True, gray=True)
    s_sweep = float(vec[t])
    s_pair, _, _ = V.engine(G, md, None, rule, exact=True, pin=False)
    stats[f"{tag}_sweep" + ("_eq" if abs(s_sweep - s_pair) < 1e-9 else ("_above" if s_sweep > s_pair else "_BELOW"))] += 1
    if abs(s_sweep - s_pair) > 1e-9 and len(ex) < 12:
        ex.append(dict(kind="sweep", w=(V.CD, V.CL), rule=tag, st=st.ete_tree.write(format=9),
                       mt=md.mt.ete_tree.write(format=9), G=G.write(format=9), sweep=s_sweep, pairwise=s_pair))

def run(rng, stats, ex):
    n_ev = rng.choice([0, 0, 1, 1, 2])
    st = V.nested_st(rng, n_ev) if n_ev else SmrtTree(tree_obj=V.rand_tree([chr(97 + k) for k in range(rng.choice([4, 5, 6]))], rng))
    cands = V.candidates(st)
    for md in rng.sample(cands, min(8, len(cands))):
        gts = probe_gts(md, rng)
        if not gts:
            continue
        c = 1 + len(md.hx_nodes)
        for G in gts:
            for cd, cl in WEIGHTS:
                V.CD, V.CL = cd, cl
                for rule, rn in ((ENGINE_RULE, "eng"), (MAXIMAL_RULE, "max")):
                    s_pin, _, n_fixed = V.engine(G, md, None, rule, exact=True, pin=True)
                    s_free, _, _ = V.engine(G, md, None, rule, exact=True, pin=False)
                    tag = f"c{min(c, 3)}_w{cd}{cl}_{rn}"
                    if n_fixed == 0:
                        stats[tag + "_nopin"] += 1
                    else:
                        stats[tag + ("_pinned_eq" if s_pin == s_free else ("_pinned_ABOVE" if s_pin > s_free else "_pinned_BELOW"))] += 1
                        if s_pin != s_free and len(ex) < 12:
                            ex.append(dict(kind="pair", w=(cd, cl), rule=rn, mt=md.mt.ete_tree.write(format=9),
                                           G=G.write(format=9), pinned=s_pin, unpinned=s_free))
                    if c == 2 and n_ev == 0:
                        sweep_vs_pairwise(st, md, G, rule, stats, ex, tag)
    V.CD, V.CL = 1, 1

if __name__ == "__main__":
    rng = random.Random(int(sys.argv[1])); N = int(sys.argv[2])
    stats, ex = Counter(), []
    for _ in range(N):
        run(rng, stats, ex)
    print(json.dumps(dict(sorted(stats.items()))))
    for e in ex:
        print("EX", json.dumps(e))
