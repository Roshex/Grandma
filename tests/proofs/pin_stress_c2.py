"""
Pinning with TWO copies (single-target candidates at depth 0): stress test with units whose
splitting saves many duplications - pairs of same-species leaves - under several weightings.
Checks pairwise pinning (multi-species donors) and the sweep's pinning (all donors) against
brute force. Theory (proofs doc): sound whenever dup_cost <= loss_cost.
Usage: python pin_stress_c2.py <seed> <n>
"""
import sys, random, json
from collections import Counter
import os; sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_engine as V
import pin_search as P
from ete3 import Tree
from grandma.models import SmrtTree
from grandma.core import ENGINE_RULE, MAXIMAL_RULE

WEIGHTS = [(1, 1), (1, 2), (2, 1), (3, 1), (5, 1)]
V.MAX_BRUTE = 70000

def pair_unit(donor, rng, n_pairs):
    nodes = []
    for _ in range(n_pairs):
        sp = rng.choice(donor)
        p = Tree(); p.add_child(name=f"g{rng.randrange(10**6)}_{sp}"); p.add_child(name=f"g{rng.randrange(10**6)}_{sp}")
        nodes.append(p)
    if rng.random() < 0.5:                          # an extra donor leaf: keeps the clade an 'engine' unit
        nodes.append(Tree(name=f"g{rng.randrange(10**6)}_{rng.choice(donor)}"))
    while len(nodes) > 1:
        a, b = rng.sample(range(len(nodes)), 2)
        p = Tree(); p.add_child(nodes[a]); p.add_child(nodes[b])
        nodes = [x for k, x in enumerate(nodes) if k not in (a, b)] + [p]
    return nodes[0]

if __name__ == "__main__":
    rng = random.Random(int(sys.argv[1])); N = int(sys.argv[2])
    stats, ex = Counter(), []
    for _ in range(N):
        st = SmrtTree(tree_obj=V.rand_tree([chr(97 + k) for k in range(rng.choice([4, 5, 6]))], rng))
        for md in rng.sample(V.candidates(st), 6):
            h1s, hxs = md.get_sister_clades()
            sets = [s for s in [h1s] + list(hxs) if s]
            donor = sorted({l.replace("*", "") for l in md.h_clade})
            if not sets:                              # single-species donors: pairwise never pins; build B from the sweep's view
                sis = md.mt.get_sis(md.h1_node)
                sets = [set(sis.get_leaf_names())] if sis is not None else []
                sets = [s for s in sets if not any(x.replace("*", "") in donor for x in s)]
            if not sets:
                continue
            for _ in range(3):
                U = pair_unit(donor, rng, rng.choice([2, 3, 4, 5]))
                B = P.rand_clade(sorted(rng.choice(sets)), rng, 1)
                G = Tree(); G.add_child(U); G.add_child(B)
                R = V.Recon(md.mt.ete_tree, V.mt_label)
                for cd, cl in WEIGHTS:
                    V.CD, V.CL = cd, cl
                    b = R.brute(G, V.gene_sp)
                    if b is None:
                        continue
                    for rule, rn in ((ENGINE_RULE, "eng"), (MAXIMAL_RULE, "max")):
                        s_pin, _, n_fixed = V.engine(G, md, None, rule, exact=True, pin=True)
                        tag = f"w{cd}{cl}_{rn}"
                        if n_fixed:
                            stats[tag + ("_pair_eq" if s_pin == b else "_pair_DIFF")] += 1
                            if s_pin != b and len(ex) < 10:
                                ex.append(dict(kind="pair", w=(cd, cl), rule=rn, mt=md.mt.ete_tree.write(format=9), G=G.write(format=9), pinned=s_pin, brute=b))
                        before = len(ex)
                        P.sweep_vs_pairwise(st, md, G, rule, stats, ex, tag)
                        s_free, _, _ = V.engine(G, md, None, rule, exact=True, pin=False)
                        if s_free != b:
                            stats[tag + "_UNPINNED_DIFF"] += 1
    print(json.dumps(dict(sorted(stats.items()))))
    for e in ex:
        print("EX", json.dumps(e))
