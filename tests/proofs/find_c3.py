"""Smallest production 3-copy candidate where pinning loses at unit costs, for gene trees (((x,y),(x,y)),z)."""
import sys, random
import os; sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_engine as V
from ete3 import Tree
from grandma.models import SmrtTree
from grandma.core import ENGINE_RULE, MAXIMAL_RULE
best = None
for seed in range(400):
    rng = random.Random(seed)
    st0 = SmrtTree(tree_obj=V.rand_tree([chr(97 + k) for k in range(4)], rng))
    cs = [m for m in V.candidates(st0) if len(m.h1_node.get_leaf_names()) == 2]
    if not cs: continue
    md0 = rng.choice(cs); md0.rename_marked_nodes(0, 0); st1 = md0.mt
    for md in V.candidates(st1):
        if len(md.hx_nodes) != 2 or len(md.h1_node.get_leaf_names()) != 2: continue
        h1s, hxs = md.get_sister_clades()
        for sis in [h1s] + list(hxs):
            if not sis: continue
            x, y = md.h1_node.get_leaf_names()
            z = sorted(sis)[0]
            G = Tree(f"(((g1_{x},g2_{y}),(g3_{x},g4_{y})),g5_{z});")
            R = V.Recon(md.mt.ete_tree, V.mt_label)
            b = R.brute(G, V.gene_sp)
            s = V.engine(G, md, None, MAXIMAL_RULE, True, True)[0]
            if s != b:
                cand = (len(md.mt.ete_tree.write(format=9)), st1.ete_tree.write(format=9), md.mt.ete_tree.write(format=9), G.write(format=9), s, b, str((h1s, hxs)))
                if best is None or cand < best: best = cand
print(best)
