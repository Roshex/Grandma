"""The two pinning counterexamples quoted in the proofs document, checked by brute force and the engine."""
import sys
import os; sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_engine as V
import pin_search as P
from ete3 import Tree
from grandma.models import SmrtTree
from grandma.core import ENGINE_RULE, MAXIMAL_RULE

# (1) three copies, unit costs: depth 0 ((a,b),(c,d)), event (c,d) above b, relabelled; then the
#     Model candidate grafting (c,d) above both copies of its lineage.
def three_copy_example():
    st0 = SmrtTree(tree_obj=Tree("((a,b),(c,d));", format=9))
    ev = [m for m in V.candidates(st0) if sorted(m.h1_node.get_leaf_names()) == ["c", "d"]
          and m.mt.get_sis(m.hx_nodes[0]) is not None and m.mt.get_sis(m.hx_nodes[0]).name == "b"][0]
    ev.rename_marked_nodes(0, 0)
    st1 = ev.mt
    md = [m for m in V.candidates(st1) if sorted(m.h1_node.get_leaf_names()) == ["c", "d"] and len(m.hx_nodes) == 2][0]
    return st1, md

if __name__ == "__main__":
    st1, md = three_copy_example()
    print("depth-1 species tree:", st1.ete_tree.write(format=9))
    print("candidate (model, 3 copies):", md.mt.ete_tree.write(format=9), "| sister sets:", md.get_sister_clades())
    G = Tree("(((g1_c,g2_d),(g3_c,g4_d)),g5_c|0.1);")
    V.CD, V.CL = 1, 1
    R = V.Recon(md.mt.ete_tree, V.mt_label)
    print("  G =", G.write(format=9), "| brute force:", R.brute(G, V.gene_sp),
          "| engine, maximal + pin:", V.engine(G, md, None, MAXIMAL_RULE, True, True)[0],
          "| maximal, no pin:", V.engine(G, md, None, MAXIMAL_RULE, True, False)[0])

if __name__ == "__main__":
    # (2) two copies, dup = 5 * loss (target sweep pins single-species donors)
    st = SmrtTree(tree_obj=Tree("((c,d),(a,b));", format=9))
    md2 = [m for m in V.candidates(st) if m.h1_node.name == "a" and m.mt.get_sis(m.hx_nodes[0]).get_leaf_names() == ["c", "d"]][0]
    print("candidate (2 copies):", md2.mt.ete_tree.write(format=9))
    G2 = Tree("((((g1_a,g2_a),(g3_a,g4_a)),(g5_a,g6_a)),g7_b);")
    for cd, cl in ((1, 1), (5, 1)):
        V.CD, V.CL = cd, cl
        stats, ex = P.Counter(), []
        P.sweep_vs_pairwise(st, md2, G2, MAXIMAL_RULE, stats, ex, "x")
        R2 = V.Recon(md2.mt.ete_tree, V.mt_label)
        print(f"  dup={cd} loss={cl}: brute force {R2.brute(G2, V.gene_sp)}; sweep vs pairwise: {dict(stats)} {ex[0]['sweep'] if ex else ''}")
