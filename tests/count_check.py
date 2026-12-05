"""Leaf-count check for a finished run: final MUL-tree leaf counts (by species) vs input species
tree + the copies added by each passed event of the best universe (mt_tree minus in_tree).
Exact whenever no glue expansion over split-made copies happens (then the final can exceed it).
Usage: python count_check.py <run_dir> [<run_dir> ...]   (st.tre in each run's parent folder)"""
import json, os, sys
from collections import Counter
from ete3 import Tree

def pure(n): return n.split('|', 1)[0].replace('*', '')
def leaves(nw): return Counter(pure(l.name) for l in Tree(nw, format=1).iter_leaves())

for d in sys.argv[1:]:
    best_path = f"{d}/best_history.json"
    if os.path.exists(best_path):
        best = json.load(open(best_path))
        ev = [v for v in best.values() if v.get('passed')]
    else:
        hist = json.load(open(f"{d}/history.json"))
        ev = [e for events in hist.values() for e in (events if isinstance(events, list) else [events]) if isinstance(e, dict) and e.get('passed')]
    if not ev:
        print(d, "no passed events"); continue
    st = Tree(open(os.path.join(os.path.dirname(os.path.abspath(d)), "st.tre")).read().strip(), format=1)
    exp = Counter(l.name for l in st.iter_leaves())
    for v in ev:
        add = leaves(v['mt_tree']); add.subtract(leaves(v['in_tree']))
        exp.update(+add)
    fin = leaves(open(f"{d}/final_multree.tre").read().strip())
    diff = {k: fin[k] - exp[k] for k in set(fin) | set(exp) if fin[k] != exp[k]}
    print(f"{d:22} events={len(ev):2}  final-expected per species: {diff if diff else 'none (exact)'}")
