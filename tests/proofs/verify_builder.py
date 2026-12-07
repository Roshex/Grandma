"""MT builder at depth 0: (1) GRAMPA count sum_v (N - D(v) + 1); (2) filtered count = that - (N-1);
(3) soundness: every removed MT is isomorphic to a kept one; (4) completeness: no two kept MTs are
isomorphic (pure-labelled canonical forms). Usage: python verify_builder.py <seed> <n>"""
import sys, random, json
from collections import Counter
import os; sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_engine as V
from grandma.models import SmrtTree
from grandma.config import TaskConfig
from grandma.ops import MulTreeManager

def canon(t):
    def rec(n):
        return n.name.replace("*", "") if n.is_leaf() else "(" + ",".join(sorted(rec(c) for c in n.children)) + ")"
    return rec(t)

def build(st, redundant):
    tcf = TaskConfig(st=st, gts=None, output_dir=V.TMP, mode="single")
    mts, *_ = MulTreeManager(tcf, st, V.LOG).index(nesting="model", strict_constraint=False, allow_redundant_mts=redundant)
    return [v for k, v in sorted(mts.items()) if k != 0]

rng = random.Random(int(sys.argv[1])); stats = Counter()
for _ in range(int(sys.argv[2])):
    st = SmrtTree(tree_obj=V.rand_tree([chr(97 + k) for k in range(rng.choice([3, 4, 5, 6, 7]))], rng))
    T = st.ete_tree
    N = sum(1 for _ in T.traverse())
    grampa = sum(N - sum(1 for _ in v.traverse()) + 1 for v in T.traverse())
    full = build(st, True); kept = build(st, False)
    stats["grampa_count_ok" if len(full) == grampa else "grampa_count_BAD"] += 1
    stats["filtered_count_ok" if len(kept) == grampa - (N - 1) else "filtered_count_BAD"] += 1
    ck = Counter(canon(m.mt.ete_tree) for m in kept)
    cf = {canon(m.mt.ete_tree) for m in full}
    stats["sound_ok" if cf == set(ck) else "sound_BAD"] += 1
    stats["complete_ok" if max(ck.values()) == 1 else "complete_BAD"] += 1
print(json.dumps(dict(sorted(stats.items()))))
