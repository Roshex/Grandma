import sys, random, itertools, heapq
from collections import Counter
import os; sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_engine as V
from ete3 import Tree
rng = random.Random(7)

# (1) Descent lemma: moving the image of a gene-tree node p from x to a descendant x' raises the cost of
#     everything outside subtree(p) by at most loss*(d(x') - d(x)).
bad = n = 0
for _ in range(3000):
    S = V.rand_tree([chr(97 + k) for k in range(rng.choice([4, 5, 6]))], rng)
    R = V.Recon(S, lambda l: l.name)
    labels = S.get_leaf_names()
    G = V.rand_tree([f"g{k}_{rng.choice(labels)}" for k in range(rng.choice([3, 4, 5, 6]))], rng)
    p = rng.choice([u for u in G.traverse() if not u.is_root()])
    for cd, cl in ((1, 1), (3, 1), (1, 3)):
        V.CD, V.CL = cd, cl
        def ext(x):                    # cost with p's clade contracted to one leaf mapped to x
            H = G.copy(); q = [u for u in H.traverse() if u.get_leaf_names() == p.get_leaf_names() and len(u) == len(p)][0]
            for c in list(q.children): c.detach()
            q.name = "P"
            alpha = {l: (x if l is q else R.by_label[V.gene_sp(l)][0]) for l in H.iter_leaves()}
            return R.cost(H, alpha)
        nodes = list(S.traverse())
        x = rng.choice(nodes); x2 = rng.choice([x] + x.get_descendants())
        n += 1
        if ext(x2) - ext(x) > cl * (R.depth[x2] - R.depth[x]) + 1e-9: bad += 1
print("descent lemma:", n, "cases,", bad, "violations")
V.CD, V.CL = 1, 1

# (2) Split non-additivity example: T = ((x,a),(x*,b)), G = ((x1,x2),(a,b))
T = Tree("((x,a),(x*,b));")
R = V.Recon(T, V.mt_label)
G = Tree("((g1_x,g2_x),(g3_a,g4_b));")
print("split example: joint MP =", R.brute(G, V.gene_sp),
      "| outer (a,b) on (a,b):", V.Recon(Tree("(a,b);"), lambda l: l.name).brute(Tree("(g3_a,g4_b);"), V.gene_sp),
      "| inner pieces are single leaves (cost 0)")

# (3) top-K pruning of a min-plus AND/OR tree is exact for the K best totals
def brute(node):
    if node[0] == "leaf": return [node[1]]
    if node[0] == "or": return sorted(v for c in node[1] for v in brute(c))
    return sorted(sum(c) for c in itertools.product(*[brute(c) for c in node[1]]))
def pruned(node, K):
    if node[0] == "leaf": return [node[1]]
    if node[0] == "or": return heapq.nsmallest(K, [v for c in node[1] for v in pruned(c, K)])
    return heapq.nsmallest(K, (sum(c) for c in itertools.product(*[pruned(c, K) for c in node[1]])))
def rand_node(d):
    if d == 0 or rng.random() < 0.3: return ("leaf", rng.randint(-9, 9))
    kind = rng.choice(["or", "and"])
    return (kind, [rand_node(d - 1) for _ in range(rng.choice([1, 2, 3]))])
bad = 0
for _ in range(4000):
    t = rand_node(4); K = rng.choice([1, 2, 3, 5])
    if pruned(t, K) != brute(t)[:K]: bad += 1
print("top-K pruning: 4000 random AND/OR trees,", bad, "mismatches")

# (4) OSPA(p=1,c=1) with Jaccard base distance on finite MULTISETS: triangle inequality
from scipy.optimize import linear_sum_assignment
import numpy as np
def jd(a, b): return 0.0 if not a and not b else 1 - len(a & b) / len(a | b)
def ospa(X, Y):
    m, n = len(X), len(Y)
    if m == 0 and n == 0: return 0.0
    if m == 0 or n == 0: return 1.0
    C = np.array([[jd(x, y) for y in Y] for x in X]); r, c = linear_sum_assignment(C)
    return (C[r, c].sum() + abs(m - n)) / max(m, n)
def rand_ms():
    return [frozenset(rng.sample("abcde", rng.randint(1, 3))) for _ in range(rng.randint(0, 4))]
viol = 0
for _ in range(60000):
    X, Y, Z = rand_ms(), rand_ms(), rand_ms()
    if ospa(X, Z) > ospa(X, Y) + ospa(Y, Z) + 1e-12: viol += 1
print("OSPA/Jaccard on multisets: 60000 triples,", viol, "triangle violations")
