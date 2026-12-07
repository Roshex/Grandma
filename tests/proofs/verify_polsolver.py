"""Prop. 9.1: independent brute-force check of grandma.polsolver: exact joint rooting and
polytomy resolution of unrooted non-binary gene trees, and exact rooted polytomy scores.

Brute force: every rooted binary tree on the gene leaves (n <= 7), kept when it refines the
input tree (every split of the input is a split of it), scored by a plain LCA reconciliation
written here (dup / loss counts on the species tree, plus loss_cost * depth of the root image,
GRANDMA's convention). Usage: python tests/verify_polsolver.py <seed> <trials>
"""
import json
import os
import random
import sys

sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from ete3 import Tree

from grandma.models import SmrtTree
from grandma.polsolver import root_and_resolve


def rand_binary(names, rng):
    nodes = [Tree(name=x) for x in names]
    while len(nodes) > 1:
        a = nodes.pop(rng.randrange(len(nodes)))
        b = nodes.pop(rng.randrange(len(nodes)))
        p = Tree()
        p.add_child(a)
        p.add_child(b)
        nodes.append(p)
    return nodes[0]


def all_rooted_binary(leaves):
    """Every rooted binary tree on `leaves`, as nested tuples."""
    if len(leaves) == 1:
        yield leaves[0]
        return
    first, rest = leaves[0], leaves[1:]
    # insert `first` on every edge (including above the root) of every tree on `rest`
    for t in all_rooted_binary(rest):
        yield from _insert(t, first)


def _insert(t, x):
    yield (t, x)
    if isinstance(t, tuple):
        a, b = t
        for a2 in _insert(a, x):
            yield (a2, b)
        for b2 in _insert(b, x):
            yield (a, b2)


def clusters(t, out):
    if not isinstance(t, tuple):
        s = frozenset([t])
    else:
        s = clusters(t[0], out) | clusters(t[1], out)
    out.add(s)
    return s


def unrooted_splits(tree: Tree, leafset):
    """Non-trivial splits {X, L-X} of the unrooted tree (as frozensets of the smaller-id side)."""
    out = set()
    for n in tree.traverse():
        if n.is_root():
            continue
        side = frozenset(l.name for l in n.iter_leaves())
        if 1 < len(side) < len(leafset) - 1:
            other = leafset - side
            out.add(min(side, other, key=lambda s: sorted(s)))
    return out


def dl_cost(t, st: Tree, dc, lc, sp_of):
    depth = {n: len(n.get_ancestors()) for n in st.traverse()}
    leaf = {l.name: l for l in st.iter_leaves()}
    cost = 0

    def rec(x):
        nonlocal cost
        if not isinstance(x, tuple):
            return leaf[sp_of(x)]
        m1, m2 = rec(x[0]), rec(x[1])
        m = st.get_common_ancestor(m1, m2) if m1 is not m2 else m1
        if m is m1 or m is m2:
            cost += dc + lc * (depth[m1] - depth[m]) + lc * (depth[m2] - depth[m])
        else:
            cost += lc * (depth[m1] - depth[m] - 1) + lc * (depth[m2] - depth[m] - 1)
        return m

    r = rec(t)
    return cost + lc * depth[r]


def brute_min(u: Tree, st: Tree, dc, lc, sp_of):
    leaves = sorted(l.name for l in u.iter_leaves())
    L = frozenset(leaves)
    need = unrooted_splits(u, L)
    best = None
    for t in all_rooted_binary(leaves):
        cl = set()
        clusters(t, cl)
        sp = set()
        for c in cl:
            if 1 < len(c) < len(L) - 1:
                sp.add(min(c, L - c, key=lambda s: sorted(s)))
        if not need <= sp:
            continue
        c = dl_cost(t, st, dc, lc, sp_of)
        best = c if best is None or c < best else best
    return best


def to_nested(t: Tree):
    if t.is_leaf():
        return t.name
    assert len(t.children) == 2, t.write(format=9)
    return (to_nested(t.children[0]), to_nested(t.children[1]))


def main():
    seed, trials = int(sys.argv[1]), int(sys.argv[2])
    rng = random.Random(seed)
    sp_of = lambda name: name.split("_", 1)[1]
    bad = done = 0
    for it in range(trials):
        n_sp = rng.randint(3, 6)
        species = [f"s{i}" for i in range(n_sp)]
        st = rand_binary(species, rng)
        n = rng.randint(4, 7)
        names = [f"g{i}_{rng.choice(species)}" for i in range(n)]
        g = rand_binary(names, rng)
        # contract random internal edges -> polytomies; unroot by making the root a polytomy
        for node in list(g.traverse("postorder")):
            if not node.is_leaf() and not node.is_root() and rng.random() < 0.45:
                node.delete(prevent_nondicotomic=False)
        if len(g.children) == 2 and rng.random() < 0.7:
            c = g.children[0]
            if not c.is_leaf():
                c.delete(prevent_nondicotomic=False)
        dc, lc = rng.choice([(1, 1), (2, 1), (1, 3), (3, 2), (0, 1), (1, 0)])
        want = brute_min(g, st, dc, lc, sp_of)
        stw = SmrtTree(tree_obj=st.copy())
        # rooted score of the tree as given (polytomies only, root kept)
        g2 = g.copy()
        got = root_and_resolve(g2, stw, (dc, lc))
        assert all(len(x.children) in (0, 2) for x in g2.traverse()), g2.write(format=9)
        assert sorted(l.name for l in g2.iter_leaves()) == sorted(names)
        rescored = dl_cost(to_nested(g2), st, dc, lc, sp_of)
        # the result must refine the input
        L = frozenset(names)
        cl = set()
        clusters(to_nested(g2), cl)
        sp = {min(c, L - c, key=lambda s: sorted(s)) for c in cl if 1 < len(c) < len(L) - 1}
        refines = unrooted_splits(g, L) <= sp
        ok = (abs(got - want) < 1e-9) and (abs(rescored - want) < 1e-9) and refines
        done += 1
        if not ok:
            bad += 1
            if bad <= 5:
                print("MISMATCH", g.write(format=9), st.write(format=9), (dc, lc), "brute", want,
                      "polsolver", got, "rescored", rescored, "refines", refines)
    print(f"{done} trials, {bad} mismatches")
    print(json.dumps({"trials": done, "mismatch_BAD": bad}))


if __name__ == "__main__":
    main()
