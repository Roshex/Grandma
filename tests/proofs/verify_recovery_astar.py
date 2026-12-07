"""Prop. 5.8: independent check of RecoveryPlan.from_tree (maximal_only=True: prime-block A*)
against a plain breadth-first search over maximal peels written here.

A peel removes one occurrence of a maximal repeated clade (a clade that occurs at least twice,
whose parent clade occurs once) and suppresses its parent. The BFS records, for every
singly-labelled tree reached, the fewest peels that reach it; the A* plan must report exactly
the backbones at the minimum peel count k*, and k* itself.
Usage: python tests/verify_recovery_astar.py <seed> <trials>
"""
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from ete3 import Tree

from grandma.recover import RecoveryPlan, tree_canon


def canon(t):
    if isinstance(t, str):
        return t
    a, b = canon(t[0]), canon(t[1])
    return f"({a},{b})" if a <= b else f"({b},{a})"


def to_nested(n):
    if n.is_leaf():
        return n.name
    return (to_nested(n.children[0]), to_nested(n.children[1]))


def walk(t, path=()):
    yield path, t
    if not isinstance(t, str):
        yield from walk(t[0], path + (0,))
        yield from walk(t[1], path + (1,))


def remove(t, path):
    if len(path) == 1:
        return t[1 - path[0]]
    i = path[0]
    kid = remove(t[i], path[1:])
    return (kid, t[1]) if i == 0 else (t[0], kid)


def leaves(t):
    return [t] if isinstance(t, str) else leaves(t[0]) + leaves(t[1])


def maximal_peels(t):
    nodes = list(walk(t))
    cnt = Counter(canon(x) for _, x in nodes)
    out = []
    for p, x in nodes:
        if not p:
            continue
        parent = t
        for i in p[:-1]:
            parent = parent[i]
        if cnt[canon(x)] >= 2 and cnt[canon(parent)] == 1:
            out.append(p)
    return out


def bfs_min_backbones(t0):
    start = canon(t0)
    frontier = {start: t0}
    seen = {start}
    depth = 0
    while frontier:
        done = {c for c, t in frontier.items() if len(set(leaves(t))) == len(leaves(t))}
        if done:
            return depth, done
        nxt = {}
        for c, t in frontier.items():
            for p in maximal_peels(t):
                ch = remove(t, p)
                cc = canon(ch)
                if cc not in seen:
                    seen.add(cc)
                    nxt[cc] = ch
        frontier = nxt
        depth += 1
        if len(seen) > 200000:
            return None, None
    return None, set()


def rand_tree(names, rng):
    nodes = list(names)
    while len(nodes) > 1:
        a = nodes.pop(rng.randrange(len(nodes)))
        b = nodes.pop(rng.randrange(len(nodes)))
        nodes.append((a, b))
    return nodes[0]


def graft(t, rng):
    """Copy a random clade above a random node (not inside the clade)."""
    nodes = list(walk(t))
    p_d, donor = rng.choice(nodes)
    targets = [(p, x) for p, x in nodes if not (len(p) >= len(p_d) and p[:len(p_d)] == p_d)
               or (p == p_d)]
    p_t, tgt = rng.choice(targets)

    def put(x, path):
        if not path:
            return (x, donor)
        i = path[0]
        kid = put(x[i], path[1:])
        return (kid, x[1]) if i == 0 else (x[0], kid)
    return put(t, p_t)


def main():
    seed, trials = int(sys.argv[1]), int(sys.argv[2])
    rng = random.Random(seed)
    bad = done = 0
    for _ in range(trials):
        sp = [f"s{i}" for i in range(rng.randint(4, 8))]
        t = rand_tree(sp, rng)
        for _ in range(rng.randint(1, 4)):
            t = graft(t, rng)
        k_bfs, bb_bfs = bfs_min_backbones(t)
        if k_bfs is None:
            continue
        ete = Tree(canon(t) + ";", format=1)
        plan = RecoveryPlan.from_tree(ete)
        bb_plan = {b for b in plan.backbones}
        ok = (plan.n_events[0] == k_bfs) and (bb_plan == {tree_canon(Tree(b + ";", format=1)) for b in bb_bfs}) \
            and not plan.is_heuristic
        done += 1
        if not ok:
            bad += 1
            if bad <= 5:
                print("MISMATCH", canon(t), "bfs", k_bfs, sorted(bb_bfs)[:4], "plan", plan.n_events,
                      sorted(bb_plan)[:4], plan.is_heuristic)
    print(f"{done} MUL-trees, {bad} mismatches")
    print(json.dumps({"trees": done, "mismatch_BAD": bad}))


if __name__ == "__main__":
    main()
