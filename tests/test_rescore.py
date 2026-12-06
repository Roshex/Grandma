"""
Checks grandma.rescore (exact scores of glued / compound MUL-trees, proofs Thm. 6.3):

  1. star tagging: duplicated species and maximum copy number of a compound tree;
  2. the workload arithmetic it relies on (ops.log2_combinations);
  3. exact_score against an independent brute-force reconciler on random compound
     MUL-trees (1 to 3 grafts), at weights (1,1) and (2,1);
  4. that scoring the glued names directly (each copy its own species) is only an upper
     bound - the reason the copies are star-tagged;
  5. that solving the gene trees by the DP, all of them (engines with DP scores) or those
     above 2^AUTO_ENUM_WORK assignments (engine routed), gives the same scores, with no
     workload ceiling.

Usage: python tests/test_rescore.py [seed] [cases]      (also run by pytest, with fewer cases)
"""
import itertools
import os
import random
import sys
from math import log2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ete3 import Tree

from grandma.models import SmrtTree, NameRegistry
from grandma.ops import log2_combinations
from grandma.config import AUTO_ENUM_WORK
from grandma.rescore import star_tagged, exact_score


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("    ok ", msg)


# ----------------------------------------------------------------------------------------
# Independent brute force: every assignment of gene leaves to copies, LCA map, D/L cost
# (GRAMPA's cost: losses on every gene edge, plus those above the gene tree's root)
# ----------------------------------------------------------------------------------------

def brute_mp(mul: Tree, gene: Tree, cd: int, cl: int, species_of_copy) -> int:
    depth = {n: len(n.get_ancestors()) for n in mul.traverse()}
    copies = {}
    for leaf in mul.iter_leaves():
        copies.setdefault(species_of_copy(leaf.name), []).append(leaf)
    leaves = gene.get_leaves()
    options = [copies[l.name.rsplit('_', 1)[1]] for l in leaves]
    best = None
    for choice in itertools.product(*options):
        image = dict(zip(leaves, choice))
        dups = losses = 0
        for u in gene.traverse('postorder'):
            if u.is_leaf():
                continue
            a, b = (image[c] for c in u.children)
            m = mul.get_common_ancestor(a, b) if a is not b else a
            image[u] = m
            is_dup = m is a or m is b
            dups += is_dup
            for c in u.children:
                losses += depth[image[c]] - depth[m] - (0 if is_dup else 1)
        losses += depth[image[gene]]          # root term: losses above the gene tree's root
        cost = cd * dups + cl * losses
        best = cost if best is None else min(best, cost)
    return best


def random_tree(labels, rng) -> Tree:
    nodes = [Tree(name=l) for l in labels]
    while len(nodes) > 1:
        a, b = rng.sample(nodes, 2)
        nodes.remove(a); nodes.remove(b)
        p = Tree(); p.add_child(a); p.add_child(b)
        nodes.append(p)
    return nodes[0]


def random_compound(rng, n_species: int, n_events: int) -> Tree:
    """A species tree with n_events grafts: a copy of a clade above a node outside it."""
    t = random_tree([chr(97 + i) for i in range(n_species)], rng)
    for k in range(n_events):
        nodes = [n for n in t.traverse() if not n.is_root()]
        h = rng.choice(nodes)
        inside = set(h.traverse())
        target = rng.choice([n for n in t.traverse() if n not in inside or n is h])
        copy = h.copy()
        for leaf in copy.iter_leaves():
            leaf.name = leaf.name + f"|{k}.1"          # glued-style copy names
        if target.is_root():
            new_root = Tree(); new_root.add_child(t); new_root.add_child(copy); t = new_root
        else:
            parent = target.up
            target.detach()
            p = Tree(); p.add_child(target); p.add_child(copy)
            parent.add_child(p)
    return t


def main(seed=None, cases=None):
    if seed is None:
        seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    if cases is None:
        cases = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    rng = random.Random(seed)

    print("1. star tagging")
    t = Tree("((a,(x,y)),((x|1.1,y|1.1),((w,w|2.1),(w|3.1,d))));", format=1)
    tagged, dup, c_max = star_tagged(SmrtTree(tree_obj=t))
    names = sorted(l.name for l in tagged.ete_tree.iter_leaves())
    check(dup == ['w', 'x', 'y'], f"duplicated species of a compound tree: {dup}")
    check(c_max == 3, f"maximum copy number: {c_max}")
    check(names == ['a', 'd', 'w', 'w*', 'w**', 'x', 'x*', 'y', 'y*'], f"copies star-tagged: {names}")

    print("2. workload arithmetic (ops.log2_combinations)")
    check(log2_combinations(5, 0, 2, False) == 5.0, "c=2, constant states: one bit per ambiguous unit")
    check(abs(log2_combinations(5, 2, 2, True) - (3 + 2 * log2(3))) < 1e-9,
          "exact states: log2(c) per singleton, log2(2c-1) per multi-leaf unit")
    check(log2_combinations(0, 0, 4, True) == 0.0, "no ambiguous unit, no enumeration")

    print(f"3-4. exact_score vs brute force ({cases} random compound trees)")
    stats = {"exact_eq": 0, "exact_bad": 0, "glued_names_eq": 0, "glued_names_above": 0, "glued_names_below": 0,
             "dp_eq": 0, "dp_bad": 0}
    for _ in range(cases):
        mul = random_compound(rng, rng.choice([3, 4]), rng.choice([1, 2, 3]))
        species = sorted({l.name.split('|')[0] for l in mul.iter_leaves()})
        genes = []
        for g in range(3):
            labels = [f"g{g}x{k}_{rng.choice(species)}" for k in range(rng.choice([3, 4, 5]))]
            genes.append(random_tree(labels, rng))
        for cd, cl in ((1, 1), (2, 1)):
            registry = NameRegistry()
            gts = {i: SmrtTree(tree_obj=g.copy()) for i, g in enumerate(genes)}
            got, _ = exact_score(SmrtTree(tree_obj=mul.copy()), gts, registry, cd, cl, max_log2=None)
            want = sum(brute_mp(mul, g, cd, cl, lambda n: n.split('|')[0]) for g in genes)
            stats["exact_eq" if got == want else "exact_bad"] += 1
            if got != want:
                print("    MISMATCH", mul.write(format=9), [g.write(format=9) for g in genes], got, want)
            # 5. by the DP: every gene tree, and engine routed's split; a ceiling of 2^0 binds the
            # enumeration only, so the DP must still score every case
            for dp_work in (-1.0, AUTO_ENUM_WORK):
                registry = NameRegistry()
                gts = {i: SmrtTree(tree_obj=g.copy()) for i, g in enumerate(genes)}
                dp, why = exact_score(SmrtTree(tree_obj=mul.copy()), gts, registry, cd, cl,
                                      max_log2=None if dp_work > 0 else 0.0, dp_work=dp_work)
                stats["dp_eq" if dp == want else "dp_bad"] += 1
                if dp != want:
                    print("    DP MISMATCH", dp_work, mul.write(format=9), [g.write(format=9) for g in genes], dp, want, why)
            # glued names scored as they are: each copy is its own species, one fixed map
            fixed = sum(_fixed_map_cost(mul, g, cd, cl) for g in genes)
            key = "eq" if fixed == want else ("above" if fixed > want else "below")
            stats["glued_names_" + key] += 1
    print("   ", stats)
    check(stats["exact_bad"] == 0, "exact_score equals the brute-force optimum in every case")
    check(stats["glued_names_below"] == 0, "glued names never go below the optimum (upper bound)")
    check(stats["dp_bad"] == 0, "exact_score by the DP (all gene trees, and routed's split) equals the optimum, "
                                "with no workload ceiling")
    print("rescore checks passed")


def _fixed_map_cost(mul: Tree, gene: Tree, cd: int, cl: int) -> int:
    """Cost when each gene leaf can only map to the copy literally named as its species
    (what scoring the glued names directly does): the unsuffixed original copy."""
    depth = {n: len(n.get_ancestors()) for n in mul.traverse()}
    by_name = {l.name: l for l in mul.iter_leaves() if '|' not in l.name}
    image, dups, losses = {}, 0, 0
    for u in gene.traverse('postorder'):
        if u.is_leaf():
            image[u] = by_name[u.name.rsplit('_', 1)[1]]
            continue
        a, b = (image[c] for c in u.children)
        m = mul.get_common_ancestor(a, b) if a is not b else a
        image[u] = m
        is_dup = m is a or m is b
        dups += is_dup
        for c in u.children:
            losses += depth[image[c]] - depth[m] - (0 if is_dup else 1)
    losses += depth[image[gene]]
    return cd * dups + cl * losses


def test_rescore_exact_vs_brute_force():
    """pytest: the same checks on 30 random compound trees."""
    main(seed=1, cases=30)


if __name__ == "__main__":
    main()
