"""
Recovering the event history of a MUL-tree (or network) given as the species tree.

A MUL-tree input M already contains events: every clade copy in it was put there by a
graft. GRANDMA recovers them in two stages:

  1. Recovery. M is decomposed into single grafts - a copy of a clade placed as the
     sister of a node that is not inside that clade, GRANDMA's ordinary event. The
     decompositions are the paths of a "peel" DAG: removing one copy of a clade that
     occurs at least twice, repeatedly, until every species occurs once. The trees where
     that ends are the backbones. Several backbones and orderings are usually possible,
     so the recovery runs as ordinary serial depths whose candidates are restricted to
     the grafts that keep the tree on a path to M (the "guided" depths): each candidate is
     scored, the beam keeps the best ones, every guided event passes, and the universe
     ranking then picks the decomposition with the minimum score.
  2. Continuation. From every universe that reached M, the run goes on in the requested
     mode as if M were its input (see Engine.run_recovered).

Everything here works on PURE labels (species names, copy tags stripped), through a
canonical string: a leaf is its species, an internal node is "(" + its children's
strings, sorted, joined by "," + ")". Two trees have the same string exactly when their
pure-labelled topologies are isomorphic.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from typing import Dict, FrozenSet, List, Tuple, Union

from ete3 import Tree, TreeNode

Nested = Union[str, Tuple['Nested', ...]]


# ----------------------------------------------------------------------------------------
# Canonical strings
# ----------------------------------------------------------------------------------------

def leaf_pure(node: TreeNode) -> str:
    """Species of a leaf: its 'pure' feature when set (SmrtTree), else its name without
    copy tags ('|...') and stars."""
    pure = getattr(node, 'pure', None)
    if pure:
        return pure
    return node.name.split('|', 1)[0].replace('*', '')


def node_canons(tree: TreeNode) -> Dict[TreeNode, str]:
    """Canonical string of every node's clade (iterative postorder)."""
    canon: Dict[TreeNode, str] = {}
    for n in tree.traverse('postorder'):
        if n.is_leaf():
            canon[n] = leaf_pure(n)
        else:
            canon[n] = '(' + ','.join(sorted(canon[c] for c in n.children)) + ')'
    return canon


def tree_canon(tree: TreeNode) -> str:
    return node_canons(tree)[tree]


def _parse(canon: str) -> Nested:
    """Canonical string -> nested tuples (leaves are strings)."""
    pos = 0

    def node() -> Nested:
        nonlocal pos
        if canon[pos] == '(':
            pos += 1
            kids = [node()]
            while canon[pos] == ',':
                pos += 1
                kids.append(node())
            pos += 1                                   # ')'
            return tuple(kids)
        start = pos
        while pos < len(canon) and canon[pos] not in ',()':
            pos += 1
        return canon[start:pos]

    return node()


def _canon(t: Nested) -> str:
    if isinstance(t, str):
        return t
    return '(' + ','.join(sorted(_canon(c) for c in t)) + ')'


def _subtrees(t: Nested, path: Tuple[int, ...] = ()):
    """(path, subtree) for every node, root first."""
    stack = [(path, t)]
    while stack:
        p, s = stack.pop()
        yield p, s
        if not isinstance(s, str):
            for i, c in enumerate(s):
                stack.append((p + (i,), c))


def _get(t: Nested, path: Tuple[int, ...]) -> Nested:
    for i in path:
        t = t[i]
    return t


def _remove(t: Nested, path: Tuple[int, ...]) -> Nested:
    """The tree with the subtree at `path` removed and its (binary) parent suppressed."""
    parent_path, i = path[:-1], path[-1]
    parent = _get(t, parent_path)
    sister = parent[1 - i]
    if not parent_path:
        return sister
    # rebuild the ancestors of the parent, replacing the parent by the sister
    def rebuild(node: Nested, depth: int) -> Nested:
        if depth == len(parent_path):
            return sister
        k = parent_path[depth]
        return tuple(rebuild(c, depth + 1) if j == k else c for j, c in enumerate(node))
    return rebuild(t, 0)


# ----------------------------------------------------------------------------------------
# The peel DAG
# ----------------------------------------------------------------------------------------

class RecoveryError(ValueError):
    pass


class RecoveryPlan:
    """
    The decompositions of one MUL-tree M into single grafts.

    nodes      canonical strings of every tree on a path between a backbone and M
               (M included, backbones included)
    up         for a tree C: the grafts (donor clade, target clade) - as canonical strings -
               that lead from C towards M. A graft is applied to a node whose clade is the
               donor and a node whose clade is the target, and is kept only if the result
               is in `nodes` (the same pair of strings can match several nodes).
    backbones  the singly-labelled trees, sorted (the first one is the run's input tree)
    target     M
    """

    def __init__(self, target: str, nodes: FrozenSet[str], up: Dict[str, Tuple[Tuple[str, str], ...]],
                 backbones: Tuple[str, ...], n_events: Tuple[int, int]) -> None:
        self.target = target
        self.nodes = nodes
        self.up = up
        self.backbones = backbones
        self.backbone_set = frozenset(backbones)
        self.n_events = n_events                 # (fewest, most) grafts over all decompositions

    # ------------------------------------------------------------------ building
    @classmethod
    def from_tree(cls, mul_tree: TreeNode, max_nodes: int = 50000) -> 'RecoveryPlan':
        """Peels M breadth-first. Raises RecoveryError when M is not binary, is too large to
        enumerate, or cannot be reduced to a singly-labelled tree by removing clade copies
        (a copy that differs from its original, e.g. one with a leaf missing)."""
        for n in mul_tree.traverse():
            if len(n.children) > 2:
                raise RecoveryError("the MUL-tree has a polytomy; resolve it first (e.g. --repair)")
            if len(n.children) == 1:
                raise RecoveryError("the MUL-tree has a unary node; suppress it first (e.g. --repair)")

        target = tree_canon(mul_tree)
        children_of: Dict[str, set] = defaultdict(set)     # tree -> trees one peel below
        up: Dict[str, set] = defaultdict(set)               # tree -> grafts leading up
        seen = {target}
        queue = deque([target])
        while queue:
            cur = queue.popleft()
            t = _parse(cur)
            subs = list(_subtrees(t))
            canon_at = {p: _canon(s) for p, s in subs}
            counts = Counter(canon_at.values())
            for p, _s in subs:
                if not p or counts[canon_at[p]] < 2:
                    continue                                 # the root, or a clade with no copy
                child = _canon(_remove(t, p))
                donor = canon_at[p]
                target_clade = canon_at[p[:-1] + (1 - p[-1],)]
                children_of[cur].add(child)
                up[child].add((donor, target_clade))
                if child not in seen:
                    seen.add(child)
                    if len(seen) > max_nodes:
                        raise RecoveryError(f"more than {max_nodes} intermediate trees: too many "
                                            f"events to enumerate their orderings")
                    queue.append(child)

        backbones = sorted(c for c in seen if not children_of[c]
                           and max(Counter(x for x in _leaves(_parse(c))).values()) == 1)
        if not backbones:
            raise RecoveryError("the MUL-tree cannot be reduced to a singly-labelled tree by removing "
                                "whole clade copies (a copy differs from its original)")

        # Keep only trees between a backbone and M (a peel can end in a dead end: a
        # multi-labelled tree with no removable copy), and the grafts between them.
        good = set(backbones)
        changed = True
        while changed:
            changed = False
            for c in seen:
                if c not in good and any(ch in good for ch in children_of[c]):
                    good.add(c)
                    changed = True
        up_good = {c: tuple(sorted(g)) for c, g in up.items() if c in good}

        # Fewest and most grafts from a backbone to M
        fewest: Dict[str, int] = {}
        most: Dict[str, int] = {}
        for c in sorted(good, key=lambda s: len(_leaves(_parse(s)))):   # smaller trees first
            below = [ch for ch in children_of[c] if ch in good]
            fewest[c] = 0 if not below else 1 + min(fewest[ch] for ch in below)
            most[c] = 0 if not below else 1 + max(most[ch] for ch in below)
        return cls(target, frozenset(good), up_good, tuple(backbones), (fewest[target], most[target]))

    # ------------------------------------------------------------------ querying
    def pending(self, st) -> bool:
        """Whether the tree (SmrtTree or ete tree) still differs from M."""
        tree = getattr(st, 'ete_tree', st)
        return tree_canon(tree) != self.target

    def is_backbone(self, st) -> bool:
        return tree_canon(getattr(st, 'ete_tree', st)) in self.backbone_set

    def candidates(self, tree: TreeNode) -> List[Tuple[str, str]]:
        """
        The single grafts on `tree` (names of donor and target nodes) whose result is still
        on a path to M. Different nodes with the same clade give different candidates: in a
        relabelled tree they are different copies, with different gene-tree maps.
        """
        canon = node_canons(tree)
        cur = canon[tree]
        grafts = self.up.get(cur, ())
        if not grafts:
            return []
        by_canon: Dict[str, List[TreeNode]] = defaultdict(list)
        for n, s in canon.items():
            by_canon[s].append(n)

        out: List[Tuple[str, str]] = []
        seen = set()
        for donor, target in grafts:
            for y in by_canon.get(donor, ()):
                inside_y = set(y.iter_descendants())
                for s in by_canon.get(target, ()):
                    if s in inside_y:
                        continue                     # a target inside the donor clade
                    key = (y.name, s.name)
                    if key in seen:
                        continue
                    seen.add(key)
                    # the tree after the graft, recomputed along the target's ancestors only
                    new = '(' + ','.join(sorted((canon[s], canon[y]))) + ')'
                    node = s
                    while node.up is not None:
                        parent = node.up
                        kids = [new if c is node else canon[c] for c in parent.children]
                        new = '(' + ','.join(sorted(kids)) + ')'
                        node = parent
                    if new in self.nodes:
                        out.append(key)
        return sorted(out)

    def describe(self) -> str:
        lo, hi = self.n_events
        n_ev = f"{lo}" if lo == hi else f"{lo} to {hi}"
        return (f"{n_ev} graft(s) per decomposition, {len(self.backbones)} possible backbone(s), "
                f"{len(self.nodes)} intermediate trees")


def _leaves(t: Nested) -> List[str]:
    return [s for _p, s in _subtrees(t) if isinstance(s, str)]


def backbone_tree(canon: str) -> Tree:
    """An ete tree for a backbone (or any canonical string), internal nodes unnamed."""
    return Tree(canon + ';', format=9)
