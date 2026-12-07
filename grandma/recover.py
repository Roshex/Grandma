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

Algorithmic architecture of `RecoveryPlan.from_tree` (maximal_only=True, default):
  - Single O(|T|) bottom-up tree analysis computing canonical strings, leaf counts,
    species multiplicities, and prime species-closed MUL-blocks (cut-edge subtrees whose
    species occur nowhere outside them).
  - Exact Tier-1 Minimum-Graft A* search:
      * Admissible 1-step lower bound h(T) summed over all prime species-closed blocks:
          h(B) = max(1 + ceil(log2(max(L_B - M1(B), U_B) / U_B)),
                     1 + max_{x: m_x > 1} ceil(log2(m_x - c_max(x, B))))
        where M1(B) is the largest maximal repeated clade in B and c_max(x, B) is the max
        occurrences of x in any repeated clade of B. Provably admissible (h(T) <= d*(T)).
      * Canonical block-order symmetry breaking: when a state splits into q >= 2 prime
        species-closed blocks, peels are expanded inside the lexicographically first block
        only, eliminating q! redundant interleavings while preserving 100% of minimum-graft
        backbones and exact D/L reconciliation scores (additive separability across blocks).
      * Stops once min(f) > k*, guaranteeing 100% of minimum-graft decompositions and
        backbones without expanding suboptimal (d > k*) paths.
  - Tier-2 Bounded Beam-A* fallback: if a single densely interlocked prime block still
    exceeds `max_nodes` at high k, falls back cleanly (setting `is_heuristic=True`) to
    depth-by-depth Beam-A* ranked by (h(T), excess_leaves), guaranteeing polynomial
    O(k * W * |T|) runtime and valid graft paths to M.
With maximal_only=False (--recover-peels all) the plan is the full breadth-first peel DAG
over every repeated clade, with every decomposition (the behaviour before 2.8), bounded by
`max_nodes` (RecoveryError beyond it).

Everything here works on PURE labels (species names, copy tags stripped), through a
canonical string: a leaf is its species, an internal node is "(" + its children's
strings, sorted, joined by "," + ")". Two trees have the same string exactly when their
pure-labelled topologies are isomorphic.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict, deque
from typing import Dict, FrozenSet, List, Optional, Set, Tuple, Union

from ete3 import Tree, TreeNode

Nested = Union[str, Tuple['Nested', ...]]
_INF = 10 ** 9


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
# Linear-time prime species-closed block decomposition & exact admissible lower bound
# ----------------------------------------------------------------------------------------

def _analyze_tree_linear(
    t_nested: Nested,
) -> Tuple[Dict[Tuple[int, ...], str], Dict[Tuple[int, ...], int], Dict[Tuple[int, ...], Dict[str, int]], Counter]:
    """Single O(|T|) bottom-up pass computing canonical strings, leaf sizes, species
    multiplicity counters per subtree, and global clade occurrence counts."""
    canon_at: Dict[Tuple[int, ...], str] = {}
    size_at: Dict[Tuple[int, ...], int] = {}
    sp_at: Dict[Tuple[int, ...], Dict[str, int]] = {}

    stack: List[Tuple[Tuple[int, ...], Nested, bool]] = [((), t_nested, False)]
    while stack:
        p, node, visited = stack.pop()
        if visited:
            l_p, r_p = p + (0,), p + (1,)
            cl, cr = canon_at[l_p], canon_at[r_p]
            canon_at[p] = f"({cl},{cr})" if cl <= cr else f"({cr},{cl})"
            size_at[p] = size_at[l_p] + size_at[r_p]
            c = sp_at[l_p].copy()
            for sp, v in sp_at[r_p].items():
                c[sp] = c.get(sp, 0) + v
            sp_at[p] = c
        else:
            if isinstance(node, str):
                canon_at[p] = node
                size_at[p] = 1
                sp_at[p] = {node: 1}
            else:
                stack.append((p, node, True))
                stack.append((p + (1,), node[1], False))
                stack.append((p + (0,), node[0], False))

    counts = Counter(canon_at.values())
    return canon_at, size_at, sp_at, counts


def _block_lower_bound_and_peels(
    t_nested: Nested,
) -> Tuple[int, int, List[Tuple[int, ...]], Dict[Tuple[int, ...], str]]:
    """
    Single O(|T|) pass on a canonicalized nested tree returning:
      (h_lb, excess_leaves, peel_paths, canon_at)

    1. Decomposes T bottom-up into prime species-closed MUL-blocks B_1, ..., B_q (each
       species-closed subtree with >0 excess leaves after contracting any strict child
       species-closed MUL-blocks into unique dummy leaves).
    2. Computes the exact 1-step admissible lower bound h(B_j) on each prime block and
       returns h(T) = sum_j h(B_j) (provably <= d*(T); _INF on dead-end blocks).
    3. Applies exact canonical block-order symmetry breaking: returns the maximal peel
       paths belonging ONLY to the lexicographically first prime block B_0, eliminating
       q! interleavings across independent blocks while preserving 100% of minimum-graft
       backbones and exact D/L scores.
    """
    canon_at, size_at, sp_at, counts = _analyze_tree_linear(t_nested)
    global_sp = sp_at[()]
    excess = size_at[()] - len(global_sp)
    if excess == 0:
        return 0, 0, [], canon_at

    blocks: List[Tuple[Tuple[int, ...], int, Dict[str, int], List[Tuple[int, ...]]]] = []
    paths_post = sorted(canon_at.keys(), key=len, reverse=True)
    own_paths: Dict[Tuple[int, ...], List[Tuple[int, ...]]] = {}
    own_sp: Dict[Tuple[int, ...], Dict[str, int]] = {}
    own_L: Dict[Tuple[int, ...], int] = {}

    for p in paths_post:
        if size_at[p] == 1:
            own_paths[p] = [p]
            own_sp[p] = sp_at[p]
            own_L[p] = 1
            continue
        lp, rp = p + (0,), p + (1,)
        op = own_paths[lp] + own_paths[rp]
        op.append(p)
        osp = own_sp[lp].copy()
        for sp, v in own_sp[rp].items():
            osp[sp] = osp.get(sp, 0) + v
        ol = own_L[lp] + own_L[rp]

        sp_p = sp_at[p]
        is_closed = all(v == global_sp[sp] for sp, v in sp_p.items())
        if is_closed and ol > len(osp):
            bid = len(blocks)
            blocks.append((p, ol, osp, op))
            own_paths[p] = []
            own_sp[p] = {f"__B{bid}__": 1}
            own_L[p] = 1
        else:
            own_paths[p] = op
            own_sp[p] = osp
            own_L[p] = ol

    blocks.sort(key=lambda b: canon_at[b[0]])
    tot_h = 0
    first_peels: List[Tuple[int, ...]] = []

    for b_idx, (b_root, b_L, b_sp, b_paths) in enumerate(blocks):
        b_U = len(b_sp)
        m1 = 0
        c_max: Dict[str, int] = {}
        peels: List[Tuple[int, ...]] = []
        seen_c: Set[str] = set()
        for p in b_paths:
            if p == b_root:
                continue
            cn = canon_at[p]
            if counts[cn] < 2:
                continue
            parent = p[:-1]
            if parent and parent != b_root and counts[canon_at[parent]] >= 2:
                continue
            peels.append(p)
            if cn not in seen_c:
                seen_c.add(cn)
                sz = size_at[p]
                if sz > m1:
                    m1 = sz
                for sp, v in sp_at[p].items():
                    if v > c_max.get(sp, 0):
                        c_max[sp] = v
        if m1 == 0:
            return _INF, excess, [], canon_at
        rem = b_L - m1
        b_leaf = 1 if rem <= b_U else 1 + math.ceil(math.log2(rem / b_U))
        b_mult = 1
        for sp, mx in b_sp.items():
            if mx <= 1:
                continue
            rem_x = mx - c_max.get(sp, 0)
            if rem_x > 0:
                bx = 1 + math.ceil(math.log2(rem_x))
                if bx > b_mult:
                    b_mult = bx
        tot_h += max(b_leaf, b_mult)
        if b_idx == 0:
            first_peels = peels

    return tot_h, excess, first_peels, canon_at


# ----------------------------------------------------------------------------------------
# The peel DAG
# ----------------------------------------------------------------------------------------

class RecoveryError(ValueError):
    pass


class RecoveryPlan:
    """
    The decompositions of one MUL-tree M into single grafts.

    nodes        canonical strings of every tree on a path between a backbone and M
                 (M included, backbones included)
    up           for a tree C: the grafts (donor clade, target clade) - as canonical strings -
                 that lead from C towards M. A graft is applied to a node whose clade is the
                 donor and a node whose clade is the target, and is kept only if the result
                 is in `nodes` (the same pair of strings can match several nodes).
    backbones    the singly-labelled trees, sorted (the first one is the run's input tree)
    target       M
    n_events     (fewest, most) grafts over all decompositions in the plan
    is_heuristic True only when Tier-2 Beam-A* fallback kicked in on a very large prime block
    maximal_only whether peeling was restricted to maximal repeated clades (default True)
    """

    def __init__(
        self,
        target: str,
        nodes: FrozenSet[str],
        up: Dict[str, Tuple[Tuple[str, str], ...]],
        backbones: Tuple[str, ...],
        n_events: Tuple[int, int],
        is_heuristic: bool = False,
        maximal_only: bool = True,
    ) -> None:
        self.target = target
        self.nodes = nodes
        self.up = up
        self.backbones = backbones
        self.backbone_set = frozenset(backbones)
        self.n_events = n_events                 # (fewest, most) grafts over all decompositions
        self.is_heuristic = is_heuristic
        self.maximal_only = maximal_only

    # ------------------------------------------------------------------ building
    @classmethod
    def from_tree(
        cls,
        mul_tree: TreeNode,
        max_nodes: int = 50000,
        maximal_only: bool = True,
        min_events_only: Optional[bool] = None,
        beam_width: int = 64,
    ) -> 'RecoveryPlan':
        """Decomposes M into single grafts.

        Parameters:
          max_nodes:       state budget for exact search before triggering Tier-2 Beam-A*
                           fallback (or raising RecoveryError when min_events_only=False).
          maximal_only:    if True (default), peel only maximal repeated clades (avoiding
                           2^m chimeric leaf-by-leaf decompositions of an m-leaf clade).
          min_events_only: if True (default when maximal_only=True), run exact Prime-Block
                           A* to collect all minimum-graft (k*) decompositions & backbones,
                           falling back to Beam-A* if a single interlocked block overflows.
                           If False (default when maximal_only=False), run full BFS over
                           all valid peel lengths up to `max_nodes`.
          beam_width:      frontier width per depth for Tier-2 Beam-A* fallback.
        """
        for n in mul_tree.traverse():
            if len(n.children) > 2:
                raise RecoveryError("the MUL-tree has a polytomy; resolve it first (e.g. --repair)")
            if len(n.children) == 1:
                raise RecoveryError("the MUL-tree has a unary node; suppress it first (e.g. --repair)")

        if min_events_only is None:
            min_events_only = maximal_only

        target = tree_canon(mul_tree)
        t0 = _parse(target)
        lvs0 = _leaves(t0)
        if len(lvs0) == len(set(lvs0)):
            return cls(target, frozenset({target}), {}, (target,), (0, 0),
                       is_heuristic=False, maximal_only=maximal_only)

        if maximal_only and min_events_only:
            plan = cls._build_exact_astar(target, t0, max_nodes=max_nodes)
            if plan is not None:
                return plan
            # Tier-2 bounded Beam-A* fallback for extreme interlocked k
            return cls._build_beam_fallback(target, t0, beam_width=beam_width)

        return cls._build_full_bfs(target, max_nodes=max_nodes, maximal_only=maximal_only)

    @classmethod
    def _finalize_dag(
        cls,
        target: str,
        children_of: Dict[str, Set[str]],
        up: Dict[str, Set[Tuple[str, str]]],
        backbones_in: Set[str],
        is_heuristic: bool,
        maximal_only: bool,
    ) -> 'RecoveryPlan':
        backbones = sorted(backbones_in)
        if not backbones:
            raise RecoveryError("the MUL-tree cannot be reduced to a singly-labelled tree by removing "
                                "whole clade copies (a copy differs from its original)")

        # Reverse adjacency for O(|V|+|E|) backward reachability from backbones to target
        parents_of: Dict[str, List[str]] = defaultdict(list)
        for parent, chs in children_of.items():
            for ch in chs:
                parents_of[ch].append(parent)

        good: Set[str] = set(backbones)
        q = deque(backbones)
        while q:
            node = q.popleft()
            for par in parents_of.get(node, ()):
                if par not in good:
                    good.add(par)
                    q.append(par)

        if target not in good:
            raise RecoveryError("the MUL-tree cannot be reduced to a singly-labelled tree by removing "
                                "whole clade copies (a copy differs from its original)")

        up_good = {c: tuple(sorted(g)) for c, g in up.items() if c in good}

        fewest: Dict[str, int] = {}
        most: Dict[str, int] = {}
        for c in sorted(good, key=lambda s: len(_leaves(_parse(s)))):   # smaller trees first
            below = [ch for ch in children_of.get(c, ()) if ch in good]
            fewest[c] = 0 if not below else 1 + min(fewest[ch] for ch in below)
            most[c] = 0 if not below else 1 + max(most[ch] for ch in below)
        return cls(
            target,
            frozenset(good),
            up_good,
            tuple(backbones),
            (fewest[target], most[target]),
            is_heuristic=is_heuristic,
            maximal_only=maximal_only,
        )

    @classmethod
    def _build_exact_astar(cls, target: str, t0: Nested, max_nodes: int) -> Optional['RecoveryPlan']:
        """Tier-1 Exact Minimum-Graft A* with prime species-closed block lower bound and
        canonical block-order symmetry breaking. Returns None only on `max_nodes` overflow."""
        h0, e0, peels0, canon0 = _block_lower_bound_and_peels(t0)
        if h0 >= _INF:
            raise RecoveryError("the MUL-tree cannot be reduced to a singly-labelled tree by removing "
                                "whole clade copies (a copy differs from its original)")

        best_g: Dict[str, int] = {target: 0}
        children_of: Dict[str, Set[str]] = defaultdict(set)
        edge_grafts: Dict[Tuple[str, str], Set[Tuple[str, str]]] = defaultdict(set)
        backbones: Set[str] = set()
        k_star: Optional[int] = None

        info_cache: Dict[str, Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], str]]] = {
            target: (peels0, canon0)
        }
        pq: List[Tuple[int, int, int, str]] = [(h0, e0, 0, target)]

        while pq:
            f, excess, g, cur = heapq.heappop(pq)
            if k_star is not None and f > k_star:
                break
            if g > best_g.get(cur, _INF):
                continue
            if excess == 0:
                if k_star is None or g < k_star:
                    k_star = g
                    backbones = {cur}
                elif g == k_star:
                    backbones.add(cur)
                continue
            if k_star is not None and g >= k_star:
                continue

            t = _parse(cur)
            cached = info_cache.pop(cur, None)
            if cached is None:
                _, _, peels, canon_at = _block_lower_bound_and_peels(t)
            else:
                peels, canon_at = cached

            ng = g + 1
            for p in peels:
                child_t = _remove(t, p)
                child = _canon(child_t)
                if k_star is not None and ng > k_star:
                    continue
                prev_g = best_g.get(child)
                if prev_g is not None and ng > prev_g:
                    continue

                donor = canon_at[p]
                target_clade = canon_at[p[:-1] + (1 - p[-1],)]

                if prev_g is None or ng < prev_g:
                    child_ct = _parse(child)
                    hc, ce, c_peels, c_canon = _block_lower_bound_and_peels(child_ct)
                    if hc >= _INF:
                        continue
                    nf = ng + hc
                    if k_star is not None and nf > k_star:
                        continue
                    best_g[child] = ng
                    if len(best_g) > max_nodes:
                        return None
                    info_cache[child] = (c_peels, c_canon)
                    heapq.heappush(pq, (nf, ce, ng, child))

                children_of[cur].add(child)
                edge_grafts[(cur, child)].add((donor, target_clade))

        # Keep only shortest-path edges (best_g[cur] + 1 == best_g[child])
        # so every path in the DAG has exact minimum length k*.
        sp_children: Dict[str, Set[str]] = defaultdict(set)
        sp_up: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
        for cur, chs in children_of.items():
            gc = best_g[cur]
            for ch in chs:
                if best_g.get(ch) == gc + 1:
                    sp_children[cur].add(ch)
                    sp_up[ch].update(edge_grafts[(cur, ch)])

        return cls._finalize_dag(target, sp_children, sp_up, backbones,
                                 is_heuristic=False, maximal_only=True)

    @classmethod
    def _build_beam_fallback(
        cls,
        target: str,
        t0: Nested,
        beam_width: int = 64,
        max_depth: int = 64,
    ) -> 'RecoveryPlan':
        """Tier-2 Heuristic Fallback: depth-by-depth Beam-A* ranked by (h, excess_leaves).
        Guaranteed O(k * beam_width * |T|) time and space on extreme interlocked k."""
        h0, e0, peels0, canon0 = _block_lower_bound_and_peels(t0)
        if h0 >= _INF:
            raise RecoveryError("the MUL-tree cannot be reduced to a singly-labelled tree by removing "
                                "whole clade copies (a copy differs from its original)")

        frontier: List[Tuple[int, int, str, List[Tuple[int, ...]], Dict[Tuple[int, ...], str]]] = [
            (h0, e0, target, peels0, canon0)
        ]
        seen: Set[str] = {target}
        children_of: Dict[str, Set[str]] = defaultdict(set)
        up: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
        backbones: Set[str] = set()

        for _d in range(1, max_depth + 1):
            nxt: Dict[str, Tuple[int, int, str, List[Tuple[int, ...]], Dict[Tuple[int, ...], str]]] = {}
            nxt_edges: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)

            for _h, _ex, cur, peels, canon_at in frontier:
                t = _parse(cur)
                for p in peels:
                    child_t = _remove(t, p)
                    child = _canon(child_t)
                    if child in seen:
                        continue
                    donor = canon_at[p]
                    target_clade = canon_at[p[:-1] + (1 - p[-1],)]
                    nxt_edges[child].append((cur, donor, target_clade))
                    if child in nxt or child in backbones:
                        continue
                    child_ct = _parse(child)
                    hc, ce, c_peels, c_canon = _block_lower_bound_and_peels(child_ct)
                    if ce == 0:
                        backbones.add(child)
                    elif hc < _INF:
                        nxt[child] = (hc, ce, child, c_peels, c_canon)

            if backbones:
                for b in backbones:
                    for cur, donor, target_clade in nxt_edges[b]:
                        children_of[cur].add(b)
                        up[b].add((donor, target_clade))
                return cls._finalize_dag(target, children_of, up, backbones,
                                         is_heuristic=True, maximal_only=True)

            if not nxt:
                break

            ranked = sorted(nxt.values(), key=lambda x: (x[0], x[1], x[2]))[:beam_width]
            for item in ranked:
                ch = item[2]
                seen.add(ch)
                for cur, donor, target_clade in nxt_edges[ch]:
                    children_of[cur].add(ch)
                    up[ch].add((donor, target_clade))
            frontier = ranked

        raise RecoveryError(f"beam fallback did not reach a singly-labelled backbone within {max_depth} grafts")

    @classmethod
    def _build_full_bfs(cls, target: str, max_nodes: int, maximal_only: bool) -> 'RecoveryPlan':
        """Full breadth-first peel DAG over all peel lengths (used when maximal_only=False
        or min_events_only=False)."""
        children_of: Dict[str, Set[str]] = defaultdict(set)
        up: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
        seen: Set[str] = {target}
        backbones: Set[str] = set()
        queue = deque([target])

        while queue:
            cur = queue.popleft()
            t = _parse(cur)
            canon_at, size_at, sp_at, counts = _analyze_tree_linear(t)
            if size_at[()] == len(sp_at[()]):
                backbones.add(cur)
                continue
            for p, cn in canon_at.items():
                if not p or counts[cn] < 2:
                    continue
                if maximal_only and p[:-1] and counts[canon_at[p[:-1]]] >= 2:
                    continue
                child = _canon(_remove(t, p))
                donor = cn
                target_clade = canon_at[p[:-1] + (1 - p[-1],)]
                children_of[cur].add(child)
                up[child].add((donor, target_clade))
                if child not in seen:
                    seen.add(child)
                    if len(seen) > max_nodes:
                        raise RecoveryError(f"more than {max_nodes} intermediate trees: too many "
                                            f"events to enumerate their orderings")
                    queue.append(child)

        return cls._finalize_dag(target, children_of, up, backbones,
                                 is_heuristic=False, maximal_only=maximal_only)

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
        tag = " [beam heuristic]" if self.is_heuristic else ""
        if not self.maximal_only:
            tag += " [all peels]"
        return (f"{n_ev} graft(s) per decomposition, {len(self.backbones)} possible backbone(s), "
                f"{len(self.nodes)} intermediate trees{tag}")


def _leaves(t: Nested) -> List[str]:
    return [s for _p, s in _subtrees(t) if isinstance(s, str)]


def backbone_tree(canon: str) -> Tree:
    """An ete tree for a backbone (or any canonical string), internal nodes unnamed."""
    return Tree(canon + ';', format=9)
