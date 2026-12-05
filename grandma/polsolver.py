"""
polsolver.py - Exact polynomial-time polytomy resolution under Duplication-Loss reconciliation.

Algorithm & Attribution
-----------------------
Implements the exact compressed-species-tree dynamic programming algorithm for resolving
non-binary gene trees (soft polytomies) under weighted Duplication-Loss (DL) reconciliation,
as developed in PolSolver / PolytomySolver / ProfileNJ:

  * Lafond, M., Swenson, K. M., & El-Mabrouk, N. (2012).
    "An optimal reconciliation algorithm for gene trees with polytomies."
    WABI 2012 / BMC Bioinformatics 13(Suppl 19):S10.
  * Zheng, Y., & Zhang, L. (2014).
    "Reconciliation with non-binary gene trees revisited."
    RECOMB 2014 / Journal of Computational Biology 21(3):229-238.
  * Lafond, M., Noutahi, E., & El-Mabrouk, N. (2015); Noutahi, E., Semeria, M.,
    Lafond, M., Seguin, J., Boussau, B., Guéguen, L., El-Mabrouk, N., & Tannier, E. (2016).
    "Efficient Gene Tree Correction Guided by Genome Evolution" (ProfileNJ / PolytomySolver,
    https://github.com/UdeM-LBIT/profileNJ, GPL-3.0).

This is a clean-room Python implementation tailored natively to GRANDMA's ETE3 / SmrtTree
data structures, weighted DL cost model (dup_cost, loss_cost), and internal-node LCA mappings,
avoiding external legacy dependencies while preserving exact optimality for arbitrary
polytomy degrees d >= 3.

Complexity
----------
For a polytomy of degree d resolved against a binary species tree S:
  * The compressed species tree S' induced by the d child mappings has |S'| <= 2d - 1 nodes.
  * Bottom-up DP evaluates M[s][1..d] in O(d) per node via two linear sweeps (duplications
    right-to-left, losses left-to-right) and O(d) per compressed edge, giving O(d^2) time
    and O(d^2) space per polytomy — independent of |S|.
  * Multiple polytomies in a gene tree G are resolved in a single postorder pass because the
    LCA image of a resolved polytomy's root equals lca_S(m_1, ..., m_d), leaving every
    ancestor's mapping and reconciliation cost invariant.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Optional, Sequence, Tuple

from ete3 import Tree

from .models import SmrtTree, splitSpec

_INF = float("inf")


def _species_depth_and_lca(st_root: Tree):
    """Precompute O(1) depths and parent-pointer LCA helper for a rooted species tree."""
    depth: Dict[Tree, int] = {}
    for node in st_root.traverse("preorder"):
        depth[node] = 0 if node.up is None else depth[node.up] + 1

    def lca(a: Tree, b: Tree) -> Tree:
        da, db = depth[a], depth[b]
        while da > db:
            a = a.up
            da -= 1
        while db > da:
            b = b.up
            db -= 1
        while a is not b:
            a = a.up
            b = b.up
        return a

    return depth, lca


def _balanced_merge(nodes: List[Tree], count: int) -> None:
    """Perform `count` pairwise duplication merges in-place on `nodes`, keeping merged
    paralog clades balanced (O(log d) depth) rather than deep caterpillars."""
    if count <= 0:
        return
    # Pop `count + 1` nodes (or cycle via deque) to perform exactly `count` binary joins.
    q = deque(nodes[-(count + 1):])
    del nodes[-(count + 1):]
    for _ in range(count):
        left = q.popleft()
        right = q.popleft()
        parent = Tree()
        parent.add_child(left)
        parent.add_child(right)
        q.append(parent)
    nodes.extend(q)


def resolve_single_polytomy(
    children: Sequence[Tree],
    child_st_nodes: Sequence[Tree],
    dup_cost: float,
    loss_cost: float,
    lca_fn=None,
    build_tree: bool = True,
) -> Tuple[Optional[Tree], float]:
    """
    Resolve one polytomy with children `children` (already binary subtrees) mapped to
    `child_st_nodes` in a binary species tree S, minimizing weighted DL reconciliation cost.

    Handles:
      * Arbitrary polytomy degree d >= 2 (no size cap / heuristic fallback).
      * Leaf-mapped AND internal-node-mapped polytomy children (n_s >= 0 at any s in S).
      * Compressed species-tree edges of arbitrary skipped length L >= 1.
      * Arbitrary non-negative weights (dup_cost, loss_cost), including zero-cost edge cases.

    When `build_tree=False`, skips Phase 4 backtracking and never mutates `children`,
    returning `(None, internal_dl_cost)` directly.
    Otherwise returns `(resolved_binary_root, internal_dl_cost)`.
    """
    d = len(children)
    if d < 2:
        raise ValueError(f"Polytomy requires at least 2 children, got {d}")
    if d != len(child_st_nodes):
        raise ValueError("children and child_st_nodes must have identical length")
    if dup_cost < 0 or loss_cost < 0:
        raise ValueError(f"DL costs must be non-negative, got ({dup_cost}, {loss_cost})")

    if d == 2:
        if not build_tree:
            return None, 0.0
        root = Tree()
        root.add_child(children[0])
        root.add_child(children[1])
        return root, 0.0

    if lca_fn is None:
        st_root = child_st_nodes[0].get_tree_root()
        _, lca_fn = _species_depth_and_lca(st_root)

    # 1. Root of the minimal species subtree covering all d children: r = LCA(m_1, ..., m_d)
    r = child_st_nodes[0]
    for sn in child_st_nodes[1:]:
        r = lca_fn(r, sn)

    bins: Dict[Tree, List[Tree]] = defaultdict(list)
    for child, sn in zip(children, child_st_nodes):
        bins[sn].append(child)

    # 2. Build compressed species tree S' rooted at r (|S'| <= 2d - 1).
    #    Keep every node that is directly mapped (in `bins`) OR branches into 2 active subtrees.
    active_children: Dict[Tree, set] = defaultdict(set)
    for sn in bins:
        cur = sn
        while cur is not r:
            p = cur.up
            if p is None:
                break
            active_children[p].add(cur)
            cur = p

    comp_children: Dict[Tree, List[Optional[Tuple[Tree, int]]]] = {}
    edge_len: Dict[Tree, int] = {}

    # Build compressed tree iteratively (immune to RecursionError on deep caterpillar S).
    build_stack: List[Tree] = [r]
    while build_stack:
        s = build_stack.pop()
        act = list(active_children.get(s, ()))
        if not act:
            comp_children[s] = []
            continue
        if len(act) > 2:
            raise ValueError(
                f"PolytomySolver requires a binary species tree, found species node with {len(act)} active children"
            )
        edges: List[Optional[Tuple[Tree, int]]] = []
        for ac in act:
            cur = ac
            elen = 1
            while cur not in bins and len(active_children.get(cur, ())) == 1:
                cur = next(iter(active_children[cur]))
                elen += 1
            edges.append((cur, elen))
            edge_len[cur] = elen
            build_stack.append(cur)
        # If s is directly mapped and only one of its two children in S is active,
        # its other sibling branch in S is empty (represented by None: j lineages cost j * loss_cost).
        if len(edges) == 1:
            edges.append(None)
        comp_children[s] = edges

    # Iterative postorder traversal of compressed tree S' (safe for arbitrarily deep trees)
    post: List[Tree] = []
    stack: List[Tuple[Tree, bool]] = [(r, False)]
    while stack:
        node, visited = stack.pop()
        if visited:
            post.append(node)
        else:
            stack.append((node, True))
            for edge in comp_children[node]:
                if edge is not None:
                    stack.append((edge[0], False))

    # 3. Bottom-up DP: M[s][k] = min cost to reconcile children in S_s into k lineages at s.
    #    Recurrence (Zheng & Zhang 2014 / Lafond et al. 2012, 2015):
    #      Leaf of S':     C[s][n_s] = 0
    #      Internal of S': C[s][k]   = edge_M[c1][k - n_s] + edge_M[c2][k - n_s]   (k >= n_s)
    #      Dup sweep:      M[s][k]   = min(M[s][k], M[s][k + 1] + dup_cost)        (k = d-1..1)
    #      Loss sweep:     M[s][k]   = min(M[s][k], M[s][k - 1] + loss_cost)       (k = 2..d)
    #      Compressed edge (p -> s) of length L = depth(s) - depth(p):
    #                      edge_M[s][j] = min_{1 <= j' <= j} (M[s][j'] + j'(L-1)c_L + (j-j')c_L)
    M: Dict[Tree, List[float]] = {}
    bp: Dict[Tree, List[Optional[tuple]]] = {}
    edge_M: Dict[Tree, List[float]] = {}
    edge_bp: Dict[Tree, List[int]] = {}
    empty_edge_cost = [j * loss_cost for j in range(d + 1)]

    for s in post:
        ns = len(bins.get(s, ()))
        edges = comp_children[s]
        cur = [_INF] * (d + 1)
        b: List[Optional[tuple]] = [None] * (d + 1)

        if not edges:
            cur[ns] = 0.0
            b[ns] = ("leaf", ns)
        else:
            e1, e2 = edges[0], edges[1]
            em1 = edge_M[e1[0]]
            em2 = edge_M[e2[0]] if e2 is not None else empty_edge_cost
            for k in range(ns, d + 1):
                j = k - ns
                val = em1[j] + em2[j]
                if val < cur[k]:
                    cur[k] = val
                    b[k] = ("spec", j)

        # Duplication sweep: right-to-left
        for k in range(d - 1, 0, -1):
            cand = cur[k + 1] + dup_cost
            if cand < cur[k]:
                cur[k] = cand
                b[k] = ("dup",)

        # Loss sweep: left-to-right
        for k in range(2, d + 1):
            cand = cur[k - 1] + loss_cost
            if cand < cur[k]:
                cur[k] = cand
                b[k] = ("loss",)

        M[s] = cur
        bp[s] = b

        if s is not r:
            L = edge_len[s]
            skip_cost = (L - 1) * loss_cost
            em = [_INF] * (d + 1)
            eb = [0] * (d + 1)
            for j in range(1, d + 1):
                em[j] = cur[j] + j * skip_cost
                eb[j] = j
            for j in range(2, d + 1):
                cand = em[j - 1] + loss_cost
                if cand < em[j]:
                    em[j] = cand
                    eb[j] = eb[j - 1]
            edge_M[s] = em
            edge_bp[s] = eb

    if not build_tree:
        return None, float(M[r][1])

    # 4. Fully iterative backtrack from (r, k=1): immune to RecursionError both for
    #    large polytomy degrees (d >> 1000) and deep caterpillar species trees (|S'| >> 1000).
    #    Frames are (phase, s, k, n_dups, n_losses, spec_info):
    #      phase=0: expand (s, k), unrolling dup/loss steps and pushing child frames if "spec".
    #      phase=1: combine child results, apply duplications/losses, push result to `results`.
    bt_stack: List[tuple] = [(0, r, 1, 0, 0, None)]
    results: List[List[Optional[Tree]]] = []

    while bt_stack:
        frame = bt_stack.pop()
        phase = frame[0]
        if phase == 0:
            s, k = frame[1], frame[2]
            n_dups = 0
            n_losses = 0
            while True:
                act = bp[s][k]
                if act is None:
                    raise RuntimeError(f"PolytomySolver unreachable DP state at k={k}")
                if act[0] == "loss":
                    n_losses += 1
                    k -= 1
                elif act[0] == "dup":
                    n_dups += 1
                    k += 1
                else:
                    break

            if act[0] == "leaf":
                bt_stack.append((1, s, k, n_dups, n_losses, ("leaf",)))
            elif act[0] == "spec":
                j = act[1]
                e1, e2 = comp_children[s]
                c1 = e1[0]
                j1 = edge_bp[c1][j]
                c2 = e2[0] if e2 is not None else None
                j2 = edge_bp[c2][j] if c2 is not None else 0
                bt_stack.append((1, s, k, n_dups, n_losses, ("spec", j, j1, j2)))
                # Push c2 first so c1 is evaluated first; combine pops l2 then l1.
                if c2 is not None and j2 > 0:
                    bt_stack.append((0, c2, j2, 0, 0, None))
                if j1 > 0:
                    bt_stack.append((0, c1, j1, 0, 0, None))
            else:
                raise RuntimeError(f"Unexpected PolytomySolver backpointer: {act}")
        else:
            _, s, k, n_dups, n_losses, info = frame
            if info[0] == "leaf":
                out: List[Optional[Tree]] = list(bins[s])
            else:
                _, j, j1, j2 = info
                l2_raw = results.pop() if j2 > 0 else []
                l1_raw = results.pop() if j1 > 0 else []
                l1 = l1_raw + [None] * (j - j1)
                l2 = l2_raw + [None] * (j - j2)

                out = list(bins.get(s, ()))
                for a, b_node in zip(l1, l2):
                    if a is not None and b_node is not None:
                        node = Tree()
                        node.add_child(a)
                        node.add_child(b_node)
                        out.append(node)
                    elif a is not None:
                        out.append(a)
                    elif b_node is not None:
                        out.append(b_node)
                    else:
                        out.append(None)

            # Apply the unrolled duplications (joining real lineages first in balanced pairs)
            if n_dups > 0:
                real = [x for x in out if x is not None]
                nones = [x for x in out if x is None]
                merges = min(n_dups, max(0, len(real) - 1))
                _balanced_merge(real, merges)
                rem = n_dups - merges
                if rem > 0:
                    del nones[:rem]
                out = real + nones

            if n_losses > 0:
                out.extend([None] * n_losses)

            results.append(out)

    resolved_list = [x for x in results.pop() if x is not None]
    if len(resolved_list) != 1:
        raise RuntimeError(f"PolytomySolver expected 1 resolved root, got {len(resolved_list)}")
    return resolved_list[0], float(M[r][1])


def _prepare_species_context(st_wrapper: SmrtTree):
    """Precompute species depths, LCA helper, and pure-name leaf lookup once per species tree."""
    st_root = st_wrapper.ete_tree
    depth, lca_fn = _species_depth_and_lca(st_root)
    # Map species name -> species-tree leaf (postorder, matching FlatTree.name_id_to_node_id)
    leaf_by_pure: Dict[str, Tree] = {}
    for st_leaf in st_root.iter_leaves():
        pure = getattr(st_leaf, "pure", None) or st_leaf.name.replace("*", "").split("|", 1)[0]
        leaf_by_pure[pure] = st_leaf
    return depth, lca_fn, leaf_by_pure, st_root


def _remove_knuckles(gt: Tree) -> None:
    """Remove unary internal nodes (knuckles) in-place, matching TreeLoader.remove_knuckles."""
    while len(gt.children) == 1 and not gt.is_leaf():
        child = gt.children[0]
        child.detach()
        gt.children = []
        for gc in list(child.children):
            gt.add_child(gc.detach())
        gt.name = child.name
    for n in list(gt.traverse("postorder")):
        if not n.is_root() and len(n.children) == 1:
            n.delete(prevent_nondicotomic=False)


def score_with_polsolver(
    gt: Tree,
    st_wrapper: SmrtTree,
    weights: Tuple[float, float] = (1, 1),
    _precomp=None,
) -> float:
    """
    Compute the EXACT minimum weighted DL reconciliation score of a rooted (binary or
    non-binary) gene tree `gt` over all binary resolutions of its polytomies, without
    mutating `gt` or materializing intermediate resolved trees.

    Matches `PairwiseRecon(dup_cost, loss_cost, True).reconcile_sl(...)` identically
    (including the root-depth loss penalty) on the PolytomySolver-resolved binary tree.
    """
    dup_cost, loss_cost = weights
    depth, lca_fn, leaf_by_pure, st_root = (
        _precomp if _precomp is not None else _prepare_species_context(st_wrapper)
    )
    node_map: Dict[Tree, Tree] = {}
    score = 0.0

    for node in gt.traverse("postorder"):
        if node.is_leaf():
            node_map[node] = leaf_by_pure.get(splitSpec(node.name), st_root)
            continue

        children = node.children
        child_st = [node_map[c] for c in children]
        n_ch = len(children)
        if n_ch == 1:
            node_map[node] = child_st[0]
        elif n_ch == 2:
            m1, m2 = child_st[0], child_st[1]
            m = lca_fn(m1, m2)
            node_map[node] = m
            d_m = depth[m]
            if m is m1 or m is m2:
                score += dup_cost
                l1 = depth[m1] - d_m
                l2 = depth[m2] - d_m
            else:
                l1 = depth[m1] - d_m - 1
                l2 = depth[m2] - d_m - 1
            if l1 > 0:
                score += loss_cost * l1
            if l2 > 0:
                score += loss_cost * l2
        else:
            m = child_st[0]
            for sn in child_st[1:]:
                m = lca_fn(m, sn)
            node_map[node] = m
            _, poly_cost = resolve_single_polytomy(
                children, child_st, dup_cost, loss_cost, lca_fn=lca_fn, build_tree=False
            )
            score += poly_cost

    root_depth = depth[node_map[gt]]
    if root_depth > 0:
        score += loss_cost * root_depth
    return score


def resolve_polytomies(
    gt: Tree,
    st_wrapper: SmrtTree,
    weights: Tuple[float, float] = (1, 1),
    _precomp=None,
) -> float:
    """
    Resolve EVERY polytomy in `gt` in-place via exact PolytomySolver DP against `st_wrapper`.

    Runs in a single bottom-up postorder pass over `gt`:
      * Leaf LCA mappings are indexed once from `st_wrapper` (matching FlatTree's pure-species
        leaf lookup).
      * Because resolving a polytomy p preserves M(p) = lca_S(M(c) for c in p.children),
        each polytomy is resolved independently and exactly in O(d^2) time without copying `gt`.

    Returns the sum of internal DL costs across all resolved polytomies.
    """
    dup_cost, loss_cost = weights
    _, lca_fn, leaf_by_pure, st_root = (
        _precomp if _precomp is not None else _prepare_species_context(st_wrapper)
    )

    node_map: Dict[Tree, Tree] = {}
    total_extra_cost = 0.0

    for node in list(gt.traverse("postorder")):
        if node.is_leaf():
            sp = splitSpec(node.name)
            node_map[node] = leaf_by_pure.get(sp, st_root)
            continue

        children = list(node.children)
        child_st = [node_map[c] for c in children]
        m = child_st[0]
        for sn in child_st[1:]:
            m = lca_fn(m, sn)
        node_map[node] = m

        if len(children) > 2:
            detached = [c.detach() for c in children]
            resolved, extra_cost = resolve_single_polytomy(
                detached, child_st, dup_cost, loss_cost, lca_fn=lca_fn, build_tree=True
            )
            total_extra_cost += extra_cost
            # Splice resolved's two children directly onto `node` to preserve node's
            # parent, branch length, support, and root identity.
            for rc in list(resolved.children):
                node.add_child(rc.detach())

    return total_extra_cost


def root_and_resolve(
    gt: Tree,
    st_wrapper: SmrtTree,
    weights: Tuple[float, float] = (1, 1),
) -> float:
    """
    Exact polynomial-time JOINT rooting and polytomy resolution of an unrooted (binary or
    non-binary) or root-polytomic gene tree `gt` under weighted DL reconciliation.

    Theorem (Exact Unrooted Non-Binary Rooting + Resolution):
      Every rooted binary refinement T of an unrooted tree U places its root either:
        (A) on an existing edge e = (u, v) of U (edge-rooted tree U_e), or
        (B) strictly inside the binary resolution of some polytomy vertex v of U with
            unrooted degree >= 4 (vertex-rooted tree U_v).
      Moreover, if an edge e = (u, v) is incident to any vertex with unrooted degree >= 4,
      every binary refinement of U_e is already a binary refinement of U_v (dominated edge
      pruning). For example, a star tree of degree d >= 4 evaluates only 1 candidate (U_root)
      in O(d^2) time, while an unrooted binary tree evaluates all 2n - 3 edges identically
      to Notung.

    Mutates `gt` in-place into a globally minimum-DL rooted binary refinement and returns
    its exact total DL reconciliation score.
    """
    precomp = _prepare_species_context(st_wrapper)
    _remove_knuckles(gt)

    if len(list(gt.iter_leaves())) <= 2:
        return score_with_polsolver(gt, st_wrapper, weights, _precomp=precomp)

    for i, n in enumerate(gt.traverse()):
        n.add_feature("_pol_tid", i)

    unrooted_deg = {
        n: (len(n.children) if n.is_root() else len(n.children) + 1)
        for n in gt.traverse()
    }
    skip_second_root_child = gt.children[1] if len(gt.children) == 2 else None

    best_score = _INF
    best_kind: Optional[str] = None
    best_tid: Optional[int] = None

    # Case A: Non-dominated edge rootings (both endpoints have unrooted degree <= 3)
    for node in gt.traverse():
        if node.is_root() or node is skip_second_root_child:
            continue
        if unrooted_deg[node] >= 4 or unrooted_deg[node.up] >= 4:
            continue
        cand = gt.copy()
        target = cand.search_nodes(_pol_tid=node._pol_tid)[0]
        cand.set_outgroup(target)
        _remove_knuckles(cand)
        sc = score_with_polsolver(cand, st_wrapper, weights, _precomp=precomp)
        if sc < best_score:
            best_score = sc
            best_kind = "edge"
            best_tid = node._pol_tid

    # Case B: Vertex rootings at every vertex with unrooted degree >= 4
    for node in gt.traverse():
        if unrooted_deg[node] < 4:
            continue
        cand = gt.copy()
        if not node.is_root():
            target = cand.search_nodes(_pol_tid=node._pol_tid)[0]
            cand.set_outgroup(target)
            _remove_knuckles(cand)
            target_in_cand = cand.search_nodes(_pol_tid=node._pol_tid)[0]
            t_children = [c.detach() for c in list(target_in_cand.children)]
            target_in_cand.detach()
            for tc in t_children:
                cand.add_child(tc)
        sc = score_with_polsolver(cand, st_wrapper, weights, _precomp=precomp)
        if sc < best_score:
            best_score = sc
            best_kind = "vertex"
            best_tid = node._pol_tid

    # Apply the winning rooting in-place onto `gt`
    if best_tid is not None:
        best_target = gt.search_nodes(_pol_tid=best_tid)[0]
        if best_kind == "edge":
            gt.set_outgroup(best_target)
            _remove_knuckles(gt)
        elif best_kind == "vertex" and not best_target.is_root():
            gt.set_outgroup(best_target)
            _remove_knuckles(gt)
            best_target = gt.search_nodes(_pol_tid=best_tid)[0]
            t_children = [c.detach() for c in list(best_target.children)]
            best_target.detach()
            for tc in t_children:
                gt.add_child(tc)

    for n in gt.traverse():
        if hasattr(n, "_pol_tid"):
            n.del_feature("_pol_tid")

    # Materialize the exact optimal binary resolution once on the winning rooting
    resolve_polytomies(gt, st_wrapper, weights, _precomp=precomp)
    _remove_knuckles(gt)
    return best_score
