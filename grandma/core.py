"""
core.py - the mathematics of GRANDMA: grouping, the target sweep, and pairwise
duplication-loss reconciliation. Everything here is computation over FlatTrees;
orchestration, I/O and multiprocessing live in ops.py / reconcile.py.

======================================================================================
1. GROUPING - what states a mapping unit may take
======================================================================================
A unit is a monophyletic clade of gene copies whose species all lie in the donor clade.
GRAMPA collapses each unit and tries only the c CONSTANT assignments (all of it into
copy 0, ..., all into copy c-1). That is not loss-free: consolidating a unit forces
M(root(U)) strictly inside one copy and therefore FORBIDS M(root(U)) = rho, the node
where the two sub-genomes join - precisely the node representing the polyploidy event.
Minimal counterexample: S=(A,(B,C)), G=((g_A,g_B),g_C), H1=H2=root; the collapsed search
returns 5, the true minimum is 3.

  Lemma (unit locality). Everything outside subtree(root(U)) depends on U only through
  M(root(U)), so
      cost = sum_i local_i(assignment of U_i) + ext(M(root(U_1)), ..., M(root(U_g)))
  exactly, whenever the units are DISJOINT CLADES all of whose leaves are donor-clade
  copies - which is what compute_groups produces.

  Corollary. Enumerating, per unit, one minimal-local-cost representative per achievable
  value of M(root(U)) is EQUIVALENT to enumerating all c^|U| assignments. The achievable
  images are the c copy images plus lca{h_k : k in K} over the subsets K actually used,
  and those are the internal nodes of the topology induced on the c copy roots - at most
  c-1. So a unit has at most 2c-1 states whatever its size: 3 for two copies, 5 for
  three, 7 for four.

exact=True repairs this without giving up collapsing. Every FREE multi-leaf unit gains a
third state, "mixed", carried as one canonical split plus a per-target correction

    corr_U[t] = local_min_U(mixed, t) - local_U(canonical split, t)

which is legitimate because every split of U gives M(root(U)) = rho, so the rest of the
tree cannot tell two splits apart (unit locality) and only the LOCAL term differs. The
correction comes from a 3-state DP over the unit's clade, vectorised over targets:
inside a unit every image depth is one of

    backbone : d_S(x_v) + A(t)          A(t) = 1 iff t is an ancestor-or-self of h
    graft    : d_S(x_v) + D(t)+1-d(h)   D(t) = d_S(t)
    rho      : R(t)                     R(t) = d_S(lca_S(t, h))

and every duplication indicator inside a unit is target-INDEPENDENT, because a unit's
images live in subtree(h), in its copy, or at rho, and rho is never inside subtree(h).

`unit_states` computes exactly that with an O(|U|*(2c-1)^2) DP (standard engine);
`TargetSweep._mixed_correction` computes the same thing for the sweep, where the copies
move with the target. The unit RULE therefore affects only speed, never the answer.
A PINNED unit gets no mixed state - which is exact only where pinning itself is exact
(pinning_is_exact below: two copies and dup_cost <= loss_cost). Elsewhere pinned units
are enumerated like free ones.

======================================================================================
2. TARGET SWEEP - every placement of a donor clade in one pass
======================================================================================
Each candidate is T(h, t) = S with a copy C of subtree(h) grafted above target t.
Instead of building and reconciling each of the O(N) candidates, the cost is written as
a function of t and evaluated for all t at once.

  Lemma (graft collapse). In T(h, t), with r the new node above t, for c in C and any
  backbone node v:  lca_T(c, v) = r if v <= t, else lca_S(t, v); and in both cases
  d_T(lca_T(c, v)) = d_S(lca_S(t, v)).
  Proof. If v <= t then lca_S(t,v) = t and d_T(r) = d_S(t), since r takes t's old depth.
  Otherwise lca_S(t,v) is a proper ancestor of t, hence outside subtree(t), so the
  insertion leaves its depth unchanged. []

From the outside the graft behaves as the single point r. With the closed form
    cost = (dup + 2*loss)*D + loss*(sum_leaves d(M) - sum_internal d(M) - 2(n-1))
and each gene-tree node classified pure-C / pure-B / mixed:

    cost(sigma, t) = const(sigma)
                   + loss * m(sigma) * (d_S(t)+1)      m = # maximal pure-C clades
                   + loss * Omega_sigma(t)             subtree sum over S
                   - loss * F_sigma(t)                 ancestral prefix sum over S
                   + (dup + 2*loss) * (D_pure(sigma) + D_mix(sigma, t))

    Omega(t) = #{pure-B LEAF images inside subtree(t)} - #{pure-B INTERNAL images ...}
    F(t)     = sum over mixed nodes u of d_S(lca_S(t, w_u)), w_u = lca of u's backbone
               images (a constant per node), which expands to a root-path sum:
                   F(t) = sum over a in anc(t), a != root, of c(a)
                   c(a) = #{mixed u : w_u in subtree(a)}

A pure-B node has only pure-B children and a pure-C node only pure-C children, so
D_pure is target-independent; only MIXED nodes move, and each is an O(1) region of S
(_mixed_dup_region). Every target-dependent term is a subtree sum (a preorder interval)
or a root-path sum (a difference array over intervals), so all resolve with cumulative
sums and the per-target loop disappears.

Scope: exactly TWO copies (single-target candidates), a singly labelled bifurcating
species tree. Multi-target candidates go through PairwiseRecon.

Speed dials that never change the answer: `pin` (sister-based pinning; targets grouped
by pinning pattern, each group swept with its free units - applied only where
pinning_is_exact holds, i.e. dup_cost <= loss_cost for the sweep), `gray` (incremental Gray-code
enumeration, one unit per step, walk stopping at the first dominating ancestor that
keeps its class and image) and `batch` (assignments resolved per vectorised pass).
gray=False rebuilds per combination and is kept as the reference oracle.

Complexity: O(P*(n_G+N)) for ALL N targets per gene tree, P = prod of per-unit state
counts, against O(2^g*n_G*N) for building and reconciling each candidate. Exact grouping
costs (3/2)^(#free multi-leaf units) - the same factor unit_states costs the engine.

======================================================================================
3. PAIRWISE RECONCILIATION - Zmasek-Eddy / Durand duplication-loss
======================================================================================
Scores a gene tree against a species or MUL-tree given a leaf mapping: a duplication
where a node's image equals a child's, losses from the depth gaps. One postorder pass
over integer arrays, O(1) LCA via an Euler tour and a sparse table. PairwiseRecon owns
reconcile_sl (singly labelled) and reconcile_permutation (MUL-trees, enumerating unit
states with the same Gray-code machinery the sweep uses).
"""

from __future__ import annotations

import array
import itertools
import numpy as np
from typing import (Any, Callable, Dict, Iterable, Iterator, List, Optional,
                    Sequence, Set, Tuple, Union)

from .models import SmrtTree, MulTree, GroupData, Map, NameRegistry, FlatTree, splitSpec, RULES, STRICT_RULE, ENGINE_RULE, MAXIMAL_RULE

_INF = float('inf')

def _prod(it: Iterable[int]) -> int:
    r = 1
    for x in it:
        r *= x
    return r

# node classes
C, B, X = 0, 1, 2                 # pure-C (graft), pure-B (backbone), mixed

def map_order_key(m: Map) -> Tuple[Tuple[str, str], ...]:
    """The canonical order of maps: by the sorted (gene node, image) name pairs. The least
    map under it is alpha* - what reconcile_dp_map returns and what the outputs show first."""
    return tuple(sorted((g, v[0]) for g, v in m.cor.items()))

def pinning_is_exact(n_copies: int, dup_cost: float, loss_cost: float) -> bool:
    """
    Whether sister-based pinning may be applied without changing the optimum.

    Pinning fixes a unit to the copy whose sister clade holds the unit's gene-tree
    sister. That loses no optimum ONLY for candidates with exactly two copies of the
    donor clade and duplications that cost no more than losses (proofs document,
    Thm. 2.7). Outside that scope, splitting the unit across copies can remove
    duplications INSIDE the unit and beat the pinned copy (Prop. 2.8): a 3-copy (Model)
    counterexample exists at unit costs, and a 2-copy one at dup = 5 x loss. So pinned
    units must then be enumerated like free ones. The pinning pattern still defines the
    cap metric, so the set of analysed gene trees does not change - only the enumeration.
    """
    return n_copies == 2 and dup_cost <= loss_cost

def unpinned_groups(gd: GroupData) -> GroupData:
    """The same units with every pinned (fixed) unit made free (ambiguous)."""
    if not gd.fixed_groups:
        return gd
    return GroupData(list(gd.ambiguous_groups) + [list(grp) for grp, _ in gd.fixed_groups], [])

# --------------------------------------------------------------------------
# Grouping
# --------------------------------------------------------------------------

def unit_clade(gt_flat: FlatTree, unit_leaves: Sequence[int]) -> Tuple[int, List[int]]:
    """(postorder of the unit's clade, backbone image x_v of every node)."""
    cs, cf, parents = gt_flat.children_start, gt_flat.children_flat, gt_flat.parents
    target = set(unit_leaves)
    # find the root of the unit's clade
    root = unit_leaves[0]
    while True:
        p = parents[root]
        if p < 0:
            break
        stack, sub = [p], set()
        while stack:
            v = stack.pop()
            a, b = cs[v], cs[v + 1]
            if a == b:
                sub.add(v)
            else:
                stack.extend(cf[a:b])
        if sub <= target:
            root = p
        else:
            break
    # postorder of the unit's clade
    order, stack = [], [(root, False)]
    while stack:
        v, done = stack.pop()
        if done:
            order.append(v)
            continue
        stack.append((v, True))
        stack.extend((c, False) for c in cf[cs[v]:cs[v + 1]])
    return root, order

def unit_states(gt_flat: FlatTree, unit_leaves: Sequence[int],
                leaf_targets: Dict[int, Sequence[int]],
                mul_flat: FlatTree, dup_cost: int, loss_cost: int,
                exact: bool = True) -> List[Tuple[int, ...]]:
    """
    The assignment patterns a unit may take, aligned with `unit_leaves`.

    leaf_targets[leaf] -> the MUL-tree node ids of that species' copies, in copy order.

    exact=False  : the c CONSTANT patterns only, i.e. GRAMPA's behaviour.
    exact=True   : one minimal-local-cost representative per achievable image of the
                   unit's clade root (<= 2c-1 of them), which by the corollary above is
                   equivalent to enumerating every assignment of the unit.

    Returned patterns are tuples of MUL-tree NODE IDS, one per leaf of `unit_leaves`, so
    the caller can apply them without knowing anything about the DP.
    """
    n_copies = max((len(leaf_targets[x]) for x in unit_leaves), default=0)
    if n_copies == 0:
        return []

    # --- constant patterns (always present, and the only ones when exact=False) ---
    constants: List[Tuple[int, ...]] = []
    for k in range(n_copies):
        constants.append(tuple(leaf_targets[x][k if k < len(leaf_targets[x]) else 0]
                               for x in unit_leaves))
    if not exact or len(unit_leaves) == 1:
        # A single-leaf unit cannot be split, so its states ARE the constants.
        seen, out = set(), []
        for pat in constants:
            if pat not in seen:
                seen.add(pat)
                out.append(pat)
        return out

    # --- DP over the unit's clade ---------------------------------------------
    root, order = unit_clade(gt_flat, unit_leaves)
    cs, cf = gt_flat.children_start, gt_flat.children_flat
    nd = mul_flat.node_depths
    lca = mul_flat.get_lca

    pos = {x: i for i, x in enumerate(unit_leaves)}
    # table[v] : image -> (cost, assignment as a dict leaf -> node)
    table: Dict[int, Dict[int, Tuple[float, dict]]] = {}

    for v in order:
        s, e = cs[v], cs[v + 1]
        if s == e:
            if v not in pos:
                raise ValueError("unit is not a clade: an outside leaf was reached")
            table[v] = {t: (0, {v: t}) for t in leaf_targets[v]}
            continue

        c1, c2 = cf[s], cf[s + 1]
        cur: Dict[int, Tuple[float, dict]] = {}
        for i1, (k1, a1) in table[c1].items():
            d1 = nd[i1]
            for i2, (k2, a2) in table[c2].items():
                m = lca(i1, i2)
                dm = nd[m]
                if m == i1 or m == i2:
                    c = dup_cost
                    l1, l2 = d1 - dm, nd[i2] - dm
                else:
                    c = 0
                    l1, l2 = d1 - dm - 1, nd[i2] - dm - 1
                if l1 > 0:
                    c += loss_cost * l1
                if l2 > 0:
                    c += loss_cost * l2
                tot = k1 + k2 + c
                prev = cur.get(m)
                if prev is None or tot < prev[0]:
                    merged = dict(a1)
                    merged.update(a2)
                    cur[m] = (tot, merged)
        table[v] = cur
        # free the children: the DP only ever needs the frontier
        table.pop(c1, None)
        table.pop(c2, None)

    out, seen = [], set()
    for _img, (_cost, assign) in sorted(table[root].items()):
        pat = tuple(assign[x] for x in unit_leaves)
        if pat not in seen:
            seen.add(pat)
            out.append(pat)
    # the constants are always achievable images, but keep them explicitly in case a
    # degenerate tree makes the DP miss one (it cannot, but the guard is free)
    for pat in constants:
        if pat not in seen:
            seen.add(pat)
            out.append(pat)
    return out

# --------------------------------------------------------------------------
# Gene-tree UNIT RULE - two implementations of the same semantics
# --------------------------------------------------------------------------
# compute_groups walks ETE trees during cull; compute_units walks FlatTrees during the
# sweep. They MUST produce the same partition: a clade is collapsed iff all its leaves
# are donor-clade copies and its two CHILDREN's species sets are disjoint (a check made
# at that node only - a species may therefore repeat inside one group). If you change
# one, change the other, and re-run the agreement test.

def _enforce_rule(rule: RULES):
    if rule not in (STRICT_RULE, ENGINE_RULE, MAXIMAL_RULE):
        raise ValueError(f"invalid unit rule {rule}: must be 0, 1 or 2")

def compute_units(gt_flat: FlatTree, clade_species: Set[int], rule: RULES = ENGINE_RULE) -> List[List[int]]:
    """
    The ambiguous units: clades of G whose leaves are all donor-clade gene copies.
    The three rules differ ONLY in how coarsely they collapse; all three partition the
    same set of movable leaves into disjoint clades, which is the only property the
    unit-locality decomposition needs (see unit_states).

    'strict'  requires the whole clade to be transitively duplicate-free, which is what
        the GRAMPA paper describes, but fails to implement. Finer than 'engine'; retained
        as a research knob for comparing the stated rule against the implemented one.
        Matches neither engine exactly.

    'engine'  (default) reproduces core.compute_groups EXACTLY, i.e. GRAMPA's
        non-exact grouping, including its duplicate test: a clade is collapsed when the
        species sets of its TWO CHILDREN are disjoint - a check made at that node only,
        not over the whole clade, so a species may appear several times inside one group
        (e.g. ((x,x),y) merges with a sibling carrying neither x nor y). REQUIRED
        whenever scores must be comparable with the predecessor.

    'maximal' the coarsest valid decomposition: maximal clades ALL of whose leaves are
        movable, duplicates included. Never produces more units than 'engine' (it drops
        a restriction), and with exact grouping fewer, larger units are strictly cheaper
        - merging k units trades a factor >= 2^k in the outer product for O(|U|) in the
        local DP. Only sound WITH exact states: without them, collapsing a unit that is
        not duplicate-free is precisely GRAMPA's second grouping defect.

    No pinning is applied here: pinning is target-dependent (TargetSweep.pin_states,
    and check_pin on the ETE side).
    """
    cs, cf, post = gt_flat.children_start, gt_flat.children_flat, gt_flat.postorder
    names = gt_flat.node_to_name_id

    _enforce_rule(rule)

    if rule == ENGINE_RULE:
        groups: Dict[int, List[int]] = {}
        singles: Dict[int, bool] = {}
        info: Dict[int, tuple] = {}
        for u in post:
            s, e = cs[u], cs[u + 1]
            if s == e:
                sp = names[u]
                is_h1 = sp in clade_species
                info[u] = ({sp}, [u], [u] if is_h1 else [])
                if is_h1:
                    singles[u] = True
                continue
            u_s, u_l, u_a, all_h1, total = set(), [], [], True, 0
            for c in cf[s:e]:
                c_s, c_l, c_a = info[c]
                u_s |= c_s
                u_l += c_l
                u_a += c_a
                total += len(c_s)
                if not c_s <= clade_species:
                    all_h1 = False
            if all_h1 and len(u_s) == total and (e - s) > 1:
                for r in u_a:
                    groups.pop(r, None)
                    singles.pop(r, None)
                groups[u] = u_l
                u_a = [u]
            info[u] = (u_s, u_l, u_a)
        return [list(v) for v in groups.values()] + [[k] for k in singles]

    # --- 'maximal' and 'strict' share one bottom-up pass ----------------------
    leaves_below: Dict[int, List[int]] = {}
    species_below: Dict[int, set] = {}
    all_in: Dict[int, bool] = {}
    dup_free: Dict[int, bool] = {}
    unit_root: Dict[int, Optional[int]] = {}
    strict = (rule == STRICT_RULE)

    for u in post:
        s, e = cs[u], cs[u + 1]
        if s == e:
            sp = names[u]
            leaves_below[u] = [u]
            all_in[u] = sp in clade_species
            if strict:
                species_below[u] = {sp}
                dup_free[u] = True
            unit_root[u] = u if all_in[u] else None
        else:
            c1, c2 = cf[s], cf[s + 1]
            leaves_below[u] = leaves_below[c1] + leaves_below[c2]
            all_in[u] = all_in[c1] and all_in[c2]
            if strict:
                species_below[u] = species_below[c1] | species_below[c2]
                dup_free[u] = (dup_free[c1] and dup_free[c2]
                               and not (species_below[c1] & species_below[c2]))
                unit_root[u] = u if (all_in[u] and dup_free[u]) else None
            else:
                unit_root[u] = u if all_in[u] else None

    units, taken = [], set()
    for u in reversed(post):                       # parents before their descendants
        if unit_root[u] is None:
            continue
        blk = leaves_below[u]
        if any(x in taken for x in blk):
            continue
        units.append(blk)
        taken.update(blk)
    return units

def group_units(gt: SmrtTree, h_clade: Sequence[str], registry: NameRegistry,
                rule: RULES = ENGINE_RULE) -> List[Tuple[List[str], List[str]]]:
    """
    The target-independent half of compute_groups: every unit of `gt` for the donor clade
    `h_clade`, as (its leaf names, the leaf names of its gene-tree sister), groups first and
    then single leaves, in the order compute_groups pins them. It depends on the gene tree,
    the donor clade and the rule only - not on where the copy is grafted - so the pairwise
    collapse computes it once per donor clade and gene tree (see ops._collapse_task) and
    pins it for every target with pin_units.

    Registry-optimized O(N) grouping over the ETE tree: integer IDs for the set
    operations (union / subset).
    """
    _enforce_rule(rule)
    if rule == STRICT_RULE:
        raise NotImplementedError("compute_groups implements 'engine' and 'maximal'; "
                                  "'strict' exists on the flat side for rule comparison "
                                  "only and must not be used by the pairwise engine.")
    maximal = (rule == MAXIMAL_RULE)

    h1_target_ids = {registry.get_id(name) for name in h_clade}
    # Cache: node -> (species_id_set, leaf_names_list, active_roots)
    # species_id_set: Set[int] - much faster than Set[str]
    groups, singles, node_info = {}, {}, {}

    # Raw ete3 traversal - Maximum speed!
    for node in gt.ete_tree.traverse("postorder"):
        if node.is_leaf():
            # Extract name and convert to ID
            sp_name = splitSpec(node.name)
            sp_id = registry.get_id(sp_name)
            is_h1 = sp_id in h1_target_ids
            
            s_set, l_list = {sp_id}, [node.name]
            if is_h1:
                singles[node.name] = [] 
                a_roots = [node.name]
            else:
                a_roots = []
            node_info[node] = (s_set, l_list, a_roots)
            
        else:
            u_s_set, u_l_list, u_a_roots = set(), [], []
            all_h1_descendants, total_species_count = True, 0
            
            for child in node.children:
                c_s_set, c_l_list, c_a_roots = node_info[child]
                u_s_set.update(c_s_set)
                u_l_list.extend(c_l_list)
                u_a_roots.extend(c_a_roots)
                total_species_count += len(c_s_set)
                
                # Integer set subset check is highly optimized
                if not c_s_set.issubset(h1_target_ids):
                    all_h1_descendants = False
            
            # 'maximal' drops the sibling-disjointness test: a clade is collapsed as soon
            # as every leaf under it is movable. Never yields more units than 'engine'.
            collapsible = all_h1_descendants and len(node.children) > 1 and (
                maximal or len(u_s_set) == total_species_count)
            if collapsible:

                # Valid Group
                for r in u_a_roots:
                    groups.pop(r, None)
                    singles.pop(r, None)
                groups[node.name] = [u_l_list, []]
                u_a_roots = [node.name]
            
            node_info[node] = (u_s_set, u_l_list, u_a_roots)

    # --- Post-Processing ---
    
    def fill_anc_leaves(n_name, target_dict):
        n_obj = gt.get_node(n_name)
        if not n_obj or not n_obj.up: return
        p_obj = n_obj.up
        if p_obj in node_info and n_obj in node_info:
            p_leaves = node_info[p_obj][1]
            n_leaves_set = set(node_info[n_obj][1])
            anc_list = [l for l in p_leaves if l not in n_leaves_set]
            if target_dict is groups:
                target_dict[n_name][1] = anc_list
            else: # is singles
                target_dict[n_name] = anc_list

    for g_name in groups: fill_anc_leaves(g_name, groups)
    for s_name in singles: fill_anc_leaves(s_name, singles)

    return ([(g_leaves, anc_leaves) for g_leaves, anc_leaves in groups.values()]
            + [([s_name], anc_leaves) for s_name, anc_leaves in singles.items()])

def pin_units(units: List[Tuple[List[str], List[str]]], registry: NameRegistry,
              h1_sisters: Optional[Set[str]], hx_sisters_list: Optional[List[Set[str]]]) -> GroupData:
    """The target-dependent half of compute_groups: pin the units of group_units by the
    MUL-tree's sister sets (fixed) or leave them free (ambiguous), keeping their order."""
    # List of List[int], List of (List[int], int)
    final_ambiguous, final_fixed = [], [] 

    def check_pin(unit_nodes, anc_leaves):
        # Convert to Set for fast subset math
        group_sis_specs = {splitSpec(n) for n in anc_leaves}
        if group_sis_specs:
            if h1_sisters and group_sis_specs.issubset(h1_sisters):
                # Index 0 corresponds to the Base/H1 target
                final_fixed.append((registry.get_ids(unit_nodes), 0))
                return
            for idx, hx_sisters in enumerate(hx_sisters_list):
                if hx_sisters and group_sis_specs.issubset(hx_sisters):
                    # Index idx + 1 corresponds to H2 (1), H3 (2), etc.
                    final_fixed.append((registry.get_ids(unit_nodes), idx + 1))
                    return
        final_ambiguous.append(registry.get_ids(unit_nodes))

    for unit_nodes, anc_leaves in units: check_pin(unit_nodes, anc_leaves)

    return GroupData(final_ambiguous, final_fixed)

def compute_groups(gt: SmrtTree, mul_data: MulTree, registry: NameRegistry, h1_sisters: Set[str] = None,
                    hx_sisters_list: List[Set[str]] = None, rule: RULES = ENGINE_RULE,
                    units: Optional[List[Tuple[List[str], List[str]]]] = None) -> GroupData:
    """
    The units of `gt` against one MUL-tree, pinned or free: pin_units(group_units(...)).
    `units`, when given, must be group_units(gt, mul_data.h_clade, registry, rule) - the
    target-independent half, which callers scoring many targets of one donor reuse.

    `rule` MUST match the one compute_units is given on the flat side: the two are the
    same rule on two representations, and the sweep and the pairwise engine only agree
    because they partition identically. See compute_units for what each rule means;
    'maximal' is sound only with exact unit states.
    """
    if units is None:
        units = group_units(gt, mul_data.h_clade, registry, rule)
    else:
        _enforce_rule(rule)

    # Sister checking
    if mul_data.h1_node and (h1_sisters is None):
        h1_sisters, hx_sisters_list = mul_data.get_sister_clades()

    return pin_units(units, registry, h1_sisters, hx_sisters_list)

# --------------------------------------------------------------------------
# Common utilities for sweep and pairwise reconciliation
# --------------------------------------------------------------------------

def _mixed_radix_gray(radices: Sequence[int]) -> Iterator[Tuple[int, int]]:
    """
    Reflected mixed-radix Gray code. Yields (position, new_digit) for every step
    after the initial all-zero tuple, visiting each tuple exactly once and changing
    exactly ONE coordinate per step.
    """
    n = len(radices)
    if n == 0 or any(r <= 0 for r in radices):
        return
    digits = [0] * n
    direction = [1] * n
    while True:
        i = n - 1
        while i >= 0:
            nxt = digits[i] + direction[i]
            if 0 <= nxt < radices[i]:
                digits[i] = nxt
                yield i, nxt
                break
            direction[i] = -direction[i]
            i -= 1
        else:
            return

def _group_ancestors(gt_flat: FlatTree, group_leaves: List[List[int]]
                        ) -> Tuple[List[List[int]], List[int]]:
    """
    For every group, the ancestors of its leaves in postorder, plus the index at
    which those ancestors start dominating the WHOLE group.

    Beyond that index the ancestors form a chain, so once such a node's LCA image
    is unchanged, no node above it can change either and the update can stop.
    """
    n = gt_flat.num_nodes
    parents, post = gt_flat.parents, gt_flat.postorder
    post_idx = [0] * n
    for i, u in enumerate(post):
        post_idx[u] = i

    anc_lists: List[List[int]] = []
    chain_starts: List[int] = []
    for grp in group_leaves:
        counts: Dict[int, int] = {}
        for leaf in grp:
            p = parents[leaf]
            while p != -1:
                counts[p] = counts.get(p, 0) + 1
                p = parents[p]
        anc = sorted(counts, key=post_idx.__getitem__)
        full = len(grp)
        start = len(anc)
        for i, u in enumerate(anc):
            if counts[u] == full:
                start = i
                break
        anc_lists.append(anc)
        chain_starts.append(start)
    return anc_lists, chain_starts

# --------------------------------------------------------------------------
# Species tree indexing
# --------------------------------------------------------------------------

class SpeciesIndex:
    """Precomputed, target-independent structure of the species tree."""

    __slots__ = ('st_flat', 'n', 'parent', 'depth', 'preorder', 'postorder', 'children',
                 'tin', 'tout', 'root', 'sp_of_leaf', 'node_of_species',
                 'tin_np', 'tout_np', 'depth_np')

    def __init__(self, st_flat: FlatTree) -> None:
        self.st_flat = st_flat
        n = self.n = st_flat.num_nodes
        cs, cf = st_flat.children_start, st_flat.children_flat
        self.parent = list(st_flat.parents)
        self.children = [list(cf[cs[v]:cs[v + 1]]) for v in range(n)]
        self.root = st_flat.root_id
        self.depth = list(st_flat.node_depths)

        # preorder / postorder and subtree intervals, one DFS
        tin = [0] * n
        tout = [0] * n
        pre, post = [], []
        clock = 0
        stack = [(self.root, False)]
        while stack:
            v, done = stack.pop()
            if done:
                post.append(v)
                tout[v] = clock - 1          # inclusive: last preorder index in subtree(v)
                continue
            tin[v] = clock
            clock += 1
            pre.append(v)
            stack.append((v, True))
            for c in reversed(self.children[v]):
                stack.append((c, False))
        self.tin, self.tout, self.preorder, self.postorder = tin, tout, pre, post

        # Vectorised views. Every target-dependent quantity in the sweep is either a
        # subtree sum (an interval in preorder space) or a root-path sum (a difference
        # array over subtree intervals), so both become cumsums and the per-target loop
        # disappears entirely.
        self.tin_np = np.asarray(tin, dtype=np.int64)
        self.tout_np = np.asarray(tout, dtype=np.int64)
        self.depth_np = np.asarray(self.depth, dtype=np.int64)

        # species name id -> backbone node (S is singly labelled)
        self.node_of_species: Dict[int, int] = {}
        for v in range(n):
            if cs[v] == cs[v + 1]:
                self.node_of_species[st_flat.node_to_name_id[v]] = v

    # ---- structural queries ------------------------------------------------
    def is_desc(self, v: int, t: int) -> bool:
        """v is a descendant-or-self of t."""
        return self.tin[t] <= self.tin[v] <= self.tout[t]

    def child_toward(self, w: int, x: int) -> int:
        """The child of w that is an ancestor-or-self of x (x must be strictly below w)."""
        for c in self.children[w]:
            if self.is_desc(x, c):
                return c
        raise ValueError("child_toward: x is not below w")

    def other_child(self, w: int, c: int) -> int:
        for k in self.children[w]:
            if k != c:
                return k
        raise ValueError("other_child: w is not bifurcating")

    # ---- the two linear resolvers -----------------------------------------
    def subtree_sum(self, marks: Sequence[float]) -> List[float]:
        """out[t] = sum of marks over subtree(t). One postorder pass."""
        out = list(marks)
        for v in self.postorder:
            p = self.parent[v]
            if p >= 0:
                out[p] += out[v]
        return out

    def rootpath_sum(self, marks: Sequence[float]) -> List[float]:
        """out[t] = sum of marks over the ancestors-or-self of t. One preorder pass."""
        out = list(marks)
        for v in self.preorder:
            p = self.parent[v]
            if p >= 0:
                out[v] += out[p]
        return out

# --------------------------------------------------------------------------
# The Sweep
# --------------------------------------------------------------------------

class TargetSweep:
    """Scores one gene tree against every placement of one donor clade."""

    def __init__(self, sidx: SpeciesIndex, dup_cost: int = 1, loss_cost: int = 1) -> None:
        self.S = sidx
        self.dup_cost = dup_cost
        self.loss_cost = loss_cost
        # Built ONCE: the closure depends only on the species tree, and the hot paths
        # (_cost_vector, _init_state, _flip, _mixed_correction) would otherwise allocate
        # a function object plus four cell bindings on every call.
        try:
            self._lca: Callable[[int, int], int] = sidx.st_flat.get_lca
        except AttributeError:
            raise ValueError("SpeciesIndex must be built with a FlatTree that has an LCA table.")
        #st = getattr(sidx, 'st_flat', None)
        #(
        #    st.get_lca if (st is not None and getattr(st, 'rmq_table', None))
        #    else self._lca_factory())
        self._scalar_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        # Precomputed LCA-depth matrix L_S[tin[w], t] = d_S(lca_S(t, w)) for n <= 512:
        # replaces the slow per-element np.add.at scatter in _resolve_batch with one BLAS
        # matmul (xw @ L_S == F - c_root). Built lazily on first batch flush.
        self._lca_depth_mat: Optional[np.ndarray] = None

    # ----------------------------------------------------------------------
    # PINNING REGIONS
    # ----------------------------------------------------------------------

    def _unit_sisters(self, gt_flat: FlatTree,
                      units: Sequence[Sequence[int]]) -> List[Set[int]]:
        """
        For every unit, the species of its SISTER clade in the gene tree - exactly the
        `anc_leaves` that compute_groups/check_pin look at (the leaves of the unit root's
        parent, minus the unit's own leaves; empty when the unit root is the gene-tree
        root). Returned as a set of species name-ids.
        """
        cs, cf, post, names = (gt_flat.children_start, gt_flat.children_flat,
                               gt_flat.postorder, gt_flat.node_to_name_id)
        parent = gt_flat.parents
        below = {}
        for u in post:
            s, e = cs[u], cs[u + 1]
            below[u] = {names[u]} if s == e else (below[cf[s]] | below[cf[s + 1]])

        leaf_set = {}
        for i, grp in enumerate(units):
            leaf_set[i] = set(grp)

        out = []
        for grp in units:
            # the unit root: the deepest node whose leaf set is exactly this unit
            root = grp[0]
            target = set(grp)
            while True:
                p = parent[root]
                if p < 0:
                    break
                s, e = cs[p], cs[p + 1]
                sub = set()
                stack = [p]
                while stack:
                    v = stack.pop()
                    a, b = cs[v], cs[v + 1]
                    if a == b:
                        sub.add(v)
                    else:
                        stack.extend(cf[a:b])
                if sub <= target:
                    root = p
                else:
                    break
            p = parent[root]
            if p < 0:
                out.append(set())
                continue
            s, e = cs[p], cs[p + 1]
            sib = cf[s + 1] if cf[s] == root else cf[s]
            out.append(set(below[sib]))
        return out

    def pin_states(self, gt_flat: FlatTree, h: int, units: Sequence[Sequence[int]],
                   st_flat: FlatTree, valid_targets: Optional[Sequence[int]] = None
                   ) -> Tuple[Dict[int, Tuple[Optional[int], ...]], List[int]]:
        """
        The pinned copy of every unit, as a function of the target.

        Mirrors MulTree.get_sister_clades + GroupData.check_pin:
          * the BACKBONE copy's sister set is blanked when the graft lands inside h's
            sister subtree (or above h itself), because then that sister clade contains
            copies of the donor species;
          * the GRAFT's sister set is clade(t), blanked when t is an ancestor of h;
          * a unit is pinned to the backbone if its gene-tree sister species are
            contained in the (unblanked) backbone sister set - a t-INDEPENDENT test -
            and otherwise to the graft if they are contained in clade(t), i.e. iff
            t is an ancestor-or-self of lca_S(sisters(U)). Backbone takes precedence,
            exactly as check_pin tests h1_sisters before hx_sisters.

        Returns (states, free_counts) where states[t] is a tuple over units with entries
        0 (backbone), 1 (graft) or None (free), and free_counts[t] is the number of free
        units, i.e. len(GroupData.ambiguous_groups) as the engine would count it.
        """
        S = self.S
        n = S.n
        sis_sets = self._unit_sisters(gt_flat, units)

        # h's sister clade in S, and the species it contains
        parent = S.parent[h]
        b_sis_species = set()
        sis_node = -1
        if parent >= 0:
            sis_node = S.other_child(parent, h)
            stack = [sis_node]
            while stack:
                v = stack.pop()
                if not S.children[v]:
                    b_sis_species.add(st_flat.node_to_name_id[v])
                else:
                    stack.extend(S.children[v])

        pin0 = [bool(sset) and sset <= b_sis_species for sset in sis_sets]
        z = []
        for sset in sis_sets:
            if not sset:
                z.append(-1)
                continue
            nodes = [S.node_of_species[sp] for sp in sset if sp in S.node_of_species]
            if len(nodes) != len(sset):
                z.append(-1)                    # a species outside S: never graft-pinned
                continue
            cur = nodes[0]
            lca = self._lca
            for v in nodes[1:]:
                cur = lca(cur, v)
            z.append(cur)

        targets = valid_targets if valid_targets is not None else range(n)
        states, free_counts = {}, [0] * n
        for t in targets:
            backbone_ok = (sis_node >= 0 and t != h and not S.is_desc(t, sis_node))
            graft_ok = not S.is_desc(h, t)
            st = []
            free = 0
            for i in range(len(units)):
                if backbone_ok and pin0[i]:
                    st.append(0)
                elif graft_ok and z[i] >= 0 and S.is_desc(z[i], t):
                    st.append(1)
                else:
                    st.append(None)
                    free += 1
            states[t] = tuple(st)
            free_counts[t] = free
        return states, free_counts

    # ----------------------------------------------------------------------
    def score_all_targets(self, gt_flat: FlatTree, st_flat: FlatTree, h: int,
                          units: Optional[List[List[int]]] = None,
                          valid_targets: Optional[Sequence[int]] = None,
                          rule: RULES = ENGINE_RULE, pin: bool = True,
                          exact: bool = True, gray: bool = True,
                          batch: int = 64) -> np.ndarray:
        """
        costs[t] = MP(G, T(h, t)) for every node t of S, as a NumPy array; entries for
        illegal targets (strict descendants of h) are +inf.
 
        GROUPING - the only switches that change the answer:
          exact=True (default)  keeps the COLLAPSED units and gives every FREE multi-leaf
              unit a third state, "mixed", carried as a canonical split plus a per-target
              correction (_mixed_correction). Exact, at (3/2)^(#free multi-leaf units)
              the work - the same factor grouping.unit_states costs the standard engine.
              A PINNED unit gets no mixed state. That is exact only where pinning is
              (pinning_is_exact: here dup_cost <= loss_cost, the sweep having two
              copies); otherwise pinning is switched off below and every unit is free.
          exact=False           reproduces GRAMPA's collapsing: constant states only.
              rule=ENGINE       see compute_units for the three options. The default
                                rule reproduces the predecessor's grouping exactly.
          units                 overrides the decomposition; only with exact=False.
 
        SPEED DIALS - never change the answer:
          pin    True: sister-based pinning; targets are grouped by pinning pattern and
                 each group swept with its free units only. Falls back to one unpinned
                 sweep when the decomposition would cost more.
          mixed_on_pinned
                 True: pinned units are never mixed - slower and less similar to the
                 standard engine's approach. [DEPRECATED: True is the only valid option]
          gray   True: incremental Gray-code enumeration (one unit changes per step, and
                 the walk up its ancestors stops at the first dominating node that keeps
                 its class and image). False: rebuild from scratch per combination -
                 the reference implementation, kept as an oracle.
          batch  how many assignments are resolved in one vectorised pass.
        """
        S = self.S
        cs = gt_flat.children_start
        names = gt_flat.node_to_name_id
        n_leaves = sum(1 for u in range(gt_flat.num_nodes) if cs[u] == cs[u + 1])

        # backbone image of every gene leaf
        b_of_leaf: Dict[int, int] = {}
        for u in range(gt_flat.num_nodes):
            if cs[u] == cs[u + 1]:
                sp = names[u]
                if sp not in S.node_of_species:
                    raise RuntimeError(f"gene-tree species id {sp} is absent from the "
                                       f"species tree")
                b_of_leaf[u] = S.node_of_species[sp]

        if st_flat is None:
            raise RuntimeError("score_all_targets needs st_flat to read species ids")
        clade_species = {st_flat.node_to_name_id[v]
                         for v in self._clade_leaves(st_flat, h)}

        if exact:
            if units is not None or rule == STRICT_RULE:
                raise ValueError("exact=True cannot be used with `units` or `rule=STRICT`.")
        if units is None:
            # If units are still not, then the path is not_exact, and no exogenous units were given,
            # so we need to compute the default units based on the engine rule or not.
            units = compute_units(gt_flat, clade_species, rule=rule)
        g = len(units)

        best = np.full(S.n, np.inf)
        if g == 0:
            costs = self._cost_vector(gt_flat, h, b_of_leaf, set(), n_leaves)
            best[:] = costs
        else:
            self._cur_units = units
            anc_lists, chain_starts = _group_ancestors(gt_flat, units)
            anc_cache = list(zip(anc_lists, chain_starts))
 
            # Per unit: the two CONSTANT states. The third, "mixed", is added only
            # where the unit is FREE - a pinned unit provably prefers its pinned
            # constant to any split (pinning already implies the unit's gene-tree
            # sisters sit beside that copy, so mixing loses on the internal depths, on
            # the duplications inside the unit, AND at its parent), which is also what
            # the standard engine assumes for its fixed groups. Corrections are built
            # lazily: a unit pinned in every region never pays for one.
            const_states = [[(frozenset(), None), (frozenset(u), None)] for u in units]
            mixed_cache: Dict[int, object] = {}
 
            def mixed_state(i):
                if not exact or len(units[i]) < 2:
                    return None
                if i not in mixed_cache:
                    canon = frozenset(units[i][:1])
                    corr = self._mixed_correction(gt_flat, h, units[i], b_of_leaf, canon)
                    mixed_cache[i] = None if corr is None else (canon, corr)
                return mixed_cache[i]
 
            # ---- pinning regions ------------------------------------------
            # Where pinning_is_exact holds, pinning removes only assignments that are
            # provably not the minimum, so it cannot change these scores - it only
            # shrinks the enumeration. Targets are grouped by their pinning pattern and
            # each group is swept with its free units. If that decomposition would cost
            # more than one unpinned sweep, fall back: identical numbers either way.
            # With dup_cost > loss_cost a split unit can save duplications and beat its
            # pinned copy (proofs, Prop. 2.8), so pinning is not applied at all.
            regions = None
            if pin and pinning_is_exact(2, self.dup_cost, self.loss_cost):
                st_map, _free = self.pin_states(gt_flat, h, units, st_flat, valid_targets)
                by_pattern: Dict[tuple, List[int]] = {}
                for t, pat in st_map.items():
                    by_pattern.setdefault(pat, []).append(t)
                n_states = [2 + (1 if (exact and len(u) > 1) else 0) for u in units]
 
                def radix(pat):
                    r = 1
                    for i, x in enumerate(pat):
                        r *= n_states[i] if x is None else 1
                    return r
                if sum(radix(p) for p in by_pattern) < _prod(n_states):
                    regions = by_pattern
 
            if regions is None:
                all_states = []
                for i in range(g):
                    sl = list(const_states[i])
                    ms = mixed_state(i)
                    if ms is not None:
                        sl.append(ms)
                    all_states.append(sl)
                mn = self._min_over_states(gt_flat, h, b_of_leaf, units, all_states,
                                           n_leaves, anc_cache, gray, batch)
                if valid_targets is None:
                    np.minimum(best, mn, out=best)
                else:
                    idx = np.asarray(list(valid_targets), dtype=np.int64)
                    best[idx] = np.minimum(best[idx], mn[idx])
            else:
                for pat, tlist in regions.items():
                    sub = []
                    for i, x in enumerate(pat):
                        if x is None:
                            sl = list(const_states[i])
                            ms = mixed_state(i)
                            if ms is not None:
                                sl.append(ms)
                            sub.append(sl)
                        else:
                            sub.append([const_states[i][x]])
                    mn = self._min_over_states(gt_flat, h, b_of_leaf, units, sub,
                                               n_leaves, anc_cache, gray, batch)
                    idx = np.asarray(tlist, dtype=np.int64)
                    best[idx] = np.minimum(best[idx], mn[idx])
 
        for v in range(S.n):
            if v != h and S.is_desc(v, h):
                best[v] = _INF
        return best

    # ----------------------------------------------------------------------
    def _cost_vector(self, gt_flat: FlatTree, h: int, b_of_leaf: Dict[int, int],
                     to_graft: Set[int], n_leaves: int) -> np.ndarray:
        """
        cost(sigma, t) for every t, as a numpy array indexed by species-tree node id.

        The gene-tree pass is O(n_G) Python; everything that depends on the target is
        emitted as a handful of marks and resolved with three cumulative sums:

            subtree sum   Omega(t) = sum over subtree(t)      -> interval in preorder
            root-path sum F(t)     = sum over ancestors of t  -> difference array
            region sums   D_mix(t)                            -> difference array

        so the former `for t in range(n)` assembly loop is now one vectorised expression.
        """
        S = self.S
        cs, cf, post = gt_flat.children_start, gt_flat.children_flat, gt_flat.postorder
        d = S.depth
        dh = d[h]
        n = S.n
        tin, tout = S.tin, S.tout

        cls: Dict[int, int] = {}
        cimg: Dict[int, int] = {}
        bimg: Dict[int, int] = {}

        const = 0
        m = 0
        d_pure = 0
        all_cnt = 0

        # sparse marks, resolved below with np.bincount
        om_i: List[int] = []; om_v: List[int] = []      # omega, at preorder positions
        xw_i: List[int] = []                            # w_u of mixed nodes
        sb_lo: List[int] = []; sb_hi: List[int] = []; sb_v: List[int] = []   # SUB regions
        pt_i: List[int] = []; pt_v: List[int] = []      # POINT regions

        lca = self._lca

        for u in post:
            s, e = cs[u], cs[u + 1]
            if s == e:
                if u in to_graft:
                    cls[u] = C
                    x = b_of_leaf[u]
                    cimg[u] = x
                    const += d[x] - dh
                    m += 1
                else:
                    cls[u] = B
                    v = b_of_leaf[u]
                    bimg[u] = v
                    const += d[v]
                    om_i.append(tin[v]); om_v.append(1)
                continue

            c1, c2 = cf[s], cf[s + 1]
            k1, k2 = cls[c1], cls[c2]

            if k1 == C and k2 == C:
                cls[u] = C
                x = lca(cimg[c1], cimg[c2])
                cimg[u] = x
                const -= d[x] - dh
                m -= 1
                if x == cimg[c1] or x == cimg[c2]:
                    d_pure += 1

            elif k1 == B and k2 == B:
                cls[u] = B
                v = lca(bimg[c1], bimg[c2])
                bimg[u] = v
                const -= d[v]
                om_i.append(tin[v]); om_v.append(-1)
                if v == bimg[c1] or v == bimg[c2]:
                    d_pure += 1

            else:
                cls[u] = X
                w = bimg[c2] if k1 == C else (bimg[c1] if k2 == C else lca(bimg[c1], bimg[c2]))
                bimg[u] = w
                xw_i.append(tin[w])

                a, sb, pt = self._mixed_dup_region(c1, c2, k1, k2, w, bimg)
                all_cnt += a
                for idx, val in sb:
                    sb_lo.append(tin[idx]); sb_hi.append(tout[idx] + 1); sb_v.append(val)
                for idx, val in pt:
                    pt_i.append(tin[idx]); pt_v.append(val)

        # ---- resolve, vectorised ---------------------------------------------
        tin_np, tout_np, depth_np = S.tin_np, S.tout_np, S.depth_np

        def _pre(idx, val=None):
            if not idx:
                return np.zeros(n, dtype=np.float64)
            return np.bincount(np.asarray(idx, dtype=np.int64),
                               weights=None if val is None else np.asarray(val, dtype=np.float64),
                               minlength=n)[:n]

        # Omega(t): subtree sum of the omega marks
        om = _pre(om_i, om_v)
        om_c = np.concatenate((np.zeros(1), np.cumsum(om)))
        Omega = om_c[tout_np + 1] - om_c[tin_np]

        # F(t) - c_root: identity F(t) - c(root) = sum_w xw[tin[w]] * d_S(lca_S(t, w)) = (xw @ L_S)[t]
        xw = _pre(xw_i)
        L_S = self._get_lca_depth_mat()
        if L_S is not None:
            F_minus_root = xw @ L_S
        else:
            xw_c = np.concatenate((np.zeros(1), np.cumsum(xw)))
            c_arr = xw_c[tout_np + 1] - xw_c[tin_np]                # per node
            c_root = c_arr[S.root]
            diff = (np.bincount(tin_np, weights=c_arr, minlength=n + 1)
                    - np.bincount(tout_np + 1, weights=c_arr, minlength=n + 1))
            F_minus_root = np.cumsum(diff[:n + 1])[:n][tin_np] - c_root

        # D_mix(t): SUB regions (difference array) + POINT marks
        if sb_lo:
            dsub = (np.bincount(np.asarray(sb_lo, dtype=np.int64),
                                weights=np.asarray(sb_v, dtype=np.float64), minlength=n + 1)
                    - np.bincount(np.asarray(sb_hi, dtype=np.int64),
                                  weights=np.asarray(sb_v, dtype=np.float64), minlength=n + 1))
            Dsub = np.cumsum(dsub[:n + 1])[:n][tin_np]
        else:
            Dsub = np.zeros(n)
        Dpt = _pre(pt_i, pt_v)[tin_np] if pt_i else np.zeros(n)

        dup_cost, loss_cost = self.dup_cost, self.loss_cost
        w_dup = dup_cost + 2 * loss_cost
        base = const - 2 * (n_leaves - 1)

        return (w_dup * (d_pure + all_cnt + Dsub + Dpt)
                + loss_cost * (base + m * (depth_np + 1) + Omega - F_minus_root))
    
    # ----------------------------------------------------------------------
    # EXACT GROUPING WITHOUT GIVING UP COLLAPSING
    # ----------------------------------------------------------------------
    # A unit may take three states: all-backbone, all-graft, or MIXED. Every mixed
    # assignment gives M(root(U)) = rho, so the rest of the tree cannot tell them apart
    # (unit locality); only the LOCAL cost inside the unit differs. So the enumeration
    # can carry ONE canonical split as the representative of "mixed" and add a per-target
    # correction
    #       corr_U[t] = local_min_U(mixed, t) - local_U(canonical split, t)
    # which restores exactness while keeping the collapsed units. The correction is a
    # 3-state DP over the unit's clade, fully vectorised over targets, because inside a
    # unit every image depth is one of
    #       backbone : d_S(x_v) + A(t)        A(t) = 1 iff t is an ancestor-or-self of h
    #       graft    : d_S(x_v) + D(t)+1-d(h) D(t) = d_S(t)
    #       rho      : R(t)                   R(t) = d_S(lca_S(t,h))
    # and every duplication indicator inside the unit is target-INDEPENDENT: the images
    # of a unit's nodes live in subtree(h), in its copy, or at rho, and rho is never
    # inside subtree(h), so the only way a node equals a child is by S-identity (classes
    # 0/0 and 1/1) or by having a rho child.

    def _target_scalars(self, h: int) -> Tuple[np.ndarray, ...]:
        """Precomputed target-offset vectors for donor clade `h`, cached per donor."""
        cache = self._scalar_cache
        if h in cache:
            return cache[h]
        S = self.S
        n = S.n
        tin, tout = S.tin_np, S.tout_np
        mark = np.zeros(n)
        mark[S.tin[h]] = 1.0
        c = np.concatenate((np.zeros(1), np.cumsum(mark)))
        A = c[tout + 1] - c[tin]                       # 1 iff h is inside subtree(t)
        diff = (np.bincount(tin, weights=A, minlength=n + 1)
                - np.bincount(tout + 1, weights=A, minlength=n + 1))
        R = np.cumsum(diff[:n + 1])[:n][tin] - 1.0     # d_S(lca_S(t, h))
        D = S.depth_np.astype(np.float64)
        base1 = D + (1.0 - S.depth[h])
        lc = self.loss_cost
        # Derived vectors used directly by _mixed_correction (scaled by loss_cost once per donor)
        lc_sum_ab = lc * (A + base1 - 2.0 * R - 2.0)   # (0,1)/(1,0) mixed merge
        lc_min_ab = lc * (np.minimum(A, base1) - R)    # (0/1, 2) and (2, 0/1) mixed merge
        lc_a_r = lc * (A - R)
        lc_b1_r = lc * (base1 - R)
        cache[h] = (lc_sum_ab, lc_min_ab, lc_a_r, lc_b1_r)
        return cache[h]

    def _mixed_correction(self, gt_flat: FlatTree, h: int, unit: Sequence[int],
                          b_of_leaf: Dict[int, int],
                          canonical_graft: Set[int]) -> Optional[np.ndarray]:
        """
        corr[t] = local_min(mixed, t) - local(canonical split, t), as a vector.

        Algebraic collapse of the 3-state DP (exact identity, ~7x faster than 3x3 array DP):
          * Inside any pure-backbone (k=0) or pure-graft (k=1) subtree, every node's depth
            shares the same target offset (A(t) or D(t)+1-d(h)), which cancels on every edge.
            Hence best[v][0] == best[v][1] is a target-independent SCALAR `pure[v]`.
          * Transitions into mixed (m=2) simplify to 4 closed-form cases:
              (0,1)/(1,0): p1 + p2 + lc*(dx1 + dx2 + A + base1 - 2R - 2)  [symmetric]
              (0/1, 2):    p1 + best2[c2] + dc + lc*(dx1 + min(A, base1) - R)
              (2, 0/1):    p2 + best2[c1] + dc + lc*(dx2 + min(A, base1) - R)
              (2, 2):      best2[c1] + best2[c2] + dc                     [0 losses]
        Returns None for a unit that cannot be split.
        """
        if len(unit) < 2:
            return None
        S = self.S
        cs, cf = gt_flat.children_start, gt_flat.children_flat
        dS = S.depth
        lc_sum_ab, lc_min_ab, lc_a_r, lc_b1_r = self._target_scalars(h)
        lca = self._lca
        dc, lc = self.dup_cost, self.loss_cost

        root, order = unit_clade(gt_flat, unit)

        x: Dict[int, int] = {}
        pure: Dict[int, float] = {}
        best2: Dict[int, Optional[np.ndarray]] = {}
        f_cls: Dict[int, int] = {}
        f_val: Dict[int, Any] = {}

        for v in order:
            a, b = cs[v], cs[v + 1]
            if a == b:
                x[v] = b_of_leaf[v]
                pure[v] = 0.0
                best2[v] = None
                f_cls[v] = 1 if v in canonical_graft else 0
                f_val[v] = 0.0
                continue
            c1, c2 = cf[a], cf[a + 1]
            x1, x2 = x[c1], x[c2]
            xv = lca(x1, x2)
            x[v] = xv
            dx1, dx2, dxv = dS[x1], dS[x2], dS[xv]
            same = 1 if (xv == x1 or xv == x2) else 0
            p1, p2 = pure[c1], pure[c2]
            pure_step = dc * same + lc * (dx1 + dx2 - 2 * dxv - 2 + 2 * same)
            pure[v] = p1 + p2 + pure_step

            # Optimal mixed state (m = 2)
            cur = (p1 + p2 + lc * (dx1 + dx2)) + lc_sum_ab
            b2_1, b2_2 = best2[c1], best2[c2]
            if b2_2 is not None:
                np.minimum(cur, (p1 + dc + lc * dx1) + b2_2 + lc_min_ab, out=cur)
            if b2_1 is not None:
                np.minimum(cur, (p2 + dc + lc * dx2) + b2_1 + lc_min_ab, out=cur)
            if b2_1 is not None and b2_2 is not None:
                np.minimum(cur, b2_1 + b2_2 + dc, out=cur)
            best2[v] = cur

            # Canonical split cost
            ka, kb = f_cls[c1], f_cls[c2]
            va, vb = f_val[c1], f_val[c2]
            if ka == kb and ka < 2:
                f_cls[v] = ka
                f_val[v] = va + vb + pure_step
            else:
                f_cls[v] = 2
                if ka < 2 and kb < 2:
                    f_val[v] = (va + vb + lc * (dx1 + dx2)) + lc_sum_ab
                elif ka == 2 and kb == 2:
                    f_val[v] = va + vb + dc
                elif ka == 2:
                    f_val[v] = (vb + dc + lc * dx2) + va + (lc_a_r if kb == 0 else lc_b1_r)
                else:
                    f_val[v] = (va + dc + lc * dx1) + vb + (lc_a_r if ka == 0 else lc_b1_r)

        assert f_cls[root] == 2, "the canonical split must leave the unit root mixed"
        return best2[root] - f_val[root]

    # ----------------------------------------------------------------------
    # INCREMENTAL (GRAY-CODE) + BATCHED EVALUATION
    # ----------------------------------------------------------------------
    # The per-sigma work splits in two halves that are attacked independently:
    #   * the O(n_G) gene-tree classification pass  -> Gray code: consecutive sigmas
    #     differ in ONE unit, so only that unit's ancestors can change class or image;
    #     the accumulators are additive, so their contributions are simply subtracted
    #     and re-added, and the walk stops at the first dominating ancestor that keeps
    #     its class AND image.
    #   * the O(N) resolve                          -> batching: the marks for several
    #     sigmas are stacked into one (B, N) matrix and the cumulative sums run along
    #     axis 1, so B resolves cost a handful of NumPy calls instead of 4B.

    def _node_record(self, cls_u: int, img_u: int, c1: Optional[int], c2: Optional[int],
                     cls_arr: List[int], img_arr: List[int], d: Sequence[int], dh: int,
                     tin: Sequence[int], tout: Sequence[int]) -> Tuple:
        """The additive contribution of ONE gene-tree node, as an undoable record."""
        const = m = dpure = allc = 0
        om = []; xw = []; sb = []; pt = []
        if c1 is None:                                   # leaf
            if cls_u == C:
                const += d[img_u] - dh
                m += 1
            else:
                const += d[img_u]
                om.append((tin[img_u], 1))
        elif cls_u == C:
            const -= d[img_u] - dh
            m -= 1
            if img_u == img_arr[c1] or img_u == img_arr[c2]:
                dpure += 1
        elif cls_u == B:
            const -= d[img_u]
            om.append((tin[img_u], -1))
            if img_u == img_arr[c1] or img_u == img_arr[c2]:
                dpure += 1
        else:                                            # mixed
            xw.append(tin[img_u])
            a, sbr, ptr = self._mixed_dup_region(c1, c2, cls_arr[c1], cls_arr[c2],
                                                 img_u, img_arr)
            allc += a
            for idx, val in sbr:
                sb.append((tin[idx], tout[idx] + 1, val))
            for idx, val in ptr:
                pt.append((tin[idx], val))
        return (const, m, dpure, allc, om, xw, sb, pt)

    def _apply(self, st: Dict[str, Any], rec: Tuple, sign: int) -> None:
        st['const'] += sign * rec[0]
        st['m'] += sign * rec[1]
        st['dpure'] += sign * rec[2]
        st['allc'] += sign * rec[3]
        om, xw, sb, pt = st['om'], st['xw'], st['dsub'], st['pt']
        for i, v in rec[4]:
            om[i] += sign * v
        for i in rec[5]:
            xw[i] += sign
        for lo, hi, v in rec[6]:
            sb[lo] += sign * v
            sb[hi] -= sign * v
        for i, v in rec[7]:
            pt[i] += sign * v

    def _init_state(self, gt_flat: FlatTree, h: int, b_of_leaf: Dict[int, int],
                    to_graft: Set[int]) -> Dict[str, Any]:
        """Full classification pass; returns the mutable incremental state."""
        S = self.S
        cs, cf, post = gt_flat.children_start, gt_flat.children_flat, gt_flat.postorder
        d, dh, tin, tout = S.depth, S.depth[h], S.tin, S.tout
        n = S.n
        nn = gt_flat.num_nodes

        st = {'const': 0, 'm': 0, 'dpure': 0, 'allc': 0,
              'om': np.zeros(n), 'xw': np.zeros(n),
              'dsub': np.zeros(n + 1), 'pt': np.zeros(n),
              'cls': [0] * nn, 'img': [0] * nn, 'rec': [None] * nn}
        cls_arr, img_arr = st['cls'], st['img']
        lca = self._lca

        for u in post:
            a, b = cs[u], cs[u + 1]
            if a == b:
                cls_arr[u] = C if u in to_graft else B
                img_arr[u] = b_of_leaf[u]
                rec = self._node_record(cls_arr[u], img_arr[u], None, None,
                                        cls_arr, img_arr, d, dh, tin, tout)
            else:
                c1, c2 = cf[a], cf[a + 1]
                k1, k2 = cls_arr[c1], cls_arr[c2]
                if k1 == C and k2 == C:
                    cls_arr[u] = C; img_arr[u] = lca(img_arr[c1], img_arr[c2])
                elif k1 == B and k2 == B:
                    cls_arr[u] = B; img_arr[u] = lca(img_arr[c1], img_arr[c2])
                else:
                    cls_arr[u] = X
                    img_arr[u] = img_arr[c2] if k1 == C else (img_arr[c1] if k2 == C else lca(img_arr[c1], img_arr[c2]))
                rec = self._node_record(cls_arr[u], img_arr[u], c1, c2,
                                        cls_arr, img_arr, d, dh, tin, tout)
            st['rec'][u] = rec
            self._apply(st, rec, +1)
        return st

    def _flip(self, st: Dict[str, Any], gt_flat: FlatTree, h: int,
              b_of_leaf: Dict[int, int], unit: Sequence[int], anc: Sequence[int],
              chain_start: int, graft_sub: Set[int]) -> None:
        """Re-assign one unit to an arbitrary subset `graft_sub` of its leaves,
        updating the accumulators in place."""
        S = self.S
        cs, cf = gt_flat.children_start, gt_flat.children_flat
        d, dh, tin, tout = S.depth, S.depth[h], S.tin, S.tout
        cls_arr, img_arr, recs = st['cls'], st['img'], st['rec']
        lca = self._lca

        for leaf in unit:
            new_cls = C if leaf in graft_sub else B
            if cls_arr[leaf] == new_cls:
                continue
            self._apply(st, recs[leaf], -1)
            cls_arr[leaf] = new_cls
            img_arr[leaf] = b_of_leaf[leaf]
            recs[leaf] = self._node_record(cls_arr[leaf], img_arr[leaf], None, None,
                                           cls_arr, img_arr, d, dh, tin, tout)
            self._apply(st, recs[leaf], +1)

        for i, u in enumerate(anc):
            a = cs[u]
            c1, c2 = cf[a], cf[a + 1]
            k1, k2 = cls_arr[c1], cls_arr[c2]
            if k1 == C and k2 == C:
                nk = C; ni = lca(img_arr[c1], img_arr[c2])
            elif k1 == B and k2 == B:
                nk = B; ni = lca(img_arr[c1], img_arr[c2])
            else:
                nk = X
                ni = img_arr[c2] if k1 == C else (img_arr[c1] if k2 == C else lca(img_arr[c1], img_arr[c2]))

            old_k, old_i = cls_arr[u], img_arr[u]
            self._apply(st, recs[u], -1)
            cls_arr[u] = nk; img_arr[u] = ni
            recs[u] = self._node_record(nk, ni, c1, c2, cls_arr, img_arr,
                                        d, dh, tin, tout)
            self._apply(st, recs[u], +1)

            if nk == old_k and ni == old_i and i >= chain_start:
                break                     # nothing above this node can change

    def _get_lca_depth_mat(self) -> Optional[np.ndarray]:
        """L_S[tin[w], t] = d_S(lca_S(t, w)) for n <= 512; None for very large trees."""
        if self._lca_depth_mat is not None:
            return self._lca_depth_mat
        S = self.S
        n = S.n
        if n > 512:
            return None
        L = np.empty((n, n), dtype=np.float64)
        lca = self._lca
        d = S.depth
        tin = S.tin
        for w in range(n):
            tw = tin[w]
            row = L[tw]
            for t in range(n):
                row[t] = d[lca(t, w)]
        self._lca_depth_mat = L
        return L

    def _ensure_buffers(self, batch, want_corr):
        # One spare row: the Gray-code path writes the initial assignment before the
        # loop, so a full batch can be reached one write before the flush test runs.
        batch = batch + 1
        n = self.S.n
        buf = getattr(self, '_buf', None)
        if buf is None or buf['rows'] < batch or buf['n'] != n or (want_corr and buf['corr'] is None):
            om_c = np.empty((batch, n + 1))
            om_c[:, 0] = 0.0
            self._buf = buf = {
                'rows': batch, 'n': n,
                'om': np.empty((batch, n)), 'xw': np.empty((batch, n)),
                'ds': np.empty((batch, n + 1)), 'pt': np.empty((batch, n)),
                'om_c': om_c,
                'base': np.empty(batch), 'mm': np.empty(batch), 'dp': np.empty(batch),
                'corr': np.empty((batch, n)) if want_corr else None,
            }
        elif want_corr and buf['corr'] is None:
            buf['corr'] = np.empty((batch, n))
        return buf

    def _snapshot_into(self, st, n_leaves, corr, k):
        """Write one assignment's marks into row k of the preallocated batch buffers.
        Copying into a standing array avoids the four fresh allocations per assignment
        that _snapshot used to make, and lets _resolve_batch skip np.stack entirely."""
        n = self.S.n
        buf = self._buf
        buf['om'][k] = st['om']
        buf['xw'][k] = st['xw']
        buf['ds'][k] = st['dsub'][:n + 1]
        buf['pt'][k] = st['pt']
        buf['base'][k] = st['const'] - 2 * (n_leaves - 1)
        buf['mm'][k] = st['m']
        buf['dp'][k] = st['dpure'] + st['allc']
        if corr is not None:
            buf['corr'][k] = corr

    def _resolve_batch(self, count: int, want_corr: bool):
        """Resolve `count` stacked mark-sets at once from the preallocated buffers;
        returns a (count, N) cost matrix."""
        S = self.S
        n = S.n
        tin, tout, depth = S.tin_np, S.tout_np, S.depth_np
        buf = self._buf
        om = buf['om'][:count]; xw = buf['xw'][:count]
        ds = buf['ds'][:count]; pt = buf['pt'][:count]
        base = buf['base'][:count, None]
        mm = buf['mm'][:count, None]
        dp = buf['dp'][:count, None]

        om_c = buf['om_c'][:count]
        np.cumsum(om, axis=1, out=om_c[:, 1:])
        Omega = om_c[:, tout + 1] - om_c[:, tin]

        # Identity: F(t) - c(root) = sum_w xw[tin[w]] * d_S(lca_S(t, w)) = (xw @ L_S)[t].
        # Replaces the slow per-element np.add.at scatter with one BLAS matmul (~1.7x faster).
        L_S = self._get_lca_depth_mat()
        if L_S is not None:
            F_minus_root = xw @ L_S
        else:
            zc = np.zeros((count, 1))
            xw_c = np.concatenate((zc, np.cumsum(xw, axis=1)), axis=1)
            c_arr = xw_c[:, tout + 1] - xw_c[:, tin]
            c_root = c_arr[:, S.root][:, None]
            diff = np.zeros((count, n + 1))
            diff[:, tin] += c_arr
            np.add.at(diff, (slice(None), tout + 1), -c_arr)
            F_minus_root = np.cumsum(diff, axis=1)[:, :n][:, tin] - c_root

        Dsub = np.cumsum(ds[:, :n], axis=1)[:, tin]
        Dpt = pt[:, tin]

        w_dup = self.dup_cost + 2 * self.loss_cost
        out = (w_dup * (dp + Dsub + Dpt)
               + self.loss_cost * (base + mm * (depth + 1) + Omega - F_minus_root))
        if want_corr:
            out = out + buf['corr'][:count]
        return out

    def _min_over_states(self, gt_flat: FlatTree, h: int, b_of_leaf: Dict[int, int],
                         units: Sequence[Sequence[int]], unit_states: Sequence[Sequence[Tuple]],
                         n_leaves: int,
                         anc_cache: Sequence[Tuple[Sequence[int], int]],
                         gray: bool = True, batch: int = 64) -> np.ndarray:
        """
        Elementwise minimum over every combination of per-unit STATES.

        unit_states[i] is a list of (graft_subset, correction_or_None) for unit i. With
        two states per unit this is the classic all-backbone / all-graft enumeration;
        with a third it also covers "mixed", represented by a canonical split plus its
        correction vector, which is exact by unit locality.
        """
        if not gray:
            return self._min_over_states_product(gt_flat, h, b_of_leaf,
                                                 unit_states, n_leaves, batch)
        cur = [0] * len(unit_states)
        subs = [unit_states[i][0][0] for i in range(len(unit_states))]
        corrs = [unit_states[i][0][1] for i in range(len(unit_states))]

        init = set().union(*subs) if subs else set()
        # Reuse the incremental state across pinning regions: _init_state is an O(n_G)
        # classification pass, and with many regions it was being re-paid per region.
        # Flipping every unit to this region's state-0 costs O(ancestors) per unit, and
        # the state is exact either way (the flip machinery is the same one the Gray
        # code uses).
        st = getattr(self, '_carry_state', None)
        if st is not None and st.get('_gt') is gt_flat and st.get('_h') == h:
            for i, u in enumerate(units):
                anc, chain = anc_cache[i]
                self._flip(st, gt_flat, h, b_of_leaf, u, anc, chain, subs[i])
        else:
            st = self._init_state(gt_flat, h, b_of_leaf, init)
            st['_gt'], st['_h'] = gt_flat, h
            self._carry_state = st

        any_corr = any(c is not None for sl in unit_states for _, c in sl)
        run = np.zeros(self.S.n) if any_corr else None
        if run is not None:
            for c in corrs:
                if c is not None:
                    run += c

        want_corr = run is not None
        self._ensure_buffers(batch, want_corr)
        best = None
        k = 0
        self._snapshot_into(st, n_leaves, run, k); k += 1

        def flush():
            nonlocal best, k
            if not k:
                return
            mn = self._resolve_batch(k, want_corr).min(axis=0)
            best = mn if best is None else np.minimum(best, mn)
            k = 0

        radices = [len(sl) for sl in unit_states]
        for gi, choice in _mixed_radix_gray(radices):
            new_sub, new_corr = unit_states[gi][choice]
            anc, chain = anc_cache[gi]
            self._flip(st, gt_flat, h, b_of_leaf, units[gi], anc, chain, new_sub)
            if run is not None:
                if corrs[gi] is not None:
                    run -= corrs[gi]
                if new_corr is not None:
                    run += new_corr
            subs[gi], corrs[gi], cur[gi] = new_sub, new_corr, choice
            self._snapshot_into(st, n_leaves, run, k); k += 1
            if k >= batch:
                flush()
        flush()
        return best
    
    def _min_over_states_product(self, gt_flat: FlatTree, h: int,
                                 b_of_leaf: Dict[int, int],
                                 unit_states: Sequence[Sequence[Tuple]],
                                 n_leaves: int, batch: int = 64) -> np.ndarray:
        """Reference enumeration: rebuild the state from scratch for every combination.
        Same numbers as the incremental path; kept as an oracle and for --optim without
        the Gray-code bit."""
        any_corr = any(c is not None for sl in unit_states for _, c in sl)
        self._ensure_buffers(batch, any_corr)
        best = None
        k = 0

        def flush():
            nonlocal best, k
            if not k:
                return
            mn = self._resolve_batch(k, any_corr).min(axis=0)
            best = mn if best is None else np.minimum(best, mn)
            k = 0

        for combo in itertools.product(*[range(len(sl)) for sl in unit_states]):
            to_graft = set()
            run = np.zeros(self.S.n) if any_corr else None
            for i, choice in enumerate(combo):     # `k` is the batch row counter
                sub, corr = unit_states[i][choice]
                to_graft |= sub
                if corr is not None:
                    run += corr
            st = self._init_state(gt_flat, h, b_of_leaf, to_graft)
            self._snapshot_into(st, n_leaves, run, k); k += 1
            if k >= batch:
                flush()
        flush()
        return best

    # ----------------------------------------------------------------------
    def _mixed_dup_region(self, c1: int, c2: int, k1: int, k2: int, w: int,
                          bimg: Union[Dict[int, int], List[int]]
                          ) -> Tuple[int, Tuple, Tuple]:
        """
        The set of targets for which the MIXED node u is a duplication, as
        (all_count, [(node, delta_SUB)], [(node, delta_POINT)]).

        Writing ID_t(x) for the identity of x's image in T(h,t), and using the Lemma
        (everything in the graft collapses to r):

          ID_t(u) = r                      if w is a descendant-or-self of t
                  = lca_S(t, w)            otherwise

        Case {C, X}:  the graft-side child's image already lies at or above r, so
                      lca_T(C, M(x)) = M(x): u is ALWAYS a duplication.
        Case {X, X}:  with w = lca(w1, w2), for t at-or-above w both children are r; for
                      t strictly below w one child's image is exactly w (S is binary, so
                      t misses at least one of the two child-subtrees); for t elsewhere
                      all three images coincide. ALWAYS a duplication.
        Case {C, B}:  here w equals the pure-B child's image v, so ID(u) = ('S', w) iff
                      t is strictly inside subtree(w) -> region SUB(w) \\ {w}.
        Case {X, B}:  partition the targets into
                        (a) ancestors-or-self of w        -> both are r, duplication
                        (c) outside subtree(w), not an ancestor
                                                          -> all lca's coincide, duplication
                        (b) strictly inside subtree(w)    -> duplication iff the mixed
                            child's image is w itself, or the pure-B child's image is w,
                            or t sits in the child-subtree of w that does NOT contain w_x
                      i.e. ALL - SUB(w) + POINT(w), plus the qualifying part of (b).
        Note lca_S(t, w) is always an ancestor-or-self of w, so a pure-B child whose
        image is strictly below w can never match: that is why only v == w matters.

        `bimg` need only be defined for the B- and X-class children; a pure-C child's
        image can never equal ID(u), which is r or a backbone node.
        """
        S = self.S
        if k1 == C and k2 == C:
            raise AssertionError("a node with two pure-C children is pure-C")

        # {C, X} and {X, X}: always a duplication
        if (k1 == C and k2 == X) or (k2 == C and k1 == X) or (k1 == X and k2 == X):
            return 1, (), ()

        # {C, B}: w == the B child's image
        if (k1 == C and k2 == B) or (k2 == C and k1 == B):
            return 0, ((w, 1),), ((w, -1),)

        # {X, B}
        x_child = c1 if k1 == X else c2
        b_child = c2 if k1 == X else c1
        w_x = bimg[x_child]
        v = bimg[b_child]

        all_cnt = 1
        sb = [(w, -1)]
        pt = [(w, 1)]
        if v == w or w_x == w:
            sb.append((w, 1))
            pt.append((w, -1))
        else:
            other = S.other_child(w, S.child_toward(w, w_x))
            sb.append((other, 1))
        return all_cnt, tuple(sb), tuple(pt)

    # ----------------------------------------------------------------------
    def _lca_factory(self) -> Callable[[int, int], int]:
        """Build the LCA closure. Called once, from __init__; every consumer uses
        self._lca so that no function object is allocated on the hot path."""
        S = self.S
        tin, tout, parent, depth = S.tin, S.tout, S.parent, S.depth

        def lca(a: int, b: int) -> int:
            if a == b:
                return a
            if tin[a] <= tin[b] <= tout[a]:
                return a
            if tin[b] <= tin[a] <= tout[b]:
                return b
            x = a
            while not (tin[x] <= tin[b] <= tout[x]):
                x = parent[x]
            return x
        return lca

    # ----------------------------------------------------------------------
    @staticmethod
    def _clade_leaves(st_flat: FlatTree, h: int) -> List[int]:
        cs, cf = st_flat.children_start, st_flat.children_flat
        out, stack = [], [h]
        while stack:
            v = stack.pop()
            s, e = cs[v], cs[v + 1]
            if s == e:
                out.append(v)
            else:
                stack.extend(cf[s:e])
        return out

# One SpeciesIndex/TargetSweep per worker process: both are derived from st_flat alone,
# so rebuilding them locally is cheaper than shipping them with every task (and keeps
# TargetSweep's per-donor scalar cache process-local).
#
# The slot is keyed on the species-tree OBJECT, and holds a reference to it. A process
# can run several tasks in sequence (split / serial beam, mixed), and two different
# species trees may have the same node count - keying on the count reused the previous
# tree's index, which either crashed (inf / absent species) or scored against the wrong
# tree. Holding the reference is what makes the identity test safe: the object cannot be
# freed and its address reused while it is cached (the id() pitfall).
_SWEEP_ENGINE = {}   # single-slot cache: {'eng': TargetSweep, 'st': FlatTree}

def sweep_engine(st_flat: FlatTree, dup_cost: int, loss_cost: int) -> TargetSweep:
    eng = _SWEEP_ENGINE.get('eng')
    if (eng is None or _SWEEP_ENGINE.get('st') is not st_flat
            or eng.dup_cost != dup_cost or eng.loss_cost != loss_cost):
        eng = TargetSweep(SpeciesIndex(st_flat), dup_cost, loss_cost)
        _SWEEP_ENGINE.update(eng=eng, st=st_flat)
    return eng


# --------------------------------------------------------------------------
# UNIFIED MULTI-GRAFT TARGET-SWEPT DYNAMIC PROGRAMMING (Engine `mswdp`, v2.8)
# --------------------------------------------------------------------------

def decompose_target_blocks(
    S: SpeciesIndex,
    candidate_tuples: Sequence[Tuple[int, ...]],
) -> List[Tuple[Tuple[int, ...], List[int], 'np.ndarray']]:
    """
    Partition candidate target tuples (each a tuple of m >= 1 pairwise-incomparable
    node IDs in S) into maximal disjoint copy-blocks (R_1, ..., R_m).

    By Theorem 4.6 (Forest block decomposition), for any m >= 2 the coordinatewise
    ancestry order on sorted multi-target tuples of a pure-lineage MUL-tree search is
    always a forest (no subtree isomorphism required). For m = 1, all single targets
    form one block rooted at S.root.

    Returns a list of (roots_tuple, orig_indices, targets_mat[K, m]) where each
    block's targets_mat rows are sorted by Euler preorder tin.
    """
    by_m: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {}
    tin, tout = S.tin, S.tout
    for orig_idx, tup in enumerate(candidate_tuples):
        sorted_tup = tuple(sorted(tup, key=lambda v: tin[v]))
        by_m.setdefault(len(sorted_tup), []).append((orig_idx, sorted_tup))

    blocks: List[Tuple[Tuple[int, ...], List[int], np.ndarray]] = []

    def is_desc(a: int, b: int) -> bool:
        return tin[b] <= tin[a] <= tout[b]

    for m, items in sorted(by_m.items()):
        if m == 1:
            # All single-target placements share the single block rooted at S.root.
            idxs = [it[0] for it in items]
            tmat = np.array([it[1] for it in items], dtype=np.int64)
            blocks.append(((S.root,), idxs, tmat))
            continue

        # Sort by decreasing subtree size of coordinate 0 so maximal roots arrive first.
        items_sorted = sorted(items, key=lambda it: -(tout[it[1][0]] - tin[it[1][0]]))
        block_roots: List[Tuple[int, ...]] = []
        block_idxs: List[List[int]] = []
        block_tups: List[List[Tuple[int, ...]]] = []

        for orig_idx, tup in items_sorted:
            placed = False
            for bi, roots in enumerate(block_roots):
                if all(is_desc(tup[k], roots[k]) for k in range(m)):
                    block_idxs[bi].append(orig_idx)
                    block_tups[bi].append(tup)
                    placed = True
                    break
            if not placed:
                block_roots.append(tup)
                block_idxs.append([orig_idx])
                block_tups.append([tup])

        for roots, idxs, tups in zip(block_roots, block_idxs, block_tups):
            blocks.append((roots, idxs, np.array(tups, dtype=np.int64)))

    return blocks


class MultiTargetSweepDP:
    """
    Exact polynomial-time Multi-Graft Target-Swept Dynamic Programming (Theorems 4.6-4.8,
    Proposition 4.9).

    Scores a gene tree G against all K candidate placements T_q = (t_{q,1}, ..., t_{q,m})
    in a disjoint copy-block B = (B_1, ..., B_m) simultaneously, for BOTH single-target
    (m = 1, c = 2) and multi-target (m >= 2, c = m + 1 >= 3) candidates without building
    MUL-trees, collapsing groups, or enumerating (2c - 1)^g allele assignments.

    Canonical abstract states per gene-tree node:
      ('B', w)    : Backbone node w in V(S)
      ('C', k, y) : Pure graft copy k in {1..m} of donor node y in H
      ('X', k, w) : GraftMix(k, w) with invariant w <= R_k (else collapsed to 'B')
    """

    def __init__(self, S: SpeciesIndex, dup_cost: int, loss_cost: int):
        self.S = S
        self.dup_cost = dup_cost
        self.loss_cost = loss_cost
        self.dc = float(dup_cost)
        self.lc = float(loss_cost)
        self.w_dup = self.dc + 2.0 * self.lc
        self._lca = self._make_lca()
        self._block_cache: Dict[Tuple, Dict[str, Any]] = {}
        # Precompute L_S[w, t] = d_S(lca_S(w, t)) once per species tree up to N = 1024.
        n = S.n
        if n <= 1024:
            L = np.empty((n, n), dtype=np.float64)
            dS = S.depth
            lca = self._lca
            for w in range(n):
                row = L[w]
                for t in range(n):
                    row[t] = dS[lca(w, t)]
            self.L_S: Optional[np.ndarray] = L
        else:
            self.L_S = None

    def _make_lca(self) -> Callable[[int, int], int]:
        S = self.S
        tin, tout, parent = S.tin, S.tout, S.parent

        def lca(a: int, b: int) -> int:
            if a == b:
                return a
            if tin[a] <= tin[b] <= tout[a]:
                return a
            if tin[b] <= tin[a] <= tout[b]:
                return b
            x = a
            while not (tin[x] <= tin[b] <= tout[x]):
                x = parent[x]
            return x
        return lca

    def _is_desc(self, a: int, b: int) -> bool:
        S = self.S
        return S.tin[b] <= S.tin[a] <= S.tout[b]

    def get_block(self, roots: Tuple[int, ...], targets_mat: 'np.ndarray') -> Dict[str, Any]:
        """Return (and cache) precomputed vectorized arrays for a disjoint copy-block."""
        key = (roots, targets_mat.shape, targets_mat.tobytes())
        blk = self._block_cache.get(key)
        if blk is not None:
            return blk

        S = self.S
        K, m = targets_mat.shape
        t_tin = S.tin_np[targets_mat]                          # (K, m)
        t_tout = S.tout_np[targets_mat]                        # (K, m)
        t_depth = S.depth_np[targets_mat].astype(np.float64)   # (K, m)
        tin_col = S.tin_np[:, None, None]                      # (N, 1, 1)
        shifted = ((t_tin[None, :, :] <= tin_col) & (tin_col <= t_tout[None, :, :])).any(axis=2)
        bb_depth = S.depth_np[:, None].astype(np.float64) + shifted.astype(np.float64)  # (N, K)

        blk = {
            'm': m,
            'K': K,
            'roots': roots,
            'targets': targets_mat,
            't_tin': t_tin,
            't_tout': t_tout,
            't_depth': t_depth,
            'bb_depth': bb_depth,
            'x_depth_cache': {},
            'bx_cache': {},
            'zeros': np.zeros(K, dtype=np.float64),
        }
        self._block_cache[key] = blk
        return blk

    def _x_depth(self, blk: Dict[str, Any], k: int, w: int) -> 'np.ndarray':
        cache = blk['x_depth_cache']
        key = (k, w)
        res = cache.get(key)
        if res is None:
            tk = blk['targets'][:, k - 1]
            if self.L_S is not None:
                res = self.L_S[w, tk]
            else:
                dS = self.S.depth
                lca = self._lca
                res = np.array([dS[lca(int(t), w)] for t in tk], dtype=np.float64)
            cache[key] = res
        return res

    def _state_depth(self, blk: Dict[str, Any], h: int, st: Tuple) -> 'np.ndarray':
        kind = st[0]
        if kind == 'B':
            return blk['bb_depth'][st[1]]
        if kind == 'C':
            return blk['t_depth'][:, st[1] - 1] + (1.0 + self.S.depth[st[2]] - self.S.depth[h])
        return self._x_depth(blk, st[1], st[2])

    def _combine_states(self, blk: Dict[str, Any], s1: Tuple, s2: Tuple) -> Tuple[Tuple, Any]:
        """Returns (combined_state, dup) where dup is either a Python float (0.0/1.0,
        avoiding length-K array allocation) or a length-K float64 ndarray."""
        S = self.S
        roots = blk['roots']
        lca = self._lca
        k1, k2 = s1[0], s2[0]
        if k1 > k2:
            s1, s2 = s2, s1
            k1, k2 = k2, k1

        if k1 == 'B' and k2 == 'B':
            w1, w2 = s1[1], s2[1]
            w = lca(w1, w2)
            return ('B', w), (1.0 if (w == w1 or w == w2) else 0.0)

        if k1 == 'C' and k2 == 'C':
            i, y1 = s1[1], s1[2]
            j, y2 = s2[1], s2[2]
            if i == j:
                y = lca(y1, y2)
                return ('C', i, y), (1.0 if (y == y1 or y == y2) else 0.0)
            return ('B', lca(roots[i - 1], roots[j - 1])), 0.0

        if k1 == 'B' and k2 == 'C':
            w1, k = s1[1], s2[1]
            Rk = roots[k - 1]
            if self._is_desc(w1, Rk):
                tk_tin = blk['t_tin'][:, k - 1]
                dup = ((S.tin[w1] < tk_tin) & (tk_tin <= S.tout[w1])).astype(np.float64)
                return ('X', k, w1), dup
            z = lca(Rk, w1)
            return ('B', z), (1.0 if z == w1 else 0.0)

        if k1 == 'C' and k2 == 'X':
            i = s1[1]
            j = s2[1]
            if i == j:
                return s2, 1.0
            return ('B', lca(roots[i - 1], roots[j - 1])), 0.0

        if k1 == 'B' and k2 == 'X':
            w1 = s1[1]
            k, w2 = s2[1], s2[2]
            Rk = roots[k - 1]
            if self._is_desc(w1, Rk):
                w = lca(w1, w2)
                if w1 == w or w2 == w:
                    dup: Any = 1.0
                else:
                    tk_tin = blk['t_tin'][:, k - 1]
                    in_strict_w = (S.tin[w] < tk_tin) & (tk_tin <= S.tout[w])
                    c_w2 = S.child_toward(w, w2)
                    in_cw2 = (S.tin[c_w2] <= tk_tin) & (tk_tin <= S.tout[c_w2])
                    dup = (~(in_strict_w & in_cw2)).astype(np.float64)
                return ('X', k, w), dup
            z = lca(w1, Rk)
            return ('B', z), (1.0 if w1 == z else 0.0)

        # X + X
        i, w1 = s1[1], s1[2]
        j, w2 = s2[1], s2[2]
        if i == j:
            return ('X', i, lca(w1, w2)), 1.0
        return ('B', lca(roots[i - 1], roots[j - 1])), 0.0

    def _step_for_pair(
        self,
        blk: Dict[str, Any],
        h: int,
        s1: Tuple,
        s2: Tuple,
        pcache: Dict[Tuple, Tuple[Tuple, 'np.ndarray']],
        collapse_h: bool,
    ) -> Tuple[Tuple, 'np.ndarray']:
        """Look up or compute (combined_state, step_vec) for (s1, s2).
        Donor-invariant B/X transitions (collapse_h=False and neither state is 'C')
        are shared across ALL donors in blk['bx_cache']."""
        use_bx = (not collapse_h) and (s1[0] != 'C') and (s2[0] != 'C')
        if use_bx:
            bx_cache = blk['bx_cache']
            pkey = (s1, s2) if s1 <= s2 else (s2, s1)
            cached = bx_cache.get(pkey)
            if cached is not None:
                return cached
            sp, dup = self._combine_states(blk, s1, s2)
            d1 = self._state_depth(blk, h, s1)
            d2 = self._state_depth(blk, h, s2)
            dp = self._state_depth(blk, h, sp)
            step = (self.w_dup * dup - 2.0 * self.lc) + self.lc * (d1 + d2 - 2.0 * dp)
            res = (sp, step)
            bx_cache[pkey] = res
            return res

        pkey = (collapse_h, s1, s2) if s1 <= s2 else (collapse_h, s2, s1)
        cached = pcache.get(pkey)
        if cached is not None:
            return cached
        sp, dup = self._combine_states(blk, s1, s2)
        if collapse_h and sp[0] == 'X' and self._is_desc(sp[2], h):
            Rk = blk['roots'][sp[1] - 1]
            sp = ('X', sp[1], h) if self._is_desc(h, Rk) else ('B', self._lca(Rk, h))
        d1 = self._state_depth(blk, h, s1)
        d2 = self._state_depth(blk, h, s2)
        dp = self._state_depth(blk, h, sp)
        step = (self.w_dup * dup - 2.0 * self.lc) + self.lc * (d1 + d2 - 2.0 * dp)
        res = (sp, step)
        pcache[pkey] = res
        return res

    def _combine_tables(
        self,
        blk: Dict[str, Any],
        h: int,
        t1: Dict[Tuple, 'np.ndarray'],
        t2: Dict[Tuple, 'np.ndarray'],
        pcache: Dict[Tuple, Tuple[Tuple, 'np.ndarray']],
        collapse_h: bool = False,
    ) -> Dict[Tuple, 'np.ndarray']:
        out: Dict[Tuple, np.ndarray] = {}
        bx_cache = blk['bx_cache']
        zeros = blk['zeros']
        for s1, c1_vec in t1.items():
            c1_zero = (c1_vec is zeros)
            s1_nc = (not collapse_h) and (s1[0] != 'C')
            for s2, c2_vec in t2.items():
                if s1_nc and s2[0] != 'C':
                    pkey = (s1, s2) if s1 <= s2 else (s2, s1)
                    cached = bx_cache.get(pkey)
                    if cached is None:
                        cached = self._step_for_pair(blk, h, s1, s2, pcache, False)
                    sp, step = cached
                else:
                    pkey = (collapse_h, s1, s2) if s1 <= s2 else (collapse_h, s2, s1)
                    cached = pcache.get(pkey)
                    if cached is None:
                        cached = self._step_for_pair(blk, h, s1, s2, pcache, collapse_h)
                    sp, step = cached
                if c1_zero:
                    cand = step.copy() if c2_vec is zeros else (c2_vec + step)
                elif c2_vec is zeros:
                    cand = c1_vec + step
                else:
                    cand = c1_vec + c2_vec + step
                prev = out.get(sp)
                if prev is not None:
                    np.minimum(prev, cand, out=prev)
                else:
                    out[sp] = cand
        return out

    def _combine_fixed_and_table(
        self,
        blk: Dict[str, Any],
        h: int,
        w_fix: int,
        c_fix: 'np.ndarray',
        t_mov: Dict[Tuple, 'np.ndarray'],
        pcache: Dict[Tuple, Tuple[Tuple, 'np.ndarray']],
    ) -> Dict[Tuple, 'np.ndarray']:
        """Fast path for kind=2 nodes where one child is kind=0 (single fixed backbone state)."""
        s1 = ('B', w_fix)
        out: Dict[Tuple, np.ndarray] = {}
        bx_cache = blk['bx_cache']
        zeros = blk['zeros']
        fix_zero = (c_fix is zeros)
        for s2, c2_vec in t_mov.items():
            if s2[0] != 'C':
                pkey = (s1, s2) if s1 <= s2 else (s2, s1)
                cached = bx_cache.get(pkey)
                if cached is None:
                    cached = self._step_for_pair(blk, h, s1, s2, pcache, False)
                sp, step = cached
            else:
                pkey = (False, s1, s2) if s1 <= s2 else (False, s2, s1)
                cached = pcache.get(pkey)
                if cached is None:
                    cached = self._step_for_pair(blk, h, s1, s2, pcache, False)
                sp, step = cached
            if fix_zero:
                cand = step.copy() if c2_vec is zeros else (c2_vec + step)
            elif c2_vec is zeros:
                cand = c_fix + step
            else:
                cand = c_fix + c2_vec + step
            prev = out.get(sp)
            if prev is not None:
                np.minimum(prev, cand, out=prev)
            else:
                out[sp] = cand
        return out

    @staticmethod
    def prepare_gt(
        gt_flat: FlatTree,
        sp_of_leaf: Dict[int, int],
    ) -> Tuple[Dict[int, List[int]], List[int], List[int]]:
        """Donor- and block-invariant GT structural index: (leaves_by_sp, parent, post_rank)."""
        cs, cf, post = gt_flat.children_start, gt_flat.children_flat, gt_flat.postorder
        nn = gt_flat.num_nodes
        parent = [-1] * nn
        post_rank = [0] * nn
        leaves_by_sp: Dict[int, List[int]] = {}
        for rank, u in enumerate(post):
            post_rank[u] = rank
            a, b = cs[u], cs[u + 1]
            if a == b:
                sp = sp_of_leaf[u]
                lst = leaves_by_sp.get(sp)
                if lst is None:
                    leaves_by_sp[sp] = [u]
                else:
                    lst.append(u)
            else:
                parent[cf[a]] = u
                parent[cf[a + 1]] = u
        return leaves_by_sp, parent, post_rank

    def precompute_gt_fixed(
        self,
        gt_flat: FlatTree,
        sp_of_leaf: Dict[int, int],
        blk: Dict[str, Any],
    ) -> Tuple[List[int], List['np.ndarray']]:
        """Donor-invariant fixed-subtree precomputation (Prop. 4.9(a)), once per (G, block)."""
        cs, cf, post = gt_flat.children_start, gt_flat.children_flat, gt_flat.postorder
        nn = gt_flat.num_nodes
        bb_depth = blk['bb_depth']
        lca = self._lca
        lc, w_dup = self.lc, self.w_dup
        zeros = blk['zeros']

        fw = [0] * nn
        fc: List[np.ndarray] = [zeros] * nn
        for u in post:
            a, b = cs[u], cs[u + 1]
            if a == b:
                fw[u] = sp_of_leaf[u]
                fc[u] = zeros
            else:
                c1, c2 = cf[a], cf[a + 1]
                w1, w2 = fw[c1], fw[c2]
                w = lca(w1, w2)
                fw[u] = w
                dup = 1.0 if (w == w1 or w == w2) else 0.0
                step = (w_dup * dup - 2.0 * lc) + lc * (bb_depth[w1] + bb_depth[w2] - 2.0 * bb_depth[w])
                c1_v, c2_v = fc[c1], fc[c2]
                if c1_v is zeros:
                    fc[u] = step if c2_v is zeros else (c2_v + step)
                elif c2_v is zeros:
                    fc[u] = c1_v + step
                else:
                    fc[u] = c1_v + c2_v + step
        return fw, fc

    def score_gt_for_donor(
        self,
        gt_flat: FlatTree,
        h: int,
        sp_of_leaf: Dict[int, int],
        h_species: Set[int],
        blk: Dict[str, Any],
        fw: List[int],
        fc: List['np.ndarray'],
        pcache: Dict[Tuple, Tuple[Tuple, 'np.ndarray']],
        gt_meta: Optional[Tuple[Dict[int, List[int]], List[int], List[int]]] = None,
        base_vec: Optional['np.ndarray'] = None,
        mov_leaves: Optional[List[int]] = None,
    ) -> 'np.ndarray':
        """Exact length-K score vector for (h, G) over all candidates in `blk`."""
        cs, cf, post = gt_flat.children_start, gt_flat.children_flat, gt_flat.postorder
        nn = gt_flat.num_nodes
        K, m = blk['K'], blk['m']
        lc = self.lc
        zeros = blk['zeros']
        root = post[-1]

        if gt_meta is not None:
            leaves_by_sp, parent, post_rank = gt_meta
            if mov_leaves is None:
                mov_leaves = []
                for sp in h_species:
                    lst = leaves_by_sp.get(sp)
                    if lst is not None:
                        mov_leaves.extend(lst)
            if not mov_leaves:
                return base_vec if base_vec is not None else (fc[root] + lc * blk['bb_depth'][fw[root]])

            # Ultra-fast exact path for m == 1 with a single movable leaf u*:
            # Copy-0 branch stays ('B', fw[v]) all the way to root (= base_vec),
            # while copy-1 carries ONE single state up the ancestor chain!
            if m == 1 and len(mov_leaves) == 1:
                u0 = mov_leaves[0]
                bvec = base_vec if base_vec is not None else (fc[root] + lc * blk['bb_depth'][fw[root]])
                cur_st: Tuple = ('C', 1, sp_of_leaf[u0])
                if u0 == root:
                    return np.minimum(bvec, lc * self._state_depth(blk, h, cur_st))
                cur_cost: np.ndarray = zeros
                step_fn = self._step_for_pair
                u = u0
                p = parent[u]
                while p != -1:
                    a = cs[p]
                    c1, c2 = cf[a], cf[a + 1]
                    sib = c2 if c1 == u else c1
                    cur_st, step = step_fn(blk, h, ('B', fw[sib]), cur_st, pcache, False)
                    fsib = fc[sib]
                    if cur_cost is zeros:
                        cur_cost = step if fsib is zeros else (fsib + step)
                    elif fsib is zeros:
                        cur_cost = cur_cost + step
                    else:
                        cur_cost = cur_cost + fsib + step
                    u = p
                    p = parent[u]
                return np.minimum(bvec, cur_cost + lc * self._state_depth(blk, h, cur_st))

            # Sparse active-ancestor walk when very few movable leaves are present in G:
            if len(mov_leaves) <= 6 and len(mov_leaves) * 8 <= nn:
                active_set: Set[int] = set(mov_leaves)
                for u in mov_leaves:
                    p = parent[u]
                    while p != -1 and p not in active_set:
                        active_set.add(p)
                        p = parent[p]
                active_nodes = sorted(active_set, key=post_rank.__getitem__)
                kind_map: Dict[int, int] = {}
                tables: Dict[int, Dict[Tuple, np.ndarray]] = {}
                for u in active_nodes:
                    a, b = cs[u], cs[u + 1]
                    if a == b:
                        kind_map[u] = 1
                        sp = sp_of_leaf[u]
                        tbl = {('B', sp): zeros}
                        for k in range(1, m + 1):
                            tbl[('C', k, sp)] = zeros
                        tables[u] = tbl
                    else:
                        c1, c2 = cf[a], cf[a + 1]
                        k1 = kind_map.get(c1, 0)
                        k2 = kind_map.get(c2, 0)
                        if k1 == 1 and k2 == 1:
                            kind_map[u] = 1
                            tables[u] = self._combine_tables(
                                blk, h, tables.pop(c1), tables.pop(c2), pcache, collapse_h=True
                            )
                        else:
                            kind_map[u] = 2
                            if k1 == 0:
                                tables[u] = self._combine_fixed_and_table(
                                    blk, h, fw[c1], fc[c1], tables.pop(c2), pcache
                                )
                            elif k2 == 0:
                                tables[u] = self._combine_fixed_and_table(
                                    blk, h, fw[c2], fc[c2], tables.pop(c1), pcache
                                )
                            else:
                                tables[u] = self._combine_tables(
                                    blk, h, tables.pop(c1), tables.pop(c2), pcache, collapse_h=False
                                )
                best = np.full(K, _INF, dtype=np.float64)
                for st, vec in tables[root].items():
                    np.minimum(best, vec + lc * self._state_depth(blk, h, st), out=best)
                return best

        # Dense postorder path (large donor clade covering >25% of G, or no gt_meta passed)
        kind = [0] * nn
        has_any = False
        for u in post:
            a, b = cs[u], cs[u + 1]
            if a == b:
                if sp_of_leaf[u] in h_species:
                    kind[u] = 1
                    has_any = True
            else:
                k1, k2 = kind[cf[a]], kind[cf[a + 1]]
                if k1 or k2:
                    kind[u] = k1 if k1 == k2 else 2

        if not has_any:
            return base_vec if base_vec is not None else (fc[root] + lc * blk['bb_depth'][fw[root]])

        tables = {}
        for u in post:
            ku = kind[u]
            if ku == 0:
                continue
            a, b = cs[u], cs[u + 1]
            if ku == 1:
                if a == b:
                    sp = sp_of_leaf[u]
                    tbl = {('B', sp): zeros}
                    for k in range(1, m + 1):
                        tbl[('C', k, sp)] = zeros
                    tables[u] = tbl
                else:
                    c1, c2 = cf[a], cf[a + 1]
                    tables[u] = self._combine_tables(blk, h, tables.pop(c1), tables.pop(c2),
                                                     pcache, collapse_h=True)
            else:
                c1, c2 = cf[a], cf[a + 1]
                k1, k2 = kind[c1], kind[c2]
                if k1 == 0:
                    tables[u] = self._combine_fixed_and_table(
                        blk, h, fw[c1], fc[c1], tables.pop(c2), pcache
                    )
                elif k2 == 0:
                    tables[u] = self._combine_fixed_and_table(
                        blk, h, fw[c2], fc[c2], tables.pop(c1), pcache
                    )
                else:
                    tables[u] = self._combine_tables(
                        blk, h, tables.pop(c1), tables.pop(c2), pcache, collapse_h=False
                    )

        best = np.full(K, _INF, dtype=np.float64)
        for st, vec in tables[root].items():
            np.minimum(best, vec + lc * self._state_depth(blk, h, st), out=best)
        return best


_MSWDP_ENGINE: Dict[str, Any] = {}


def mswdp_engine(st_flat: FlatTree, dup_cost: int, loss_cost: int) -> MultiTargetSweepDP:
    """Single-slot process-local cache for MultiTargetSweepDP, keyed on st_flat identity."""
    eng = _MSWDP_ENGINE.get('eng')
    if (eng is None or _MSWDP_ENGINE.get('st') is not st_flat
            or eng.dup_cost != dup_cost or eng.loss_cost != loss_cost):
        eng = MultiTargetSweepDP(SpeciesIndex(st_flat), dup_cost, loss_cost)
        _MSWDP_ENGINE.update(eng=eng, st=st_flat)
    return eng

# --------------------------------------------------------------------------
# Traditioal pairwise reconciliation
# --------------------------------------------------------------------------

class PairwiseRecon:
    """A class for performing pairwise reconciliation between gene trees and species trees."""

    def __init__(self, dup_cost: int = 1, loss_cost: int = 1,
                 strict_targets: bool = True) -> None:
        self.dup_cost = dup_cost
        self.loss_cost = loss_cost
        self.strict_targets = strict_targets

    # --------------------------------------------------------------------------
    # COMMON LOGIC
    # --------------------------------------------------------------------------

    @staticmethod
    def build_target_map(mul_flat: FlatTree, registry: NameRegistry) -> Dict[int, List[int]]:
        """
        Calculates the target map ONCE per MUL-tree to avoid redundant string parsing.
        Maps base Species IDs to a list of available MUL-tree node indices.
        The list index is the sub-genome tag count ('*'), so it is the index that
        GroupData.fixed_groups refers to; do NOT reorder or compact it here.
        """
        target_map: Dict[int, List[int]] = {}
        cs = mul_flat.children_start
        names = mul_flat.node_to_name_id
        for i in range(mul_flat.num_nodes):
            if cs[i] != cs[i + 1]:
                continue
            name_id = names[i]
            if name_id == -1:
                continue

            sp_name = registry.get_name(name_id)
            base_name = sp_name.replace("*", "")
            base_id = registry.get_id(base_name)

            targets = target_map.get(base_id)
            if targets is None:
                targets = target_map[base_id] = []

            tag_count = sp_name.count("*")
            while len(targets) <= tag_count:
                targets.append(-1)
            targets[tag_count] = i

        # Fill holes so that a fixed t_idx always resolves to a real node.
        for targets in target_map.values():
            if not targets:
                continue
            valid_target = next((t for t in targets if t != -1), -1)
            for k in range(len(targets)):
                if targets[k] == -1:
                    targets[k] = valid_target

        return target_map

    @staticmethod
    def translate_groups_to_ids(gt_flat: FlatTree, group_data: GroupData
                                ) -> Tuple[List[List[int]], List[Tuple[List[int], int]]]:
        """Map the registry name-IDs stored in GroupData to node IDs of this gene tree."""
        lookup = gt_flat.name_id_to_node_id
        ambig_groups_ids = []
        # grp_ids is List[int]
        for grp_ids in group_data.ambiguous_groups:
            valid_ids = [lookup[nid] for nid in grp_ids if nid in lookup]
            if valid_ids:
                ambig_groups_ids.append(valid_ids)

        fixed_groups_ids = []
        for grp_ids, target_idx in group_data.fixed_groups:
            valid_ids = [lookup[nid] for nid in grp_ids if nid in lookup]
            if valid_ids:
                fixed_groups_ids.append((valid_ids, target_idx))

        return ambig_groups_ids, fixed_groups_ids

    # --------------------------------------------------------------------------
    # CORE SCORING (one implementation, three call patterns)
    # --------------------------------------------------------------------------

    @staticmethod
    def _scan(gt: FlatTree, st: FlatTree, dup_cost: int, loss_cost: int,
              nodes: Iterable[int], lca_maps: array.array,
              contrib: Optional[array.array] = None,
              add_root: bool = True, base: int = 0) -> int:
        """
        Score every node of `nodes` (which MUST be a subsequence of gt.postorder) and
        write its LCA image into `lca_maps`. Optionally records the per-node cost in
        `contrib`. Returns base + the summed cost.

        This is the single implementation of the Zmasek-Eddy / Durand duplication-loss
        cost; reconcile_sl, the per-combination loop and the incremental updater
        all route through it. The LCA query is inlined (rather than calling
        st.get_lca) because it sits in the innermost loop.
        """
        cs, cf = gt.children_start, gt.children_flat
        nd, fv, dep, eul, rmq = (st.node_depths, st.first_visit, st.depths,
                                 st.euler_tour, st.rmq_table)
        score = base

        # --- iterate postorder ---
        for u in nodes:
            s = cs[u]

            # --- skip leaves (they are already mapped) ---
            if s == cs[u + 1]:
                continue

            # --- internal nodes ---
            m1 = lca_maps[cf[s]]
            m2 = lca_maps[cf[s + 1]]

            # --- inlined O(1) LCA (Euler tour + sparse table) ---
            if m1 == m2:
                m = m1
            else:
                f = fv[m1]
                l = fv[m2]
                if f > l:
                    f, l = l, f
                k = (l - f + 1).bit_length() - 1
                a = rmq[k][f]
                b = rmq[k][l - (1 << k) + 1]
                m = eul[a] if dep[a] < dep[b] else eul[b]

            lca_maps[u] = m

            d = nd[m]
            if m == m1 or m == m2:
                c = dup_cost
                l1 = nd[m1] - d
                l2 = nd[m2] - d
            else:
                c = 0
                l1 = nd[m1] - d - 1
                l2 = nd[m2] - d - 1
            if l1 > 0:
                c += loss_cost * l1
            if l2 > 0:
                c += loss_cost * l2

            if contrib is not None:
                contrib[u] = c
            score += c

        # --- add root penalty if requested ---
        if add_root:
            root_depth = st.node_depths[lca_maps[gt.postorder[-1]]]
            if root_depth > 0:
                score += loss_cost * root_depth

        return score

    @staticmethod
    def _init_leaf_maps(gt: FlatTree, target_map: Dict[int, List[int]],
                        n: int, strict_targets: bool = True) -> Tuple[array.array, List[int]]:
        """Allocate the node->node map and set every leaf to its first available target.
        Returns (lca_maps, leaf_ids)."""
        cs, names = gt.children_start, gt.node_to_name_id
        lca_maps = array.array('i', [-1] * n)
        leaves = []
        for i in range(n):
            if cs[i] != cs[i + 1]:
                continue
            leaves.append(i)
            targets = target_map.get(names[i])
            if not targets:
                if strict_targets:
                    raise RuntimeError(
                        f"Gene-tree leaf {i} maps to species id {names[i]}, which has no "
                        f"counterpart in the species/MUL-tree. Refusing to fall back to "
                        f"the tree root (that silently inflates the loss count).")
                targets = [0]
            lca_maps[i] = targets[0]
        return lca_maps, leaves

    @staticmethod
    def _build_map(gt: FlatTree, st: FlatTree, lca_maps: Sequence[int],
                   registry: NameRegistry) -> Map:
        """
        Rebuild the per-node duplication / loss annotation from a finished map.
        Split out of the scoring loop: dups and losses are pure functions of lca_maps,
        so computing them in a second pass keeps three `if retmap` tests out of the
        innermost loop without duplicating the cost logic.
        Semantics are identical to the original in-loop bookkeeping:
          node_dups[v]   = 1 iff v is a duplication node
          node_losses[v] = losses on the branch ABOVE v (root: losses above the root)
        """
        if registry is None:
            raise ValueError("Registry required for returning maps in flat mode")

        cs, cf, post = gt.children_start, gt.children_flat, gt.postorder
        nd = st.node_depths
        node_dups: Dict[int, int] = {}
        node_losses: Dict[int, int] = {}

        for u in post:
            s = cs[u]
            if s == cs[u + 1]:
                node_dups[u] = 0
                node_losses[u] = 0
                continue
            c1 = cf[s]
            c2 = cf[s + 1]
            m1, m2, m = lca_maps[c1], lca_maps[c2], lca_maps[u]
            is_dup = 1 if (m == m1 or m == m2) else 0
            node_dups[u] = is_dup
            d = nd[m]
            l1 = nd[m1] - d - 1 + is_dup
            l2 = nd[m2] - d - 1 + is_dup
            node_losses[c1] = l1 if l1 > 0 else 0
            node_losses[c2] = l2 if l2 > 0 else 0
            node_losses[u] = 0                     # overwritten by u's parent, if any

        root_id = post[-1]
        root_depth = nd[lca_maps[root_id]]
        if root_depth > 0:
            node_losses[root_id] += root_depth

        final_maps_str: Dict[str, List[str]] = {}
        final_dups_str: Dict[str, int] = {}
        final_losses_str: Dict[str, int] = {}
        id_to_name = gt.node_id_to_name_id
        get_name = registry.get_name
        st_names = st.node_to_name_id

        for u in range(gt.num_nodes):
            u_full_id = id_to_name.get(u)
            if u_full_id is None:
                continue                            # unnamed internal node: nothing to report
            u_full_name = get_name(u_full_id)
            final_maps_str[u_full_name] = [get_name(st_names[lca_maps[u]])]
            if u in node_dups:
                final_dups_str[u_full_name] = node_dups[u]
            if u in node_losses:
                final_losses_str[u_full_name] = node_losses[u]

        return Map(n_dups=sum(final_dups_str.values()),
                   n_losses=sum(final_losses_str.values()),
                   cor=final_maps_str,
                   dups=final_dups_str,
                   losses=final_losses_str)

    def reconcile_sl(self, gt: FlatTree, st: FlatTree,
                       registry: NameRegistry = None,
                       precalc_map: Union[Dict[int, int], List[int], array.array, None] = None,
                       retmap: bool = False) -> Tuple[int, Optional[List[Map]]]:
        """O(1)-LCA integer-array reconciliation of a gene tree to a singly-labeled or a disambiguated-labeled species tree.
        Returns (score, [map]) if retmap else (score, None)."""
        n = gt.num_nodes
        strict_targets = self.strict_targets

        if precalc_map is None:
            st_leaf_map = {}
            cs_st, names_st = st.children_start, st.node_to_name_id
            for i in range(st.num_nodes):
                if cs_st[i] == cs_st[i + 1]:
                    st_leaf_map[names_st[i]] = i

            lca_maps = array.array('i', [-1] * n)
            cs, names = gt.children_start, gt.node_to_name_id
            for i in range(n):
                if cs[i] != cs[i + 1]:
                    continue
                target = st_leaf_map.get(names[i], -1)
                if target == -1:
                    if strict_targets:
                        raise RuntimeError(
                            f"Gene-tree leaf {i} (species id {names[i]}) is absent from the "
                            f"species tree; reconciliation would be undefined.")
                    target = 0
                lca_maps[i] = target
        elif isinstance(precalc_map, dict):
            lca_maps = array.array('i', [-1] * n)
            for k, v in precalc_map.items():
                lca_maps[k] = v
        else:
            lca_maps = array.array('i', precalc_map)

        score = PairwiseRecon._scan(gt, st, self.dup_cost, self.loss_cost, gt.postorder, lca_maps)

        if retmap:
            return score, [self._build_map(gt, st, lca_maps, registry)]
        return score, None

    # --------------------------------------------------------------------------
    # PERMUTATION LOGIC
    # --------------------------------------------------------------------------

    def _prepare_groups(self, gt_flat: FlatTree, target_map: Dict[int, List[int]],
                        ambig_groups: List[List[int]], fixed_groups: List[Tuple[List[int], int]],
                        lca_maps: array.array, mul_flat: FlatTree, use_exact: bool
                        ) -> Tuple[List[List[int]], List[List[Tuple[int, ...]]]]:
        """
        Resolve, for every ambiguous group, the tuple of MUL-tree nodes its leaves take
        under each choice index, and apply the initial assignment (fixed groups -> their
        pinned copy, ambiguous groups -> choice 0).

        A group may span SEVERAL species of the hybrid clade (a duplicate-free clade is
        collapsed as a unit), and each of its leaves is mapped through ITS OWN target
        list at the group's shared choice index - exactly as the shipped implementation
        does. The number of choices is taken from the first leaf's list, and an index
        beyond a given leaf's list falls back to 0.

        Two choice indices that resolve to the same node FOR EVERY LEAF of the group are
        redundant (build_target_map pads missing sub-genome slots by repetition); only
        the first of them is enumerated. Deduplicating on the whole tuple - rather than
        on the first leaf's list - keeps this exact for multi-species groups.
        """
        names = gt_flat.node_to_name_id
        group_leaves: List[List[int]] = []
        group_assign: List[List[Tuple[int, ...]]] = []

        def _targets(nid: int) -> List[int]:
            targets = target_map.get(names[nid])
            if not targets:
                if self.strict_targets:
                    raise RuntimeError(
                        f"Gene-tree leaf {nid} maps to species id {names[nid]}, which is "
                        f"absent from the MUL-tree.")
                return [0]
            return targets

        for grp in ambig_groups:
            leaf_targets = {nid: _targets(nid) for nid in grp}
            assigns = unit_states(gt_flat, grp, leaf_targets, mul_flat,
                                  self.dup_cost, self.loss_cost, exact=use_exact)
            group_leaves.append(grp)
            group_assign.append(assigns)
            for nid, node in zip(grp, assigns[0]):
                lca_maps[nid] = node

        for grp, t_idx in fixed_groups:
            for nid in grp:
                tl = _targets(nid)
                lca_maps[nid] = tl[t_idx] if 0 <= t_idx < len(tl) else tl[0]

        return group_leaves, group_assign

    def reconcile_permutation(self, gt_flat: FlatTree, mul_flat: FlatTree,
                              registry: NameRegistry, group_data: GroupData,
                              target_map: Dict[int, List[int]],
                              retmap: bool = False, use_gray: bool = True,
                              use_exact: bool = False,
                              ) -> Tuple[Union[int, float], Optional[List[Map]]]:
        """
        Minimise the reconciliation cost over all allele maps of this gene tree.

        use_gray=True  : Gray-code enumeration with incremental rescoring. Consecutive
                         combinations differ in exactly one group, so only that group's
                         ancestors can change; the walk stops as soon as an ancestor that
                         dominates the group keeps its image. Exact - the score is a sum
                         of per-node contributions and only nodes whose children's images
                         changed are recomputed.
        use_gray=False : the reference implementation - one full postorder scan per
                         combination. Kept as a correctness oracle.
        """
        dup_cost, loss_cost = self.dup_cost, self.loss_cost
        ambig_groups, fixed_groups = PairwiseRecon.translate_groups_to_ids(gt_flat, group_data)

        n = gt_flat.num_nodes
        lca_maps, _leaves = PairwiseRecon._init_leaf_maps(gt_flat, target_map, n, strict_targets=self.strict_targets)
        group_leaves, group_assign = self._prepare_groups(
            gt_flat, target_map, ambig_groups, fixed_groups, lca_maps,
            mul_flat=mul_flat, use_exact=use_exact
            )

        radices = [len(a) for a in group_assign]
        if not retmap and not radices:
            return PairwiseRecon._scan(gt_flat, mul_flat, dup_cost, loss_cost,
                                       gt_flat.postorder, lca_maps, add_root=True), None

        best_score: Union[int, float] = _INF
        best_maps: List[List[int]] = []          # snapshots of lca_maps, resolved later

        def _record(score: Union[int, float], snapshot: Optional[array.array]) -> None:
            nonlocal best_score, best_maps
            if score < best_score:
                best_score = score
                best_maps = [snapshot] if snapshot is not None else []
            elif retmap and score == best_score and snapshot is not None:
                best_maps.append(snapshot)

        # ---------------- reference path -------------------------------------
        if not use_gray:
            for combo in itertools.product(*(range(r) for r in radices)):
                for gi, choice in enumerate(combo):
                    for nid, node in zip(group_leaves[gi], group_assign[gi][choice]):
                        lca_maps[nid] = node
                score = PairwiseRecon._scan(gt_flat, mul_flat, dup_cost, loss_cost,
                                         gt_flat.postorder, lca_maps)
                _record(score, lca_maps[:] if retmap else None)

        # ---------------- incremental path -----------------------------------
        else:
            contrib = array.array('i', [0] * n) if isinstance(dup_cost, int) and isinstance(loss_cost, int) else array.array('d', [0.0] * n)
            total = PairwiseRecon._scan(gt_flat, mul_flat, dup_cost, loss_cost,
                                     gt_flat.postorder, lca_maps, contrib=contrib,
                                     add_root=False)
            root_id = gt_flat.postorder[-1]
            nd = mul_flat.node_depths
            root_pen = loss_cost * nd[lca_maps[root_id]]
            if root_pen < 0:
                root_pen = 0
            total += root_pen
            _record(total, lca_maps[:] if retmap else None)

            if radices:
                anc_lists, chain_starts = _group_ancestors(gt_flat, group_leaves)
                cs, cf = gt_flat.children_start, gt_flat.children_flat
                fv, dep, eul, rmq = (mul_flat.first_visit, mul_flat.depths,
                                     mul_flat.euler_tour, mul_flat.rmq_table)
                root_is_leaf = cs[root_id] == cs[root_id + 1]

                for gi, choice in _mixed_radix_gray(radices):
                    for nid, node in zip(group_leaves[gi], group_assign[gi][choice]):
                        lca_maps[nid] = node

                    if root_is_leaf:                      # single-leaf gene tree
                        new_pen = loss_cost * nd[lca_maps[root_id]]
                        total += new_pen - root_pen
                        root_pen = new_pen

                    anc = anc_lists[gi]
                    cstart = chain_starts[gi]
                    for i in range(len(anc)):
                        u = anc[i]
                        s = cs[u]
                        m1 = lca_maps[cf[s]]
                        m2 = lca_maps[cf[s + 1]]
                        if m1 == m2:
                            m = m1
                        else:
                            f = fv[m1]
                            l = fv[m2]
                            if f > l:
                                f, l = l, f
                            k = (l - f + 1).bit_length() - 1
                            a = rmq[k][f]
                            b = rmq[k][l - (1 << k) + 1]
                            m = eul[a] if dep[a] < dep[b] else eul[b]

                        d = nd[m]
                        if m == m1 or m == m2:
                            c = dup_cost
                            l1 = nd[m1] - d
                            l2 = nd[m2] - d
                        else:
                            c = 0
                            l1 = nd[m1] - d - 1
                            l2 = nd[m2] - d - 1
                        if l1 > 0:
                            c += loss_cost * l1
                        if l2 > 0:
                            c += loss_cost * l2

                        total += c - contrib[u]
                        contrib[u] = c

                        old = lca_maps[u]
                        if m != old:
                            lca_maps[u] = m
                            if u == root_id:
                                new_pen = loss_cost * d
                                total += new_pen - root_pen
                                root_pen = new_pen
                        elif i >= cstart:
                            break                        # image unchanged at a full
                                                         # ancestor -> nothing above moves

                    _record(total, lca_maps[:] if retmap else None)

        #if best_score == _INF:                            # no combination at all
        #    raise RuntimeError("reconcile_permutation produced no candidate mapping.")

        if retmap:
            return best_score, [self._build_map(gt_flat, mul_flat, snap, registry)
                                for snap in best_maps]
        return best_score, None

    @staticmethod
    def _dp_shape(gt_flat: FlatTree) -> Optional[Tuple[List[int], List[int]]]:
        """(pos, size) of every node - postorder index and subtree node count, so the subtree
        of u is post[pos[u] - size[u] + 1 : pos[u] + 1] - or None when some internal node
        does not have exactly two children. Kept on the FlatTree: a gene tree is scored
        against every candidate, and a FlatTree is rebuilt, never edited, on any change."""
        shape = getattr(gt_flat, '_dp_shape', False)
        if shape is not False:
            return shape
        cs, cf, post = gt_flat.children_start, gt_flat.children_flat, gt_flat.postorder
        n = gt_flat.num_nodes
        pos, size = [0] * n, [1] * n
        shape = (pos, size)
        for k, u in enumerate(post):
            pos[u] = k
            s, e = cs[u], cs[u + 1]
            if s == e:
                continue
            if e - s != 2:
                shape = None
                break
            size[u] = 1 + size[cf[s]] + size[cf[s + 1]]
        gt_flat._dp_shape = shape
        return shape

    def _dp_setup(self, gt_flat: FlatTree, mul_flat: FlatTree, group_data: GroupData,
                  target_map: Dict[int, List[int]], use_exact: bool) -> Optional[Dict[str, Any]]:
        """
        What reconcile_dp and reconcile_dp_map share: the units' states exactly as the
        enumeration builds them (_prepare_groups), the root of each unit with two or more
        states, and the gene tree's postorder shape. None when the DP's premises fail (a
        node without exactly two children, or a unit that is not a whole clade).
        """
        ambig_groups, fixed_groups = PairwiseRecon.translate_groups_to_ids(gt_flat, group_data)
        n = gt_flat.num_nodes
        lca_maps, _leaves = PairwiseRecon._init_leaf_maps(gt_flat, target_map, n,
                                                          strict_targets=self.strict_targets)
        group_leaves, group_assign = self._prepare_groups(
            gt_flat, target_map, ambig_groups, fixed_groups, lca_maps,
            mul_flat=mul_flat, use_exact=use_exact)

        shape = PairwiseRecon._dp_shape(gt_flat)
        if shape is None:
            return None
        pos, size = shape
        cs, post, par = gt_flat.children_start, gt_flat.postorder, gt_flat.parents
        root = post[-1]

        # The root of each unit: the clade whose leaves are exactly the unit's leaves.
        unit_root: Dict[int, int] = {}
        for gi, leaves in enumerate(group_leaves):
            if len(group_assign[gi]) < 2:
                continue                              # one state: a fixed part of the tree
            r = leaves[0]
            while True:
                lo, hi = pos[r] - size[r] + 1, pos[r]
                if all(lo <= pos[v] <= hi for v in leaves):
                    break
                if r == root:
                    return None
                r = par[r]
            n_leaves = sum(1 for v in post[lo: hi + 1] if cs[v] == cs[v + 1])
            if n_leaves != len(set(leaves)) or r in unit_root:
                return None
            unit_root[r] = gi
        return dict(lca_maps=lca_maps, group_leaves=group_leaves, group_assign=group_assign,
                    pos=pos, size=size, unit_root=unit_root)

    def reconcile_dp(self, gt_flat: FlatTree, mul_flat: FlatTree, group_data: GroupData,
                     target_map: Dict[int, List[int]], use_exact: bool = False
                     ) -> Union[int, float]:
        """
        The score of reconcile_permutation(..., retmap=False) - the minimum over the SAME
        allele maps (every product of the units' states from _prepare_groups, all other
        leaves fixed) - by dynamic programming over the gene tree instead of enumeration.

        The units are disjoint clades and the cost is a sum of per-node terms, each fixed
        by the images of the node's two children (proofs, Prop. 3.3). A node with no unit
        below it has one image and a fixed cost, so one scan prices all of them. Only the
        ancestors of unit roots ("active" nodes) carry a table `image -> least cost of the
        subtree`: a unit root lists its states, an active node combines its children (image
        = their LCA). Polynomial: a table has at most one entry per MUL-tree node, against
        prod(states) combinations for the enumeration.

        Falls back to reconcile_permutation when the premises do not hold here (a unit
        that is not a whole clade, or a node without exactly two children), so the score
        is always the enumeration's. Scores only: reconcile_dp_map gives the map.
        """
        # Fast path: zero ambiguous units (the most common case on large species trees).
        # Skip _dp_shape / ctx / contrib / _dp_pass and score with a single postorder scan.
        if not group_data.ambiguous_groups:
            _amb, fixed_groups = PairwiseRecon.translate_groups_to_ids(gt_flat, group_data)
            lca_maps, _leaves = PairwiseRecon._init_leaf_maps(gt_flat, target_map, gt_flat.num_nodes,
                                                              strict_targets=self.strict_targets)
            if fixed_groups:
                names = gt_flat.node_to_name_id
                strict = self.strict_targets
                for grp, t_idx in fixed_groups:
                    for nid in grp:
                        tl = target_map.get(names[nid])
                        if not tl:
                            if strict:
                                raise RuntimeError(
                                    f"Gene-tree leaf {nid} maps to species id {names[nid]}, which is "
                                    f"absent from the MUL-tree.")
                            lca_maps[nid] = 0
                        else:
                            lca_maps[nid] = tl[t_idx] if 0 <= t_idx < len(tl) else tl[0]
            return PairwiseRecon._scan(gt_flat, mul_flat, self.dup_cost, self.loss_cost,
                                       gt_flat.postorder, lca_maps, add_root=True)

        ctx = self._dp_setup(gt_flat, mul_flat, group_data, target_map, use_exact)
        if ctx is None:
            return self.reconcile_permutation(gt_flat, mul_flat, None, group_data, target_map,
                                              retmap=False, use_gray=True, use_exact=use_exact)[0]
        if not ctx['unit_root']:
            return PairwiseRecon._scan(gt_flat, mul_flat, self.dup_cost, self.loss_cost,
                                       gt_flat.postorder, ctx['lca_maps'], add_root=True)
        return self._dp_score(gt_flat, mul_flat, ctx)

    def _dp_score(self, gt_flat: FlatTree, mul_flat: FlatTree, ctx: Dict[str, Any]) -> Union[int, float]:
        """Score-only fast path of Prop. 3.3 (no tie counts, no outside tables, no constraints).
        Inlines RMQ LCA + event cost, skips _scan for 1-leaf units, avoids dict allocations
        for inactive children, and iterates only active ancestors in postorder."""
        dup_cost, loss_cost = self.dup_cost, self.loss_cost
        lca_maps, group_leaves, group_assign = ctx['lca_maps'], ctx['group_leaves'], ctx['group_assign']
        pos, size, unit_root = ctx['pos'], ctx['size'], ctx['unit_root']
        n = gt_flat.num_nodes
        cs, cf, post, par = (gt_flat.children_start, gt_flat.children_flat,
                             gt_flat.postorder, gt_flat.parents)
        root = post[-1]
        nd, fv, dep, eul, rmq = (mul_flat.node_depths, mul_flat.first_visit, mul_flat.depths,
                                 mul_flat.euler_tour, mul_flat.rmq_table)

        # _prepare_groups already placed group_assign[gi][0] in lca_maps.
        contrib = array.array('i', [0] * n) if isinstance(dup_cost, int) and isinstance(loss_cost, int) else array.array('d', [0.0] * n)
        PairwiseRecon._scan(gt_flat, mul_flat, dup_cost, loss_cost, post, lca_maps,
                            contrib=contrib, add_root=False)

        active = bytearray(n)
        active_nodes: List[int] = []
        variable = 0
        for r in unit_root:
            sz = size[r]
            if sz > 1:
                pr = pos[r]
                for v in post[pr - sz + 1: pr + 1]:
                    variable += contrib[v]
            u = r
            while u != root:
                u = par[u]
                if active[u]:
                    break
                active[u] = 1
                active_nodes.append(u)
                variable += contrib[u]
        fixed_cost = sum(contrib) - variable

        inside: Dict[int, Dict[int, Union[int, float]]] = {}
        for r, gi in unit_root.items():
            if size[r] == 1:
                inside[r] = {state[0]: 0 for state in group_assign[gi]}
                continue
            pr = pos[r]
            inner = post[pr - size[r] + 1: pr + 1]
            leaves_gi = group_leaves[gi]
            tab: Dict[int, Union[int, float]] = {}
            for state in group_assign[gi]:
                for nid, node in zip(leaves_gi, state):
                    lca_maps[nid] = node
                c = PairwiseRecon._scan(gt_flat, mul_flat, dup_cost, loss_cost, inner,
                                        lca_maps, add_root=False)
                m = lca_maps[r]
                prev = tab.get(m)
                if prev is None or c < prev:
                    tab[m] = c
            inside[r] = tab

        if len(active_nodes) > 1:
            active_nodes.sort(key=pos.__getitem__)

        for u in active_nodes:
            s = cs[u]
            c1, c2 = cf[s], cf[s + 1]
            t1 = inside.get(c1)
            t2 = inside.get(c2)
            tab = {}
            if t1 is not None and t2 is not None:
                for m1, k1 in t1.items():
                    d1 = nd[m1]
                    fv1 = fv[m1]
                    for m2, k2 in t2.items():
                        if m1 == m2:
                            m = m1
                        else:
                            f = fv1
                            l = fv[m2]
                            if f > l:
                                f, l = l, f
                            k = (l - f + 1).bit_length() - 1
                            x = rmq[k][f]
                            y = rmq[k][l - (1 << k) + 1]
                            m = eul[x] if dep[x] < dep[y] else eul[y]
                        d = nd[m]
                        d2 = nd[m2]
                        if m == m1 or m == m2:
                            ev_c = dup_cost
                            l1 = d1 - d
                            l2 = d2 - d
                        else:
                            ev_c = 0
                            l1 = d1 - d - 1
                            l2 = d2 - d - 1
                        if l1 > 0:
                            ev_c += loss_cost * l1
                        if l2 > 0:
                            ev_c += loss_cost * l2
                        tot = k1 + k2 + ev_c
                        prev = tab.get(m)
                        if prev is None or tot < prev:
                            tab[m] = tot
            else:
                if t1 is not None:
                    t_act = t1
                    m_fix = lca_maps[c2]
                else:
                    t_act = t2
                    m_fix = lca_maps[c1]
                d_fix = nd[m_fix]
                fv_fix = fv[m_fix]
                for m1, k1 in t_act.items():
                    if m1 == m_fix:
                        m = m1
                    else:
                        f = fv[m1]
                        l = fv_fix
                        if f > l:
                            f, l = l, f
                        k = (l - f + 1).bit_length() - 1
                        x = rmq[k][f]
                        y = rmq[k][l - (1 << k) + 1]
                        m = eul[x] if dep[x] < dep[y] else eul[y]
                    d = nd[m]
                    d1 = nd[m1]
                    if m == m1 or m == m_fix:
                        ev_c = dup_cost
                        l1 = d1 - d
                        l2 = d_fix - d
                    else:
                        ev_c = 0
                        l1 = d1 - d - 1
                        l2 = d_fix - d - 1
                    if l1 > 0:
                        ev_c += loss_cost * l1
                    if l2 > 0:
                        ev_c += loss_cost * l2
                    tot = k1 + ev_c
                    prev = tab.get(m)
                    if prev is None or tot < prev:
                        tab[m] = tot
            inside[u] = tab

        best: Union[int, float] = _INF
        for m, c in inside[root].items():
            p = loss_cost * nd[m]
            if p > 0:
                c += p
            if c < best:
                best = c
        return fixed_cost + best

    def _dp_pass(self, gt_flat: FlatTree, mul_flat: FlatTree, ctx: Dict[str, Any],
                 fixed: Optional[Dict[int, int]], sets: bool = False
                 ) -> Tuple[Union[int, float], int, Optional[Dict[int, Set[int]]]]:
        """
        One pass of the DP of Prop. 3.3 (inside tables, from the leaves up), restricted to
        the maps that give every node in `fixed` its image there. Returns (least cost,
        number of unit-state combinations that reach it, and - if `sets` - every node's
        images over those optimal combinations, from the outside tables of Prop. 8.2).
        """
        dup_cost, loss_cost = self.dup_cost, self.loss_cost
        lca_maps, group_leaves, group_assign = ctx['lca_maps'], ctx['group_leaves'], ctx['group_assign']
        pos, size, unit_root = ctx['pos'], ctx['size'], ctx['unit_root']
        n = gt_flat.num_nodes
        cs, cf, post, par = (gt_flat.children_start, gt_flat.children_flat,
                             gt_flat.postorder, gt_flat.parents)
        root = post[-1]
        fixed = fixed or {}
        nd, fv, dep, eul, rmq = (mul_flat.node_depths, mul_flat.first_visit, mul_flat.depths,
                                 mul_flat.euler_tour, mul_flat.rmq_table)

        def pen(m: int) -> Union[int, float]:
            p = loss_cost * nd[m]
            return p if p > 0 else 0

        # One scan prices every node under the units' first states; the nodes whose cost
        # can change are the units' clades and the ancestors of their roots.
        for gi, leaves in enumerate(group_leaves):
            for nid, node in zip(leaves, group_assign[gi][0]):
                lca_maps[nid] = node
        contrib = array.array('i', [0] * n) if isinstance(dup_cost, int) and isinstance(loss_cost, int) else array.array('d', [0.0] * n)
        PairwiseRecon._scan(gt_flat, mul_flat, dup_cost, loss_cost, post, lca_maps,
                            contrib=contrib, add_root=False)
        if not unit_root:
            score = sum(contrib) + pen(lca_maps[root])
            if any(lca_maps[v] != m for v, m in fixed.items()):
                return _INF, 0, None
            return score, 1, ({v: {lca_maps[v]} for v in range(n)} if sets else None)

        active = bytearray(n)                         # 1 = ancestor of a unit root
        in_unit = [-1] * n                            # unit root of the clade a node is in
        variable = 0
        for r in unit_root:
            lo = pos[r] - size[r] + 1
            for v in post[lo: pos[r] + 1]:
                variable += contrib[v]
                in_unit[v] = r
            u = r
            while u != root:
                u = par[u]
                if active[u]:
                    break
                active[u] = 1
                variable += contrib[u]
        fixed_cost = sum(contrib) - variable
        for v, m in fixed.items():                    # a node with one possible image
            if in_unit[v] < 0 and not active[v] and lca_maps[v] != m:
                return _INF, 0, None

        # The units: every state allowed by `fixed`, scored on the unit's clade.
        unit_states: Dict[int, List[Tuple[int, Union[int, float], List[int]]]] = {}
        inside: Dict[int, Dict[int, Union[int, float]]] = {}
        count: Dict[int, Dict[int, int]] = {}
        for r, gi in unit_root.items():
            inner = post[pos[r] - size[r] + 1: pos[r] + 1]
            cons = [(v, m) for v, m in fixed.items() if in_unit[v] == r]
            states, tab, cnt = [], {}, {}
            if size[r] == 1:
                req = cons[0][1] if cons else None
                for state in group_assign[gi]:
                    m = state[0]
                    if req is not None and m != req:
                        continue
                    if sets:
                        states.append((m, 0, [m]))
                    if 0 < tab.get(m, _INF):
                        tab[m], cnt[m] = 0, 1
                    elif 0 == tab[m]:
                        cnt[m] += 1
            else:
                for state in group_assign[gi]:
                    for nid, node in zip(group_leaves[gi], state):
                        lca_maps[nid] = node
                    c = PairwiseRecon._scan(gt_flat, mul_flat, dup_cost, loss_cost, inner,
                                            lca_maps, add_root=False)
                    if any(lca_maps[v] != m for v, m in cons):
                        continue
                    m = lca_maps[r]
                    if sets:
                        states.append((m, c, [lca_maps[v] for v in inner]))
                    if c < tab.get(m, _INF):
                        tab[m], cnt[m] = c, 1
                    elif c == tab[m]:
                        cnt[m] += 1
            if not tab:
                return _INF, 0, None
            unit_states[r], inside[r], count[r] = states, tab, cnt

        def lca(m1: int, m2: int) -> int:
            if m1 == m2:
                return m1
            f, l = fv[m1], fv[m2]
            if f > l:
                f, l = l, f
            k = (l - f + 1).bit_length() - 1
            x, y = rmq[k][f], rmq[k][l - (1 << k) + 1]
            return eul[x] if dep[x] < dep[y] else eul[y]

        def event(m1: int, m2: int) -> Tuple[int, Union[int, float]]:
            m = lca(m1, m2)
            d = nd[m]
            if m == m1 or m == m2:
                c, l1, l2 = dup_cost, nd[m1] - d, nd[m2] - d
            else:
                c, l1, l2 = 0, nd[m1] - d - 1, nd[m2] - d - 1
            if l1 > 0:
                c += loss_cost * l1
            if l2 > 0:
                c += loss_cost * l2
            return m, c

        def table_of(v: int) -> Tuple[Dict[int, Union[int, float]], Dict[int, int]]:
            if active[v] or v in unit_root:
                return inside[v], count[v]
            return {lca_maps[v]: 0}, {lca_maps[v]: 1}

        for u in post:
            if not active[u]:
                continue
            s = cs[u]
            (t1, n1), (t2, n2) = table_of(cf[s]), table_of(cf[s + 1])
            want = fixed.get(u)
            tab, cnt = {}, {}
            for m1, k1 in t1.items():
                for m2, k2 in t2.items():
                    m, c = event(m1, m2)
                    if want is not None and m != want:
                        continue
                    tot = k1 + k2 + c
                    w = n1[m1] * n2[m2]
                    if tot < tab.get(m, _INF):
                        tab[m], cnt[m] = tot, w
                    elif tot == tab[m]:
                        cnt[m] += w
            if not tab:
                return _INF, 0, None
            inside[u], count[u] = tab, cnt

        best: Union[int, float] = _INF
        n_best = 0
        for m, c in inside[root].items():
            c += pen(m)
            if c < best:
                best, n_best = c, count[root][m]
            elif c == best:
                n_best += count[root][m]
        if not sets:
            return fixed_cost + best, n_best, None

        # Outside tables: least cost of everything outside v's subtree, given v's image.
        outside: Dict[int, Dict[int, Union[int, float]]] = {root: {m: pen(m) for m in inside[root]}}
        for u in reversed(post):
            if not active[u]:
                continue
            s = cs[u]
            a, b = cf[s], cf[s + 1]
            (t1, _), (t2, _) = table_of(a), table_of(b)
            want = fixed.get(u)
            oa: Dict[int, Union[int, float]] = {}
            ob: Dict[int, Union[int, float]] = {}
            for m1, k1 in t1.items():
                for m2, k2 in t2.items():
                    m, c = event(m1, m2)
                    if want is not None and m != want:
                        continue
                    o = outside[u].get(m, _INF)
                    if o + k2 + c < oa.get(m1, _INF):
                        oa[m1] = o + k2 + c
                    if o + k1 + c < ob.get(m2, _INF):
                        ob[m2] = o + k1 + c
            outside[a], outside[b] = oa, ob

        images: Dict[int, Set[int]] = {}
        for v in range(n):
            if active[v]:
                images[v] = {m for m, k in inside[v].items() if k + outside[v].get(m, _INF) == best}
            elif in_unit[v] < 0:
                images[v] = {lca_maps[v]}
        for r, states in unit_states.items():
            inner = post[pos[r] - size[r] + 1: pos[r] + 1]
            sets_r = [set() for _ in inner]
            o_r = outside[r]
            for m, c, snap in states:
                if c + o_r.get(m, _INF) == best:
                    for k, img in enumerate(snap):
                        sets_r[k].add(img)
            for k, v in enumerate(inner):
                images[v] = sets_r[k]
        return fixed_cost + best, n_best, images

    def reconcile_dp_map(self, gt_flat: FlatTree, mul_flat: FlatTree, registry: NameRegistry,
                         group_data: GroupData, target_map: Dict[int, List[int]],
                         use_exact: bool = False) -> Tuple[Union[int, float], Map, int]:
        """
        (score, alpha*, number of optimal combinations) without enumerating: alpha* is the
        co-optimal map that reconciler._finalise puts first - the least, in the order of
        (gene node name, image name) pairs - among the SAME maps reconcile_permutation
        scores, and the count is its number of optimal snapshots (len(maps)).

        Greedy in that order: each named gene node takes the least-named image it has in
        some optimal map that agrees with the images already chosen (exact by the outside
        tables, Prop. 8.2); a node with one such image needs no new pass.
        """
        ctx = self._dp_setup(gt_flat, mul_flat, group_data, target_map, use_exact)
        if ctx is None:
            score, maps = self.reconcile_permutation(gt_flat, mul_flat, registry, group_data, target_map,
                                                     retmap=True, use_gray=True, use_exact=use_exact)
            maps.sort(key=map_order_key)
            return score, maps[0], len(maps)

        get_name = registry.get_name
        id_to_name, st_names = gt_flat.node_id_to_name_id, mul_flat.node_to_name_id
        named = sorted((get_name(i), u) for u, i in id_to_name.items() if u < gt_flat.num_nodes)
        image_name = lambda m: get_name(st_names[m])

        score, n_opt, images = self._dp_pass(gt_flat, mul_flat, ctx, None, sets=True)
        fixed: Dict[int, int] = {}
        for _name, u in named:
            choice = images[u]
            if len(choice) == 1:
                fixed[u] = next(iter(choice))
                continue
            fixed[u] = min(choice, key=image_name)
            got, _n, images = self._dp_pass(gt_flat, mul_flat, ctx, fixed, sets=True)
            if got != score:
                raise RuntimeError(f"reconcile_dp_map: constrained optimum {got} != {score}")

        # The leaves are all named, so `fixed` holds the whole map: rescan it and check.
        lca_maps = ctx['lca_maps']
        cs, post = gt_flat.children_start, gt_flat.postorder
        for v in post:
            if cs[v] == cs[v + 1]:
                lca_maps[v] = fixed[v]
        total = PairwiseRecon._scan(gt_flat, mul_flat, self.dup_cost, self.loss_cost, post, lca_maps,
                                    add_root=True)
        if total != score or any(lca_maps[u] != m for u, m in fixed.items()):
            raise RuntimeError(f"reconcile_dp_map: rebuilt map scores {total}, expected {score}")
        return score, self._build_map(gt_flat, mul_flat, lca_maps, registry), n_opt
