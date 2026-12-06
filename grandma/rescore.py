"""
rescore.py - exact global scores for the universes a Split or Mixed run keeps.

WHY
---
Split mode deletes the hybrid clade from the backbone with no placeholder, so every
duplication and loss incident to a gene-tree node that joins inner material to outer
material is dropped from both subproblems (proofs, Prop. 6.1). The sum of subproblem
deltas is therefore a different quantity from the global objective, and ranking universes
by it is a heuristic (Cor. 7.2). This module leaves the SEARCH untouched and re-scores
only the universes that survive it: each one's final MUL-tree is reconciled against the
original, unpartitioned gene trees, which gives the global objective, on the scale of
Serial mode and of GRAMPA (Thm. 6.3).

EXACTNESS
---------
A glued tree names every copy differently (a, a|1.1, ...). Scored with those names, each
copy is its own species, every gene leaf has a single target, and the result is the cost
of one fixed allele map - an upper bound (on the test trees, above the optimum in 70% of
cases). Here the copies are renamed to their species plus one star per earlier copy (a,
a*, a**): build_target_map then lists every copy of a species as a target, every species
with copies is movable (h_clade), and the exact unit states (use_exact) make the result
MP(G, T) for each gene tree. Pinning is not used: it is exact only for one donor with two
copies (Thm. 2.7), and a glued tree has many.

The sweep cannot do this: it scores many placements of ONE donor on a singly-labelled
backbone, and a glued universe is one fully specified MUL-tree with many events.

COST
----
One MUL-tree reconciliation per universe. A universe can duplicate many species, so the
number of allele assignments per gene tree is measured first (gene_workloads). The run's
engine decides how each gene tree is solved (dp_work_for): engine 'routed' enumerates those
with at most 2^AUTO_ENUM_WORK assignments and solves the rest by dynamic programming,
which is polynomial (proofs, Prop. 3.3); any other engine with DP scores (including default
'mswdp' and 'dp') solves all of them by the DP; without DP scores every gene tree is enumerated. Only enumerated gene trees are
held to the ceiling: a universe above it is reported as skipped rather than scored (never
treated as zero-improvement). The score is the same whichever way a gene tree is solved.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ete3 import Tree

from .config import AUTO_ENUM_WORK
from .core import PairwiseRecon, compute_groups
from .models import GroupData, SmrtTree, MulTree, NameRegistry, MAXIMAL_RULE

# Allele assignments per enumerated gene tree, log2, above which a universe is not re-scored.
MAX_LOG2_ASSIGNMENTS = 20.0


def dp_work_for(tcf) -> Optional[float]:
    """The run's engine, for exact scores: gene trees with more than 2^dp_work allele
    assignments are solved by the DP. AUTO_ENUM_WORK under engine 'routed', every gene tree
    (-1) under any other engine with DP scores (including 'mswdp', 'dp', --optim bit 16),
    none (None) without them."""
    if getattr(tcf, 'auto_route', False):
        return AUTO_ENUM_WORK
    return -1.0 if tcf.use_dp else None


@dataclass
class ExactUniverse:
    """One surviving universe with both scores attached."""
    states: Set[str]
    lineage: str
    heuristic_delta: float          # sum of per-subproblem deltas (the search objective)
    exact_score: Optional[float]    # MP of its final MUL-tree vs the ORIGINAL gene trees
    exact_delta: Optional[float]    # exact_score - input_score (negative = improvement)
    n_events: int
    skipped: Optional[str] = None   # why it was not re-scored, if it was not
    tree: Optional[SmrtTree] = None

    @property
    def rank_key(self) -> float:
        # Unscored universes sort last, never as zero-improvement.
        return self.exact_delta if self.exact_delta is not None else float('inf')


# ----------------------------------------------------------------------------------------
# Exact score of one MUL-tree
# ----------------------------------------------------------------------------------------

def star_tagged(tree: SmrtTree) -> Tuple[SmrtTree, List[str], int]:
    """
    The pure-labelled MUL-tree of `tree`, its k-th copy of species x named x + '*' * k,
    internal nodes unnamed. Returns (tree, species with more than one copy, max copies).
    """
    t = Tree(tree.ete_tree.write(format=9), format=9) if isinstance(tree, SmrtTree) else tree.copy()
    seen: Counter = Counter()
    for leaf in t.iter_leaves():
        pure = leaf.name.split('|', 1)[0].replace('*', '')
        leaf.name = pure + '*' * seen[pure]
        seen[pure] += 1
    for n in t.traverse():
        if not n.is_leaf():
            n.name = ''
    duplicated = sorted(sp for sp, c in seen.items() if c > 1)
    return SmrtTree(tree_obj=t), duplicated, max(seen.values()) if seen else 1


def gene_workloads(tagged: SmrtTree, duplicated: List[str], c_max: int,
                   gene_trees: Dict[int, SmrtTree], registry: NameRegistry,
                   rule: Any = MAXIMAL_RULE) -> Dict[int, Tuple[GroupData, float]]:
    """Each gene tree's units against the star-tagged MUL-tree, unpinned, and log2 of its
    number of allele assignments (exact unit states)."""
    from .ops import log2_combinations
    mul = MulTree(mt=tagged, h_clade=duplicated)
    out: Dict[int, Tuple[GroupData, float]] = {}
    for g, gt in gene_trees.items():
        gd = compute_groups(gt, mul, registry, set(), [], rule=rule)
        amb = gd.ambiguous_groups
        out[g] = (gd, log2_combinations(len(amb), sum(1 for u in amb if len(u) > 1), c_max, True))
    return out


def exact_gene_costs(tree: SmrtTree, gene_trees: Dict[int, SmrtTree], registry: NameRegistry,
                     dup_cost: float, loss_cost: float, rule: Any = MAXIMAL_RULE, use_gray: bool = True,
                     max_log2: Optional[float] = MAX_LOG2_ASSIGNMENTS,
                     dp_work: Optional[float] = None) -> Tuple[Optional[Dict[int, float]], str]:
    """
    MP of every gene tree against the MUL-tree `tree` (unweighted; proofs Thm. 6.3).
    Returns ({gene tree id: cost}, "") or (None, reason) when an enumerated gene tree is
    above the workload ceiling. Gene trees with more than 2^dp_work allele assignments
    are solved by the DP (Prop. 3.3), the others enumerated; dp_work None enumerates all
    (see dp_work_for). The gene trees must have been loaded with `registry`.
    """
    tagged, duplicated, c_max = star_tagged(tree)
    tagged.make_lca(registry)
    for gt in gene_trees.values():
        gt.make_flat(registry)
    units = gene_workloads(tagged, duplicated, c_max, gene_trees, registry, rule)
    # The DP needs a binary gene tree; any other is enumerated, under the ceiling.
    by_dp = {g for g, (_gd, work) in units.items()
             if dp_work is not None and work > dp_work and PairwiseRecon._dp_shape(gene_trees[g].flat_tree)}
    if max_log2 is not None:
        work = max((w for g, (_gd, w) in units.items() if g not in by_dp), default=0.0)
        if work > max_log2:
            return None, f"2^{work:.1f} allele assignments for one gene tree (copies up to {c_max})"

    pr = PairwiseRecon(dup_cost, loss_cost, True)
    target_map = pr.build_target_map(tagged.flat_tree, registry)
    costs: Dict[int, float] = {}
    for g, gt in gene_trees.items():
        gd = units[g][0]
        if g in by_dp:
            costs[g] = pr.reconcile_dp(gt.flat_tree, tagged.flat_tree, gd, target_map, use_exact=True)
        else:
            costs[g], _ = pr.reconcile_permutation(gt.flat_tree, tagged.flat_tree, registry, gd, target_map,
                                                   retmap=False, use_gray=use_gray, use_exact=True)
    return costs, ""


def exact_score(tree: SmrtTree, gene_trees: Dict[int, SmrtTree], registry: NameRegistry,
                dup_cost: float, loss_cost: float, weights: Optional[Dict[int, float]] = None,
                rule: Any = MAXIMAL_RULE, use_gray: bool = True,
                max_log2: Optional[float] = MAX_LOG2_ASSIGNMENTS,
                dp_work: Optional[float] = None) -> Tuple[Optional[float], str]:
    """The weighted sum of exact_gene_costs: (score, "") or (None, reason)."""
    costs, why = exact_gene_costs(tree, gene_trees, registry, dup_cost, loss_cost, rule, use_gray, max_log2,
                                  dp_work)
    if costs is None:
        return None, why
    return round(sum(c * (weights or {}).get(g, 1.0) for g, c in costs.items()), 3), ""


# ----------------------------------------------------------------------------------------
# Re-ranking the universes of a run
# ----------------------------------------------------------------------------------------

def rescore_universes(fm, tcf, split_root: Optional[Tuple[int, int]], top_k: int,
                      gene_ids: Optional[Set[int]] = None,
                      max_log2: float = MAX_LOG2_ASSIGNMENTS) -> List[ExactUniverse]:
    """
    Re-rank the best `top_k` universes of a run (by the search's delta sum) by the exact
    score of their final trees against the ORIGINAL gene trees - those kept at the root
    task (`gene_ids`), reloaded from the run's input so the split partitions cannot have
    touched them. Returns the universes best first: scored ones by exact score, skipped
    ones last with the reason.

    fm   the run's FlowManager (universes, glue, serial trees)
    tcf  the run's TaskConfig (inputs, weights, unit rule, quota)
    """
    from .ops import TreeLoader
    from .logger import GranLogger

    log = fm.logger
    log.title_banner("Exact re-scoring of the surviving universes")

    fm.tracker.build_virtual_graph(fm.ctx.history)
    universes, _memo = fm.navigator.compute_all_universes(start_node="S0")
    valid = sorted((u for u in universes if u[0] != float('inf')), key=lambda u: u[0])[:top_k]
    if not valid:
        log.log("No universe to re-score.", 'w')
        return []

    # The original inputs, loaded exactly as the run loaded them (so gene-tree ids match),
    # with a registry of their own. The loader's side files (repaired trees, quotas) go to a
    # temporary folder: the run's own copies stay as the run wrote them.
    import tempfile
    registry = NameRegistry()
    with tempfile.TemporaryDirectory() as tmp:
        quiet_tcf = tcf.update(output_dir=Path(tmp))
        st = TreeLoader.spec_tree(quiet_tcf, GranLogger.dummy(), root_str=fm.ctx.root_spec)
        gts = TreeLoader.gene_trees(quiet_tcf, GranLogger.dummy(), st, registry=registry)
    if gene_ids is not None:
        gts = {g: t for g, t in gts.items() if g in gene_ids}
    weights = {g: (t.Q if tcf.quota_gts == 'harmonic' else 1.0) for g, t in gts.items()}
    dup_cost, loss_cost = tcf.weights

    st.make_lca(registry)
    pr = PairwiseRecon(dup_cost, loss_cost, True)
    input_score = 0.0
    for g, gt in gts.items():
        gt.make_flat(registry)
        input_score += pr.reconcile_sl(gt.flat_tree, st.flat_tree, registry=registry)[0] * weights[g]
    input_score = round(input_score, 3)
    log.log(f"Re-scoring the best {len(valid)} of {len(universes)} universes against the "
            f"{len(gts)} original gene trees; the input tree scores {input_score}.", 'i')

    nodes = fm.tracker.state['nodes']
    out: List[ExactUniverse] = []
    for k, (delta, states, lineage) in enumerate(valid):
        states = set(states)
        n_events = sum(1 for s in states if s != "S0")
        u = ExactUniverse(states, lineage, float(delta), None, None, n_events)
        out.append(u)
        flat_hist = fm.navigator._flatten_history(states, nodes)
        try:
            tree = fm.universe_tree(states, flat_hist, split_root)
        except Exception as e:                  # a malformed universe must not kill the run
            u.skipped = f"its tree could not be built: {e}"
            continue
        if tree is None:
            u.skipped = "its tree is not in memory"
            continue
        u.tree = tree
        # The unit rule changes speed only under exact states (Cor. 2.6): the coarsest is used.
        score, why = exact_score(tree, gts, registry, dup_cost, loss_cost, weights,
                                 rule=MAXIMAL_RULE, use_gray=tcf.use_gray, max_log2=max_log2,
                                 dp_work=dp_work_for(tcf))
        if score is None:
            u.skipped = why
            continue
        u.exact_score = score
        u.exact_delta = round(score - input_score, 3)

    out.sort(key=lambda u: u.rank_key)
    report_rescoring(log, out, input_score)
    return out


def report_rescoring(log, results: List[ExactUniverse], input_score: float) -> None:
    """The exact ranking beside the search's, and whether they agree on the best."""
    scored = [u for u in results if u.exact_delta is not None]
    for u in results:
        if u.skipped:
            log.log(f"Not re-scored ({u.skipped}): {u.lineage[:80]}", 'w')
    if not scored:
        log.log("No universe could be re-scored exactly; the search's choice stands.", 'w')
        return
    log.log(f"{'rank':>4} {'events':>7} {'search delta':>13} {'exact delta':>12} {'exact score':>12}   lineage", 'i')
    for r, u in enumerate(scored, 1):
        log.log(f"{r:>4} {u.n_events:>7} {u.heuristic_delta:>13.2f} {u.exact_delta:>12.2f} "
                f"{u.exact_score:>12.2f}   {u.lineage[:60]}", 'i')
    best_search = min(scored, key=lambda u: u.heuristic_delta)
    if best_search is not scored[0]:
        log.log("The search's delta sum and the exact score pick different best universes; the exact "
                "one is kept (proofs, Prop. 6.1 and Cor. 7.2).", 'w')
    else:
        log.log("The search's delta sum and the exact score agree on the best universe.", 'i')
