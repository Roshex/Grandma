"""
compound_additivity.py - does accepting several events per inference make sense?

THE QUESTION
------------
Both iterative modes currently accept ONE event per inference. Accepting k of them at
once would cut the number of iterations by k, which compounds in Full mode (the species
tree grows every iteration, so later iterations are the expensive ones) and widens the
fan-out in Split mode. The catch is that the acceptance rule would be applied to each
event's INDIVIDUAL score improvement

        d(e) = score(S) - score(S + e)

while what actually justifies accepting a set E is the JOINT improvement

        d(E) = score(S) - score(S + E)      where S + E applies every event in E.

These agree only if the events are independent. Two ways they do not:

  SUB-ADDITIVE   two events explaining the SAME gene-tree conflict. Each looks excellent
                 alone; together the second adds almost nothing, because the first has
                 already absorbed the signal. Accepting both inflates the network with an
                 event the data never supported. This is the dangerous case, and it is
                 common exactly where batching is tempting - a clade with messy paralogy
                 generates many plausible placements that all soak up the same conflict.

  SUPER-ADDITIVE two events that only make sense jointly: neither clears the threshold
                 alone, both together would. Sequential greedy misses both. Finding this
                 often would be an argument FOR beam search rather than for batching.

There is no monotonicity to lean on: a graft inserts a node above its target, which adds
losses wherever no gene copy uses the new copy, so d(E) can even fall below max_e d(e).
Whether the SECOND event earns its keep is an empirical question. Hence this experiment.

WHAT IT DOES
------------
1. One ordinary single-event scan; keep the top-k candidates by score.
2. Per-gene-tree score vectors for those candidates, so each candidate gets a SUPPORT
   VECTOR d_G(e) = cost_G(S) - cost_G(S + e): which gene trees it actually explains.
3. Cluster the candidates: topological overlap OR correlated support puts two candidates
   in the same cluster, i.e. they are rival explanations rather than separate events.
4. Enumerate combinations taking at most one candidate per cluster, capped, and score
   each COMPOUND MUL-TREE (see the naming note below) with the ordinary engine.
5. Report d(E) against sum_e d(e) per combination, classified additive / sub / super.

NAMING
------
A "multi-MT" in GRANDMA is one donor clade grafted at SEVERAL targets - a single event
with more than two copies. That is NOT what this script builds. Here a COMPOUND MUL-TREE
carries several DISTINCT events (different donors, different targets) applied one after
another. Compound is used throughout to keep the two apart.

USAGE
-----
    python -m grandma.compound_additivity --st st.tre --gts gts.tre --out exp/ \
        [--top-k 8] [--max-events 3] [--max-combos 60] [--support-corr 0.5] [--marginals]

Nothing here writes into the normal output pathway; it is a read-only probe that reuses
the production loaders, MUL-tree builder, grouping and reconciliation engine.

SCORES
------
Phase 1 ranks the candidates with the ordinary pipeline. Every score that is COMPARED
(the input tree, each candidate alone, each compound set, each prefix of the marginal
chain) is then the exact MP of that MUL-tree, grandma.rescore.exact_gene_costs: all
copies movable, exact unit states, no pinning. A compound tree has several donors, which
the pipeline's grouping (one donor clade, its pinning) does not describe, and comparing a
joint score with single scores is only meaningful on one scale.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .config import TaskConfig, ENGINES, DEFAULT_ENGINE, NO_CAP
from .logger import GranLogger
from .models import SmrtTree, NameRegistry
from .ops import TreeLoader, GeneTreeManager, MulTreeManager
from .reconcile import Reconciler
from .rescore import exact_gene_costs, dp_work_for
from .parallel import WorkPool


# ==========================================================================
# Candidate bookkeeping
# ==========================================================================

@dataclass
class Candidate:
    """One single-event MUL-tree from the ordinary scan."""
    idx: int                                  # index in the scan's MUL-tree dict
    h1_name: str                              # donor clade
    hx_names: List[str]                       # target(s); >1 means a multi-copy MT
    score: float                              # total score of S + e
    delta: float = 0.0                        # score(S) - score(S + e)
    support: Dict[int, float] = field(default_factory=dict)   # gene tree -> per-tree delta
    h1_leaves: Set[str] = field(default_factory=set)          # pure names under the donor
    hx_leaves: Set[str] = field(default_factory=set)          # pure names under the targets

    @property
    def label(self) -> str:
        return f"{self.h1_name}->{'+'.join(self.hx_names)}"


@dataclass
class CompoundResult:
    labels: List[str]
    joint_delta: float
    sum_deltas: float
    max_delta: float
    marginal: List[float]           # marginal gain of each event, in acceptance order
    n_events: int

    @property
    def ratio(self) -> float:
        return self.joint_delta / self.sum_deltas if self.sum_deltas else float('nan')

    def verdict(self, tol: float = 0.02) -> str:
        if self.sum_deltas <= 0:
            return "degenerate"
        r = self.ratio
        if r > 1 + tol:
            return "SUPER-additive"
        if r < 1 - tol:
            return "sub-additive"
        return "additive"


# ==========================================================================
# Independence tests
# ==========================================================================

def topologically_disjoint(a: Candidate, b: Candidate) -> bool:
    """
    Necessary condition for two events to be applied independently.

    Rejects any overlap between the four clades involved. Overlap means (i) grafting one
    changes where the other's donor or target sits, so the pair is order-dependent rather
    than independent, and (ii) the second graft would have to choose between duplicated
    copies of a name, which is ambiguous. Both are exactly the dependence this experiment
    is trying to exclude, so the test is deliberately strict.
    """
    a_all = a.h1_leaves | a.hx_leaves
    b_all = b.h1_leaves | b.hx_leaves
    return not (a_all & b_all)


def support_correlation(a: Candidate, b: Candidate) -> float:
    """
    Cosine similarity of the two support vectors over the gene trees they explain.

    Two candidates whose supports are disjoint are explaining different data; two whose
    supports are highly correlated are rival explanations of the same conflict. Only
    positive contributions count: a gene tree made WORSE by a candidate says nothing
    about whether the two events explain the same thing.

    NOTE this is evidence, not proof. A gene tree unaffected by e2 alone can become
    affected once e1 has changed where its copies map. Support disjointness is used to
    PROPOSE a batch; the joint reconciliation in phase 4 is what decides it.
    """
    keys = set(a.support) | set(b.support)
    num = sum(max(0.0, a.support.get(k, 0.0)) * max(0.0, b.support.get(k, 0.0)) for k in keys)
    na = sum(max(0.0, v) ** 2 for v in a.support.values()) ** 0.5
    nb = sum(max(0.0, v) ** 2 for v in b.support.values()) ** 0.5
    return num / (na * nb) if na and nb else 0.0


def cluster_candidates(cands: Sequence[Candidate], corr_thresh: float,
                       logger: GranLogger) -> List[List[Candidate]]:
    """
    Group rival candidates. Two candidates are linked when they overlap topologically OR
    their supports correlate above `corr_thresh`; clusters are the connected components.

    Linking is transitive by construction (connected components), which is conservative:
    it can merge two genuinely independent events through a third that overlaps both.
    That errs toward proposing FEWER compound sets, which is the safe direction for an
    experiment about whether compound sets are sound.
    """
    n = len(cands)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(n):
        for j in range(i + 1, n):
            overlap = not topologically_disjoint(cands[i], cands[j])
            corr = support_correlation(cands[i], cands[j])
            if overlap or corr >= corr_thresh:
                union(i, j)

    groups: Dict[int, List[Candidate]] = {}
    for i, c in enumerate(cands):
        groups.setdefault(find(i), []).append(c)

    clusters = sorted(groups.values(), key=lambda g: -max(c.delta for c in g))
    logger.log(f"Clustered {n} candidates into {len(clusters)} cluster(s): "
               f"sizes {[len(c) for c in clusters]}", 'i')
    return clusters


# ==========================================================================
# Compound MUL-tree construction
# ==========================================================================

def build_compound_mt(st: SmrtTree, events: Sequence[Candidate]) -> Optional[SmrtTree]:
    """
    Apply several DISTINCT events to one species tree, in sequence.

    Each event is a donor clade grafted above its target(s), which is what
    to_multi_mul_tree already does for ONE event; applying it repeatedly is only valid
    because the events were screened for topological disjointness, so every name the next
    event needs is still unique in the tree.

    Two hazards the sequential application has to handle:

      * to_multi_mul_tree tags copies with '*', '**', ... per CALL, so two events would
        both produce a graft point named '<P*>'. Duplicate internal names break the name
        registry and the LCA maps, so each graft point is renamed to a unique '<C{i}>'.
      * the copied LEAVES are tagged the same way ('x*'), but since the donor clades are
        disjoint those names cannot collide across events.

    Returns None if any graft fails, which is treated as "this combination is not
    constructible" rather than as an error.
    """
    current = st
    for i, ev in enumerate(events):
        before = {n.name for n in current.ete_tree.traverse()}
        new_mt, _h1, _hx = current.to_multi_mul_tree(ev.h1_name, list(ev.hx_names))
        if new_mt is None:
            return None

        # Uniquify the graft points this event just created.
        for node in new_mt.ete_tree.traverse():
            if node.name not in before and node.name.startswith("<P"):
                node.name = f"<C{i}_{node.name[1:]}"
        new_mt.refresh()
        current = new_mt
    return current


# ==========================================================================
# The experiment
# ==========================================================================

class CompoundAdditivityExperiment:

    def __init__(self, tcf: TaskConfig, logger: GranLogger, n_procs: int = 1) -> None:
        self.tcf = tcf
        self.logger = logger
        self.n_procs = n_procs
        self.registry = NameRegistry()

    # ---------------------------------------------------------------- setup
    def _load(self) -> bool:
        self.st = TreeLoader.spec_tree(self.tcf, self.logger)
        if not self.st:
            return False
        self.gene_trees = TreeLoader.gene_trees(self.tcf, self.logger, self.st,
                                                registry=self.registry)
        if not self.gene_trees:
            return False

        self.pool = WorkPool(self.n_procs, spill_dir=self.tcf.pickle_dir,
                             logger=self.logger, name=self.tcf.run_prefix)
        self.mul_mgr = MulTreeManager(self.tcf, self.st, self.logger)
        self.reconciler = Reconciler(self.tcf, self.logger, self.n_procs,
                                     pickle_action='clean', to_map=True, pool=self.pool)
        self.gene_mgr = GeneTreeManager(self.tcf, self.logger, self.n_procs,
                                        pickle_action='clean', pool=self.pool)
        return True

    def _exact(self, tree: SmrtTree) -> Optional[Dict[int, float]]:
        """Exact per-gene-tree costs of one MUL-tree (None above the workload ceiling)."""
        costs, why = exact_gene_costs(tree, self.gene_trees, self.registry, *self.tcf.weights,
                                      use_gray=self.tcf.use_gray, dp_work=dp_work_for(self.tcf))
        if costs is None:
            self.logger.log(f"Not scored: {why}.", 'w')
        return costs

    def _leaf_sets(self, node_name: str) -> Set[str]:
        node = self.st.get_node(node_name)
        if node is None:
            return set()
        return {l.pure for l in node.iter_leaves()} if not node.is_leaf() else {node.pure}

    # ------------------------------------------------- phase 1: single scan
    def scan(self, top_k: int) -> List[Candidate]:
        """Single-event scan: uses MultiTargetSweepDP (mswdp, delayed MT construction) when
        selected, or falls back to build/cull/reconcile for explicit --optim pairwise scans."""
        self.logger.log("Phase 1: single-event scan.", 'i')
        if self.tcf.engine == 'mswdp':
            mt_space, _h1, _h2, _pl = self.mul_mgr.index('ignore', False, False, sweep_mode=True)
            if not mt_space or not mt_space[0]:
                return []
            meta = mt_space[0]
            res = self.reconciler.run_mswdp(
                mt_space, self.st, self.gene_trees, self.registry, self.gene_mgr, self.mul_mgr,
            )
            if res is None:
                return []
            score_by_idx = dict(res.sorted_scores)
            ranked = sorted((i for i in score_by_idx if i != 0), key=lambda i: score_by_idx[i])
            keep = ranked[:top_k]
            mul_trees = dict(res.mul_trees)
            missing = [i for i in keep if i not in mul_trees]
            if missing:
                self.mul_mgr.build(meta, mul_trees=mul_trees, keep=missing, label='top-k ')
            self.mul_trees = mul_trees
        else:
            mul_trees, _h1, _h2, _pl = self.mul_mgr.index('ignore', False, False)
            if not mul_trees:
                return []
            self.mul_trees = mul_trees

            if not self.gene_mgr.cull(mul_trees, self.gene_trees, self.registry):
                return []
            self.reconciler.rep_of = self.gene_mgr.rep_of
            scores, _ = self.reconciler.recon_all(mul_trees, self.gene_trees, self.registry,
                                                  retmap=False)
            score_by_idx = dict(scores)
            ranked = sorted((i for i in score_by_idx if i != 0), key=lambda i: score_by_idx[i])
            keep = ranked[:top_k]

        # From here on, every compared score is exact (see SCORES in the module docstring).
        base = self._exact(self.st)
        if base is None:
            return []
        self.base_costs = base
        self.st_score = float(sum(base.values()))

        cands: List[Candidate] = []
        for i in keep:
            md = mul_trees[i]
            h1 = md.h1_node.name if md.h1_node else "?"
            # the targets: the sisters of the grafted copies (hx_nodes are the copies)
            hx = [md.mt.get_sis(n).name for n in md.hx_nodes] if md.hx_nodes else []
            costs = self._exact(md.mt)
            if costs is None:
                continue
            c = Candidate(idx=i, h1_name=h1, hx_names=hx, score=float(sum(costs.values())))
            c.delta = self.st_score - c.score
            c.support = {g: float(base[g] - costs[g]) for g in costs}
            c.h1_leaves = self._leaf_sets(h1)
            c.hx_leaves = set().union(*[self._leaf_sets(n) for n in hx]) if hx else set()
            cands.append(c)

        self.logger.log(f"Input tree scores {self.st_score:.3f}; kept top {len(cands)} "
                        f"of {len(ranked)} candidates "
                        f"(best delta {max((c.delta for c in cands), default=0):.3f}).", 'i')
        return cands

    # --------------------------------------------- phase 2: support vectors
    def add_support(self, cands: List[Candidate]) -> None:
        """
        Per-gene-tree deltas for the shortlist: already computed in scan(), from the exact
        per-gene-tree costs of the input tree and of each candidate.
        """
        self.logger.log("Phase 2: per-gene-tree support vectors (from the exact costs).", 'i')

    # ------------------------------------------- phase 3+4: compound scoring
    def compounds(self, clusters: List[List[Candidate]], max_combos: int,
                  max_events: int) -> List[Tuple[Tuple[Candidate, ...], int]]:
        """
        One candidate per cluster, capped.

        With clusters of sizes 3 and 2 this is the full 3 x 2 = 6 cross product, which is
        the point: rival members of a cluster may pair differently with rivals of another,
        so taking only the best member of each would not test the interaction. The cap
        keeps that from exploding when there are many clusters.
        """
        usable = [c for c in clusters if c][:max_events]
        if len(usable) < 2:
            self.logger.log("Fewer than two independent clusters; nothing to compound.", 'w')
            return []

        combos: List[Tuple[Candidate, ...]] = []
        for r in range(2, len(usable) + 1):
            for chosen in itertools.combinations(range(len(usable)), r):
                for pick in itertools.product(*[usable[i] for i in chosen]):
                    # Re-check pairwise disjointness: clustering links rivals, but two
                    # members of DIFFERENT clusters can still overlap if they were linked
                    # only through support correlation.
                    if all(topologically_disjoint(a, b)
                           for a, b in itertools.combinations(pick, 2)):
                        combos.append(pick)
        combos.sort(key=lambda p: -sum(c.delta for c in p))
        if len(combos) > max_combos:
            self.logger.log(f"{len(combos)} constructible combinations; scoring the "
                            f"{max_combos} with the largest summed delta.", 'w')
            combos = combos[:max_combos]

        self.logger.log(f"Phase 3+4: building and scoring {len(combos)} compound MUL-trees.", 'i')
        self.compound_scores: Dict[int, float] = {}
        self.compound_base = self.st_score
        index_of: List[Tuple[Tuple[Candidate, ...], int]] = []
        for pick in combos:
            mt = build_compound_mt(self.st, pick)
            if mt is None:
                self.logger.log(f"Could not build {[c.label for c in pick]}; skipped.", 'w')
                continue
            costs = self._exact(mt)
            if costs is None:
                continue
            idx = len(index_of) + 1
            self.compound_scores[idx] = float(sum(costs.values()))
            index_of.append((pick, idx))
        return index_of

    # -------------------------------------------------- marginal acceptance
    def marginal_chain(self, pick: Sequence[Candidate]) -> List[float]:
        """
        Marginal gain of each event when added in descending-delta order.

        This is the quantity a batch acceptance rule would have to test: an event earns
        its place by what it adds ON TOP of the ones already accepted, not by what it is
        worth alone. Costs one reconciliation per prefix, i.e. len(pick) single MUL-tree
        scorings - about 1/N^2 of the scan that produced the candidates.
        """
        order = sorted(pick, key=lambda c: -c.delta)
        chain, prev = [], self.st_score
        for r in range(1, len(order) + 1):
            mt = build_compound_mt(self.st, order[:r])
            costs = self._exact(mt) if mt is not None else None
            if costs is None:
                return []
            cur = float(sum(costs.values()))
            chain.append(prev - cur)
            prev = cur
        return chain

    # --------------------------------------------------------------- report
    def run(self, top_k: int, max_combos: int, max_events: int, corr_thresh: float,
            with_marginals: bool) -> List[CompoundResult]:
        try:
            return self._run(top_k, max_combos, max_events, corr_thresh, with_marginals)
        finally:                                  # every exit, early returns and errors included
            pool = getattr(self, 'pool', None)
            if pool is not None:
                pool.cleanup()

    def _run(self, top_k: int, max_combos: int, max_events: int, corr_thresh: float,
             with_marginals: bool) -> List[CompoundResult]:
        if not self._load():
            return []
        cands = self.scan(top_k)
        if len(cands) < 2:
            self.logger.log("Fewer than two candidates; nothing to test.", 'w')
            return []
        self.add_support(cands)
        clusters = cluster_candidates(cands, corr_thresh, self.logger)
        pairs = self.compounds(clusters, max_combos, max_events)

        out: List[CompoundResult] = []
        for pick, idx in pairs:
            joint = self.compound_base - float(self.compound_scores[idx])
            res = CompoundResult(
                labels=[c.label for c in pick],
                joint_delta=joint,
                sum_deltas=sum(c.delta for c in pick),
                max_delta=max(c.delta for c in pick),
                marginal=self.marginal_chain(pick) if with_marginals else [],
                n_events=len(pick),
            )
            # Not an error: grafts add losses, so the set can do worse than its best member.
            if res.joint_delta < res.max_delta - 1e-6:
                self.logger.log(f"{res.labels}: joint {res.joint_delta:.3f} < best single "
                                f"{res.max_delta:.3f} - the other event(s) cost more than they "
                                f"explain on top of it.", 'i')
            out.append(res)

        out.sort(key=lambda r: -r.joint_delta)
        self._report(out)
        return out

    def _report(self, results: List[CompoundResult]) -> None:
        if not results:
            self.logger.log("No compound sets were scored.", 'w')
            return
        counts = {"additive": 0, "sub-additive": 0, "SUPER-additive": 0, "degenerate": 0}
        for r in results:
            counts[r.verdict()] += 1

        print("\n" + "=" * 96)
        print(f"{'events':<44} {'joint':>9} {'sum':>9} {'ratio':>7} {'verdict':>15}")
        print("-" * 96)
        for r in results:
            lab = " + ".join(r.labels)
            if len(lab) > 43:
                lab = lab[:40] + "..."
            print(f"{lab:<44} {r.joint_delta:>9.2f} {r.sum_deltas:>9.2f} "
                  f"{r.ratio:>7.2f} {r.verdict():>15}")
            if r.marginal:
                print(f"{'':<44} marginals: " +
                      ", ".join(f"{m:.2f}" for m in r.marginal))
        print("-" * 96)
        total = len(results)
        for k, v in counts.items():
            if v:
                print(f"  {k:<15} {v:>4} / {total}  ({100*v/total:.0f}%)")
        print("=" * 96)
        print("""
How to read this:
  additive        joint ~= sum. Accepting the set in one inference is sound; batching
                  would save iterations at no cost in accuracy.
  sub-additive    joint << sum. The events explain the same conflict; a batch rule keyed
                  on individual deltas would over-reticulate. Batching needs the marginal
                  test, not the individual one.
  SUPER-additive  joint > sum. Sequential greedy is missing joint optima - an argument
                  for beam search rather than for batching.

The `marginals` line is what a batch acceptance rule would actually test: each event's
gain on top of those already accepted; each would have to pass the acceptance cutoff.
""")


# ==========================================================================
# CLI
# ==========================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Test whether co-accepted polyploidy events combine additively.")
    ap.add_argument('--st', required=True, help="species tree (Newick)")
    ap.add_argument('--gts', required=True, help="gene trees (Newick, one per line)")
    ap.add_argument('--out', required=True, help="output/working directory")
    ap.add_argument('--top-k', type=int, default=8,
                    help="candidates carried from the scan (default 8)")
    ap.add_argument('--max-events', type=int, default=3,
                    help="most events per compound set (default 3)")
    ap.add_argument('--max-combos', type=int, default=60,
                    help="cap on compound sets scored (default 60)")
    ap.add_argument('--support-corr', type=float, default=0.5,
                    help="support cosine above which two candidates are rivals (default 0.5)")
    ap.add_argument('--marginals', action='store_true',
                    help="also compute each event's marginal gain (adds one "
                         "reconciliation per event per set)")
    ap.add_argument('--procs', type=int, default=1)
    ap.add_argument('--engine', type=str, default=DEFAULT_ENGINE, choices=list(ENGINES),
                    help="engine for the phase-1 scan and exact scores (default mswdp)")
    ap.add_argument('--optim', type=int, default=None,
                    help="developer --optim override for the phase-1 scan (replaces --engine)")
    ap.add_argument('--json', help="also write the results as JSON here")
    args = ap.parse_args(argv)

    # TaskConfig is a dataclass; only the fields this probe needs are set, everything
    # else keeps its default. The scan uses nesting 'ignore' (Candidate scan) so that
    # "one event" means one graft - multi-target MTs are a different question.
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.optim is not None:
        optim, engine, auto_route, group_cap = args.optim, 'custom', False, 15
    else:
        engine = args.engine
        optim, use_cap, auto_route = ENGINES[engine]
        group_cap = 15 if use_cap else NO_CAP
    tcf = TaskConfig(st=args.st, gts=args.gts, output_dir=out, n_best=args.top_k,
                     optim=optim, engine=engine, auto_route=auto_route, group_cap=group_cap)
    logger = GranLogger(out / "compound_additivity.log", verbosity=3)
    exp = CompoundAdditivityExperiment(tcf, logger, n_procs=args.procs)
    results = exp.run(args.top_k, args.max_combos, args.max_events,
                      args.support_corr, args.marginals)

    if args.json and results:
        with open(args.json, 'w') as f:
            json.dump([{
                'events': r.labels, 'joint_delta': r.joint_delta,
                'sum_deltas': r.sum_deltas, 'ratio': r.ratio,
                'marginal': r.marginal, 'verdict': r.verdict(),
            } for r in results], f, indent=2)
    return 0 if results else 1


if __name__ == '__main__':
    sys.exit(main())
