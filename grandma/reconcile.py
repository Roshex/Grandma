import pickle
from pathlib import Path
from typing import TYPE_CHECKING, List, Dict, Tuple, Union, Optional, Set, Sequence, Iterator, Any, Callable

from .config import TaskConfig, NO_CAP, AUTO_ENUM_WORK, MAP_OVERHEAD_ENUM, MAP_OVERHEAD_DP
from .logger import GranLogger
from .models import SmrtTree, MulTree, FlatTree, NameRegistry, ReconResult, TaskResult
from .ops import plan_dedup
from .parallel import WorkPool, _USE_FORK

if TYPE_CHECKING:            # annotations only - never imported at run time
    from .ops import GeneTreeManager, MulTreeManager

# NOTE ON IMPORTS: core / numpy / scipy / matplotlib are imported lazily inside the
# functions that need them. Under the 'spawn' start method (Windows) every worker
# re-imports this module, so keeping heavy third-party imports out of module scope directly
# reduces worker start-up time.

# NOTE ON SCORING: canon_sig hashes topology + leaf species only.
# So two members of a class can differ in:
# per-gene-tree quantity                differs within a class?     enters the score?
# gene-copy names (g17_Ath vs g92_Ath)	yes	                        no — _scan uses node ids / species ids
# branch lengths	                    yes	                        no
# support values → Q	                yes                         yes — a weight
# GroupData (units, fixed/ambiguous)	no — isomorphism-invariant	yes
# the reconciliation score itself	    no	                        —
# The score is a function of topology and species alone, so score(g) = score(rep)
# for every member. The total is therefore:
# sum_g(score(g) * weight(g)) = sum_cls(score(rep) * sum_g_of_cls(weight(g)))
# _dedup_views builds the inner sum, so support-driven weight differences are
# preserved exactly!
# This is safe always because if retmap is True, rep_of is forced empty and the identity
# partition is used, so every gene tree is scored individually. Also, cap filter is
# class-unifrom (a class is either wholly present or wholly absent). Any Q based-filtering
# MUST be applied before dedup / capping, so the weight sums are correct (currently not used).

# --------------------------------------------------------------------------
# MODULE SWITCHES
# --------------------------------------------------------------------------

# If a gene-tree species has no counterpart in the MUL-tree we raise instead of
# silently mapping it to node 0 (the root), which used to inflate losses invisibly.
# Should always be True!
STRICT_TARGETS = True

# 'first valley' definition, shared by the KDE and the Hanning fallback so that the
# --cutoff fvall / --nbest -1 semantics do not depend on whether SciPy is installed.
#   True  -> first density minimum to the RIGHT of the leading mode
#   False -> left-most density minimum (legacy KDE behaviour)
FIRST_VALLEY_AFTER_PEAK = False

_INF = float('inf')

def _worker_mswdp_chunk(
    state: Dict[str, Any],
    gt_chunk: List[Tuple[int, FlatTree, float]],
) -> Dict[int, float]:
    """Score ONE chunk of (de-duplicated) gene trees across all blocks and active donors
    via Hoisted Multi-Graft Target-Swept DP (Theorems 4.6-4.8, Prop. 4.9).

    Parallelizing across GT chunks keeps donor-invariant fixed-subtree precomputation
    completely non-duplicated across workers and bounds per-worker memory to O(chunk * n_G * K).
    """
    import numpy as np
    from .core import mswdp_engine

    st_flat: FlatTree = state['st_flat']
    dup_cost: int = state['dup_cost']
    loss_cost: int = state['loss_cost']
    # block_specs: list of (roots, targets_mat, [(h_id, h_sp_ids, [(c_idx, q_pos), ...]), ...])
    block_specs: List[Tuple] = state['block_specs']

    eng = mswdp_engine(st_flat, dup_cost, loss_cost)
    node_of_species = eng.S.node_of_species

    # Build sp_of_leaf and structural GT index once per GT in this chunk (shared across all blocks & donors)
    prepared_gts: List[Tuple[FlatTree, Dict[int, int], float, Tuple]] = []
    for _g_idx, gt_flat, weight in gt_chunk:
        cs = gt_flat.children_start
        names = gt_flat.node_to_name_id
        sp_of_leaf: Dict[int, int] = {}
        for u in range(gt_flat.num_nodes):
            if cs[u] == cs[u + 1]:
                sp = names[u]
                if sp not in node_of_species:
                    raise RuntimeError(f"gene-tree species id {sp} is absent from the species tree")
                sp_of_leaf[u] = node_of_species[sp]
        gt_meta = eng.prepare_gt(gt_flat, sp_of_leaf)
        prepared_gts.append((gt_flat, sp_of_leaf, weight, gt_meta))

    lc = eng.lc
    out: Dict[int, float] = {}
    for roots, targets_mat, donor_entries in block_specs:
        blk = eng.get_block(roots, targets_mat)
        K = blk['K']
        bb_depth = blk['bb_depth']
        # Donor-invariant fixed-subtree precomputation + base_total: ONCE per (GT, block)
        pre = []
        base_total = np.zeros(K, dtype=np.float64)
        for gf, spm, w, gt_meta in prepared_gts:
            fw, fc = eng.precompute_gt_fixed(gf, spm, blk)
            root = gf.postorder[-1]
            bvec = fc[root] + lc * bb_depth[fw[root]]
            if w != 1.0:
                base_total += bvec * w
            else:
                base_total += bvec
            pre.append((fw, fc, bvec))

        for h_id, h_sp_ids, cand_mappings in donor_entries:
            pcache: Dict = {}
            tot = base_total.copy()
            for (gf, spm, w, gt_meta), (fw, fc, bvec) in zip(prepared_gts, pre):
                leaves_by_sp = gt_meta[0]
                mov_leaves: List[int] = []
                for sp in h_sp_ids:
                    lst = leaves_by_sp.get(sp)
                    if lst is not None:
                        mov_leaves.extend(lst)
                if not mov_leaves:
                    continue
                vec = eng.score_gt_for_donor(
                    gf, h_id, spm, h_sp_ids, blk, fw, fc, pcache,
                    gt_meta=gt_meta, base_vec=bvec, mov_leaves=mov_leaves,
                )
                delta = vec - bvec
                if w != 1.0:
                    tot += delta * w
                else:
                    tot += delta
            for c_idx, q_pos in cand_mappings:
                val = float(tot[q_pos])
                if not np.isfinite(val):
                    raise RuntimeError(f"mswdp returned non-finite score for candidate {c_idx}")
                out[c_idx] = out.get(c_idx, 0.0) + val

    return out


def _worker_sweep_single(state: Dict[str, Any], h_item: Tuple[str, int]) -> Tuple[str, 'np.ndarray', 'np.ndarray']:
    """Score every target of ONE donor clade, summed over the (de-duplicated) gene trees.
    Returns only the valid-target entries, so the payload back is a few dozen floats."""
    import numpy as np
    from .core import sweep_engine

    st_flat: FlatTree = state['st_flat']
    flat_gts: Dict[int, FlatTree] = state['flat_gts']
    weights: Dict[int, float] = state['weights']
    valid_t: Dict[str, List[int]] = state['valid_t']
    dup_cost: int = state['dup_cost']
    loss_cost: int = state['loss_cost']
    rule: int = state['rule']
    use_exact: bool = state['use_exact']
    use_gray: bool = state['use_gray']

    h1_name, h = h_item
    sw = sweep_engine(st_flat, dup_cost, loss_cost)
    targets = valid_t[h1_name]
    vt = np.asarray(targets, dtype=np.int64)
    totals = np.zeros(len(vt))

    for g_idx, gt_flat in flat_gts.items():
        vec = sw.score_all_targets(gt_flat, st_flat, h, valid_targets=targets,
                                   rule=rule, exact=use_exact, gray=use_gray)
        sub = vec[vt]
        if not np.isfinite(sub).all():
            raise RuntimeError(f"sweep returned inf for a valid target of '{h1_name}'")
        totals += sub * weights.get(g_idx, 1.0)

    return h1_name, vt, totals

def _worker_recon_single(state: Dict[str, Any], mul_item: Tuple[int, FlatTree]) -> Tuple[int, Union[int, float], Optional[Dict[int, ReconResult]]]:
    """
    Score ONE MUL-tree against every gene tree it is given.

    `flat_gts` holds one entry per DISTINCT gene tree and `weights` the summed weight of
    each entry's whole de-duplication class - same as _worker_sweep_single. De-duplication 
    therefore costs nothing here: with it off (or with retmap on, where maps are per gene
    tree and can never be shared) the caller simply passes the identity partition,
    and this loop is unchanged.
    """
    from .core import PairwiseRecon, unpinned_groups, map_order_key
    from .ops import log2_combinations

    flat_gts: Dict[int, FlatTree] = state['flat_gts']
    weights: Dict[int, float] = state['weights']
    dup_cost: int = state['dup_cost']
    loss_cost: int  = state['loss_cost']
    registry: NameRegistry  = state['registry']
    pickle_dir: str = state['pickle_dir']
    run_prefix: str = state['run_prefix']
    retmap: bool = state['retmap']
    use_gray: bool = state['use_gray']
    use_exact: bool = state['use_exact']
    # Bit 4 (+16, use_dp) governs BOTH pairwise scoring (reconcile_dp) and winner mapping
    # (reconcile_dp_map) symmetrically:
    #   * use_dp=False: enumerates for both scores and maps, listing EVERY tied optimal map
    #     in grandma-detailed.txt (legacy GRAMPA 1.4 format).
    #   * use_dp=True, enum_work=None: forces DP for both scores and maps, reporting the
    #     single canonical optimal map alpha* + tie count n_maps (never enumerating).
    #   * use_dp=True, enum_work!=None (-e routed): adaptively splits on AUTO_ENUM_WORK for
    #     both retmap=False and retmap=True; small pairs (<= 2^enum_work) use Gray-code
    #     enumeration and reduce their tied maps to (alpha*, n_maps) so output format matches DP.
    use_dp: bool = state.get('use_dp', False)
    enum_work: Optional[float] = state.get('enum_work')

    pr = PairwiseRecon(dup_cost, loss_cost, STRICT_TARGETS)
    
    mul_idx, flat_mul = mul_item
    total_score: Union[int, float] = 0.0
    gt_results: Optional[Dict[int, ReconResult]] = {} if retmap else None
        
    # Case A: the input tree (index 0), scored with the identity leaf assignment 
    if mul_idx == 0:

        for g_num, gt_flat in flat_gts.items():
            res_score, res_maps = pr.reconcile_sl(
                gt_flat, flat_mul, registry=registry if retmap else None, retmap=retmap)
            weight = weights.get(g_num, 1.0)
            scaled_score = res_score * weight if weight != 1.0 else res_score
            total_score += scaled_score
            if retmap:
                gt_results[g_num] = ReconResult(scaled_score, res_maps)

    # Case B: a MUL-tree - allele assignments are enumerated per gene tree
    else:

        p_path = Path(pickle_dir) / f"{run_prefix}_{mul_idx}_groups.pickle"
        try:
            with open(p_path, 'rb') as f:
                groups_data = pickle.load(f)
        except OSError as e:
            # A missing/unreadable pickle used to yield a score of 0, which then WON the
            # minimisation. Never degrade silently here.
            raise RuntimeError(f"MUL-tree {mul_idx}: cannot read group data '{p_path}': {e}") from e

        missing = [g for g in flat_gts if g not in groups_data]
        if missing:
            raise RuntimeError(
                f"MUL-tree {mul_idx}: no group data for gene tree(s) {missing[:5]}"
                f"{'...' if len(missing) > 5 else ''}. Scores would not be comparable with "
                f"the input tree, which is always scored over every gene tree.")

        target_map = pr.build_target_map(flat_mul, registry)
        # Copies of the most-duplicated species: the enumeration's size bound (routed's split).
        c_max = max((len(v) for v in target_map.values()), default=2)
        # The pickled groups keep their pins (they define the cap metric, also on resume);
        # where pinning is not exact for this MUL-tree, enumerate the pinned units too.
        unpin = mul_idx in state.get('unpin', ())

        for g_num, gt_flat in flat_gts.items():
            gd = unpinned_groups(groups_data[g_num]) if unpin else groups_data[g_num]
            n_maps = None
            if enum_work is not None and use_dp:
                free = gd.ambiguous_groups
                small = log2_combinations(len(free), sum(1 for u in free if len(u) > 1), c_max,
                                          use_exact) <= enum_work
            else:
                small = False
            if small or not use_dp:
                res_score, res_maps = pr.reconcile_permutation(
                    gt_flat, flat_mul, registry, gd, target_map,
                    retmap=retmap, use_gray=use_gray, use_exact=use_exact)
                if retmap and use_dp:            # routed small pair: report as DP does (alpha* + count)
                    n_maps = len(res_maps)
                    res_maps = [min(res_maps, key=map_order_key)]
            elif retmap:
                res_score, alpha, n_maps = pr.reconcile_dp_map(
                    gt_flat, flat_mul, registry, gd, target_map, use_exact=use_exact)
                res_maps = [alpha]
            else:
                res_score, res_maps = pr.reconcile_dp(
                    gt_flat, flat_mul, gd, target_map, use_exact=use_exact), None
            weight = weights.get(g_num, 1.0)
            scaled_score = res_score * weight if weight != 1.0 else res_score
            total_score += scaled_score
            if retmap:
                gt_results[g_num] = ReconResult(scaled_score, res_maps, n_maps)

    return mul_idx, round(total_score, 3), gt_results

class Reconciler:
    def __init__(self, config: TaskConfig, logger: GranLogger, num_processes: int = 1,
                 pickle_action: str = 'archive', to_map: bool = False,
                 rep_of: Optional[Dict[int, int]] = None, pool: Optional[WorkPool] = None):
        self.tcf = config
        self.logger = logger
        self.n_procs = num_processes
        self.pickle_action = pickle_action
        self.to_map = to_map
        self.dedup_threshold = getattr(config, 'disable_dedup_below', 0.05)
        self.rep_of = rep_of                    # None -> decide here (sweep/mswdp path, st-only)
        self.dedup_latch_next: bool = False     # propagated to gene_mgr when cull did not run

        # One pool for the whole run, ideally created by the Engine and shared with
        # GeneTreeManager: under spawn a pool costs an interpreter start-up plus a
        # package re-import per worker, so it must be stood up once, not per stage.
        self._pool = pool
        self._owns_pool = pool is None

    @property
    def pool(self) -> WorkPool:
        """The shared worker pool. Created on demand when the caller did not supply one
        (stand-alone use, crash recovery), in which case this object also owns it."""
        if self._pool is None:
            self._pool = WorkPool(self.n_procs, spill_dir=self.tcf.pickle_dir,
                                  logger=self.logger, name=self.tcf.run_prefix)
        return self._pool

    def cleanup(self) -> None:
        """Release the workers and any spilled state files. A no-op when the pool was
        supplied by the caller, which then owns its lifetime."""
        if self._owns_pool and self._pool is not None:
            self._pool.cleanup()
            self._pool = None

    # --------------------------------------------------------------------------
    # Common
    # --------------------------------------------------------------------------

    def _if_multi_labelled(self, st_flat: FlatTree, registry: NameRegistry, msg: str, level: str) -> None:
        """Index 0 is scored without allele-map enumeration (identity assignment).
        That is correct for a relabelled multi-MT, whose gene trees are locked to a
        sub-genome, but NOT for a raw multi-labelled input whose gene trees are not."""
        seen = set()
        cs = st_flat.children_start
        for i in range(st_flat.num_nodes):
            if cs[i] != cs[i + 1]:
                continue
            base = registry.get_name(st_flat.node_to_name_id[i]).replace("*", "")
            if base in seen:
                self.logger.log(msg, level)
                return
            seen.add(base)

    def _log_modes(self) -> None:
        """One line stating which --optim switches are active, so a run's log identifies
        the pathway it took without cross-referencing the bit flags."""
        on = []
        tcf = self.tcf
        if tcf.engine == 'mswdp':
            on.append("multi-graft target-sweep DP scores and canonical maps")
        else:
            if tcf.use_sweep:
                on.append("target-sweep")
            if tcf.use_dp:
                on.append("pairwise DP scores and canonical maps" + (
                    f" (enum up to 2^{AUTO_ENUM_WORK:g} assignments)" if tcf.auto_route else ""))
        if tcf.use_gray and not (not tcf.use_sweep and tcf.use_dp):  on.append("gray-code enumeration")
        if tcf.use_exact: on.append("exact grouping (mixed unit states)")
        if tcf.unit_rule != 1: on.append(f"{'maximal' if tcf.unit_rule == 2 else 'strict'} grouping rule")
        if tcf.cap_by_work: on.append("cap-by-work")
        if on:
            self.logger.report_step(f"Reconcile uses: " + " + ".join(on), 'INFO')

    def _ensure_dedup(self, gene_trees: Dict[int, SmrtTree], gene_mgr: 'GeneTreeManager',
                      registry: NameRegistry) -> None:
        """Compute and cache ONE task-wide gene-tree de-duplication decision if not yet taken."""
        if self.rep_of is not None:
            return
        for gt in gene_trees.values():
            gt.make_flat(registry)
        self.rep_of, self.dedup_latch_next = plan_dedup(
            gene_trees, self.dedup_threshold,
            enabled=self.tcf.dedup_gts,
            latched_off=getattr(self.tcf, 'dedup_latch', False),
            logger=self.logger)
        gene_mgr.rep_of = self.rep_of
        gene_mgr.dedup_latch_next = self.dedup_latch_next

    def _dedup_views(self, gene_trees: Dict[int, SmrtTree], retmap: bool = False) -> Tuple[Dict[int, int], Dict[int, FlatTree], Dict[int, float]]:
        """
        (rep_of, unique_gts, weight_of_rep) - three views of ONE de-duplication decision.

        rep_of        gene tree -> representative of its class (empty when not worth it)
        unique_gts    representative -> flat tree; what the sweep actually scores
        weight_of_rep representative -> summed weight of its whole class

        The decision itself is taken once, in cull (self.rep_of), so the threshold and
        the serial latch apply identically to the engine and to the sweep. Maps are
        per gene tree and are never shared, hence retmap forces the identity partition.
        """
        gt_weights = {i: (gt.Q if self.tcf.quota_gts == 'harmonic' else 1.0)
                      for i, gt in gene_trees.items()}
        if retmap:
            rep_of = {}
        elif self.rep_of is not None:
            # Drop mappings whose REPRESENTATIVE is gone: a member whose rep was filtered
            # is promoted to its own representative and still gets scored. Today every
            # filter is structural and therefore class-uniform, so this cannot fire - but
            # a support- or length-based filter would split a class, and the failure mode
            # is a silently smaller total rather than an error.
            rep_of = {g: r for g, r in self.rep_of.items()
                      if g in gene_trees and r in gene_trees}
        else:
            rep_of, self.dedup_latch_next = plan_dedup(
                gene_trees, self.dedup_threshold,
                enabled=self.tcf.dedup_gts,
                latched_off=getattr(self.tcf, 'dedup_latch', False),
                logger=self.logger)

        unique_gts, weight_of_rep = {}, {}
        for g_idx, gt in gene_trees.items():
            rep = rep_of.get(g_idx, g_idx)
            weight_of_rep[rep] = weight_of_rep.get(rep, 0.0) + gt_weights[g_idx]
            if rep == g_idx:
                unique_gts[g_idx] = gt.flat_tree
        assert set(weight_of_rep) == set(unique_gts), (
            "de-duplication lost gene trees: every class weight must belong to a scored "
            "representative")
        return rep_of, unique_gts, weight_of_rep

    def _resolve_n_best(self, num_mts: int) -> int:
        """Resolve the number of best MUL-trees to select.
         0 : everything better than input
        -1 : everything better than first valley
        -2 : everything better than valley left of the input
        -3 : everything better than valley right of the input
        -4 or less : everything (no cutoff)"""
        n_best, in_mode = self.tcf.n_best, self.tcf.mode

        if in_mode == 'no-st' and n_best in (0, -2, -3):
            self.logger.log("Mode is 'no-st' but MT selection is set to be relative to input "
                            "ranking. Adjusting to n_best=-1 to be based on the first valley.", 'w')
            n_best = -1
        if in_mode == 'st-only':
            n_best = 0
        if n_best <= -4 or n_best > num_mts: # All maps requested
            n_best = num_mts

        return n_best

    def _pool_procs(self, n_tasks: int) -> int:
        """How many processes to use for `n_tasks`. Below the threshold the IPC round
        trip costs more than the work, so everything runs in-process - through the SAME
        code path, never a second implementation that can drift."""
        if self.n_procs <= 1 or n_tasks <= max(2, self.n_procs // 2):
            return 1
        return self.n_procs

    def _imap(self, func: Callable[[Any, Any], Any], items: List, state: Any,
              desc: str, unit: str, min_parallel: Optional[int] = None) -> Iterator:
        """
        The single place this module dispatches work.

        `func(state, item)`. WorkPool moves `state` once per worker and keeps the pool
        alive across stages where that pays (spawn), so the per-task payload is just the
        item. The serial fallback inside WorkPool runs the same function with the same
        state, so the two paths cannot drift.
        """
        yield from self.pool.map_unordered(
            func, items, state=state, desc=desc, unit=unit,
            disable=self.logger.disable_tqdm, min_parallel=min_parallel)

    @staticmethod
    def _distribute_scores(sorted_scores: List[Tuple[int, int]]) -> Tuple[List[int], int, Tuple[float, float, float], str]:
        """
        Finds frequency valleys in the score distribution using density smoothing.
        Returns: (scores, input_score, (first_valley, left_valley, right_valley), method)
        """
        scores = [score for _, score in sorted_scores]
        input_score = next((score for idx, score in sorted_scores if idx == 0), None)

        if not scores:
            return scores, (_INF if input_score is None else input_score), (_INF, -_INF, _INF), ''
        if len(scores) < 3:
            mx = float(max(scores))
            return scores, (_INF if input_score is None else input_score), (mx, -_INF, _INF), ''
            
        import numpy as np
        valleys: List[float] = []
        peak_pos = -_INF
        method = ''
        
        try:
            from scipy.stats import gaussian_kde
            from scipy.signal import find_peaks
            
            # Fit a continuous probability density function (KDE)
            kde = gaussian_kde(scores)
            
            # Evaluate across a smooth grid of 100 points
            x_grid = np.linspace(min(scores), max(scores), 100)
            pdf = kde(x_grid)
            
            # Find valleys by identifying the peaks of the inverted PDF
            valley_idxs, _ = find_peaks(-pdf)
            valleys = [float(x_grid[idx]) for idx in valley_idxs]
            peak_pos = float(x_grid[int(np.argmax(pdf))])

            method = 'KDE smoothed'
                
        except Exception:
            # Catches ImportError AND numpy.linalg.LinAlgError, which gaussian_kde raises
            # on a singular sample (every MUL-tree scoring the same) - previously fatal.
            counts, bin_edges = np.histogram(scores, bins='auto')
            
            window_len = max(3, len(counts) // 5)
            if window_len % 2 == 0: window_len += 1 # Ensure odd length
            
            w = np.hanning(window_len)
            # Zero-padded 'valid' == 'same' whenever the window fits, and keeps one value
            # per bin when it does not (few distinct scores; 'same' returned extra values).
            smoothed = np.convolve(np.pad(counts, window_len // 2), w / w.sum(), mode='valid')
            
            peak_pos = float(bin_edges[int(np.argmax(smoothed)) + 1])
            
            # Find all valid valleys
            for i in range(1, len(smoothed) - 1):
                if smoothed[i] < smoothed[i - 1] and smoothed[i] <= smoothed[i + 1]:
                    valleys.append(float(bin_edges[i + 1]))

            method = 'Hanning smoothed'

        # Single definition of 'first valley' for both back-ends.            
        first_valley = None
        if valleys:
            if FIRST_VALLEY_AFTER_PEAK:
                first_valley = next((v for v in valleys if v > peak_pos), None)
            if first_valley is None:
                first_valley = valleys[0]
                        
        if first_valley is None: first_valley = float(max(scores))

        if input_score is None: input_score = _INF
            
        # Find the closest valleys to the left and right of the input score
        left_valleys = [v for v in valleys if v < input_score]
        right_valleys = [v for v in valleys if v > input_score]
        
        # If no valley exists on a given side, fallback to infinity bounds
        left_valley = max(left_valleys) if left_valleys else -_INF
        right_valley = min(right_valleys) if right_valleys else _INF
        
        return scores, input_score, (first_valley, left_valley, right_valley), method

    def _check_if_passed(self, mt_score: float, in_score: float, valleys: Tuple[float, float, float]) -> bool:
        """
        Cutoff test for one candidate. 'input' compares against THIS task's input score.
        In the serial regime that is exactly the score accepted at the previous depth
        (relabelling is score-preserving, Prop. 5.1) - after any nested fixes, and on the
        gene trees this task actually kept - so each accepted event's delta is the
        marginal improvement it adds, and the deltas telescope (Prop. 5.3).
        """
        ref_type, diff_func, offset = self.tcf.cutoff

        if ref_type == 'none': return True

        if ref_type == 'input':   comp_score = in_score
        elif ref_type == 'fvall': comp_score = valleys[0]
        elif ref_type == 'lvall': comp_score = valleys[1]
        elif ref_type == 'rvall': comp_score = valleys[2]
        else:
            self.logger.log(f"Unknown cutoff reference type: {ref_type}.", 'e')
            
        if diff_func == 'rel': offset *= comp_score
        return offset < (comp_score - mt_score)

    def select_mts(self, local_n_best: int, sorted_scores: List[Tuple[int, int]], input_idx: int, input_score: float, valleys: Tuple[float, float, float]) -> Tuple[List[int], Dict[int, bool]]:

        step = "Selecting best MUL-trees"
        self.logger.report_step(step, "In progress...")

        target_idxs = []
        passed_events = {}
        in_mode = self.tcf.mode

        hard_break = _INF
        if local_n_best == 0:    hard_break = input_score
        elif local_n_best == -1: hard_break = valleys[0]
        elif local_n_best == -2: hard_break = valleys[1]
        elif local_n_best == -3: hard_break = valleys[2]

        if in_mode == "st-only":
            if input_idx is None:
                self.logger.log("Mode is 'st-only' but no ST (index 0) found among reconciled trees.", 'e')
            target_idxs.append(input_idx)
            passed_events[input_idx] = True
                
        else:
            if in_mode != 'no-st':
                if input_idx is None:
                    self.logger.log("Input tree (index 0) not found among reconciled trees despite mode setting (not 'no-st').", 'e')
                target_idxs.append(input_idx)
                passed_events[input_idx] = True

            count = 0
            for idx, score in sorted_scores:
                if idx == 0: continue # Skip input tree in ranking (already handled above)

                if score > hard_break: break # Enforce hard break for n_best types based on input/valleys
                if local_n_best > 0 and count >= local_n_best: break # Enforce n_best limit if it's a positive integer
                
                target_idxs.append(idx)
                passed_events[idx] = self._check_if_passed(score, input_score, valleys)
                count += 1
                    
            # Ensure at least 1 non-input MT is present in output even if passed=False
            if not target_idxs or target_idxs == [0]:
                best_tuple = next(((idx, score) for idx, score in sorted_scores if idx != 0), None)
                if best_tuple is not None:
                    mt_idx, mt_score = best_tuple
                    target_idxs.append(mt_idx)
                    passed_events[mt_idx] = self._check_if_passed(mt_score, input_score, valleys)

        if not target_idxs or (len(target_idxs) == 1 and target_idxs[0] == 0):
            self.logger.report_step(step, "Success: no new events to assess")
        else:
            total_passed = sum(passed_events.values()) - (1 if input_idx in passed_events else 0)
            if total_passed:
                self.logger.report_step(step, f"Success: {total_passed} events accepted")
            else:
                self.logger.report_step(step, "Success: no new events passed cutoff")

        return target_idxs, passed_events

    def _finalise(self, sorted_scores: List[Tuple[int, Union[int, float]]],
                  mul_trees: Dict[int, MulTree], gene_trees: Dict[int, SmrtTree],
                  detailed_res: Dict[int, Dict[int, ReconResult]],
                  passed_events: Dict[int, bool], scores: List[int],
                  input_score: Optional[float],
                  valleys: Tuple[float, float, float], method: str,
                  meta: Optional[Dict[int, Tuple[str, List]]] = None) -> TaskResult:
        from .core import map_order_key

        # Canonical order of co-optimal allele maps. Which tied map comes first depends on
        # the enumeration order (Gray code vs product, unit order after de-duplication),
        # and maps[0] is the one that LOCKS the event: it relabels the gene trees in the
        # serial regime and partitions them in the split regime. Ordering the ties by
        # (gene node, species node) names makes that choice independent of every speed
        # dial, so the dials cannot change an iterative run (only the set of ties
        # matters, and every enumeration visits all of them).
        for res_dict in detailed_res.values():
            for res in res_dict.values():
                if len(res.maps) > 1:
                    res.maps.sort(key=map_order_key)

        # Write outputs
        self.write_detailed(detailed_res, gene_trees)
        self.write_scores_and_counts(sorted_scores, mul_trees, detailed_res, meta=meta)
        self.plot_score_distribution(scores, input_score, valleys, method)

        # Instead of keeping ReconResult, keep Maps[0] (Dict[int, Dict[int, Map]] vs Dict[int, Dict[int, ReconResult]] in StepResult)
        detailed_kept = {mul_idx: {g_idx: res.maps[0] for g_idx, res in detailed_res[mul_idx].items()} for mul_idx in detailed_res}

        return TaskResult(sorted_scores, mul_trees, detailed_kept, gene_trees, passed_events)

    # --------------------------------------------------------------------------
    # PAIRWISE RECONCILIATION PIPELINE
    # --------------------------------------------------------------------------

    def _dispatch_recon(self, tasks: List[Tuple[int, MulTree]], state: Dict[str, Any], retmap: bool, desc: str
                        ) -> Tuple[Dict[int, Union[int, float]], Optional[Dict[int, Dict[int, ReconResult]]]]:
        """Run _worker_recon_single over `tasks` - one per MUL-tree."""
        all_scores: Dict[int, Union[int, float]] = {}
        detailed_res: Optional[Dict[int, Dict[int, ReconResult]]] = {} if retmap else None

        from .core import pinning_is_exact
        items = [(k, mdata.mt.flat_tree) for k, mdata in tasks]
        # MUL-trees on which pinned units must be enumerated as free: more than two copies
        # of the donor clade, or duplications costlier than losses (core.pinning_is_exact).
        state = dict(state, unpin=frozenset(
            k for k, mdata in tasks
            if k != 0 and not pinning_is_exact(1 + len(mdata.hx_nodes), state['dup_cost'], state['loss_cost'])))
        for idx, score, gt_res in self._imap(_worker_recon_single, items, state, desc, "st"):
            all_scores[idx] = score
            if retmap:
                detailed_res[idx] = gt_res
        return all_scores, detailed_res

    def _recon_state(self, gene_trees: Dict[int, SmrtTree], registry: NameRegistry,
                     retmap: bool = False) -> Dict[str, Any]:
        """Everything invariant across MUL-trees, as ONE payload that travels once per
        worker. Mirrors the sweep's state: one entry per DISTINCT gene tree plus that
        class's summed weight, so the de-duplication decision is applied here rather
        than re-derived per task."""
        tcf = self.tcf
        dup_cost, loss_cost = tcf.weights
        _rep_of, unique_gts, weight_of_rep = self._dedup_views(gene_trees, retmap)
        return dict(flat_gts=unique_gts, weights=weight_of_rep,
                    dup_cost=dup_cost, loss_cost=loss_cost, registry=registry,
                    pickle_dir=str(tcf.pickle_dir), run_prefix=tcf.run_prefix,
                    retmap=retmap, use_gray=tcf.use_gray, use_exact=tcf.use_exact,
                    use_dp=tcf.use_dp,
                    enum_work=AUTO_ENUM_WORK if tcf.auto_route else None)
    
    def recon_all(self, mul_trees: Dict[int, MulTree], gene_trees: Dict[int, SmrtTree],
                  registry: NameRegistry, retmap: bool = False) -> Tuple[List[Tuple[int, int]], Dict[int, Dict[int, ReconResult]]]:
        # Flatten and prepare state before opening the Reconciliation step so any
        # on-demand De-duplicating step (direct calls with rep_of=None) logs cleanly on its own row.
        # Anything still valid is reused: the caches are dropped by SmrtTree._invalidate_caches
        # on every structural or naming change, so a gene tree relabelled between iterations is
        # rebuilt automatically. Gene trees are only traversed -> no Euler tour / sparse table.
        # MUL-trees are the reconciliation TARGET -> they need O(1) LCA.
        for gt in gene_trees.values():   gt.make_flat(registry)
        for mdata in mul_trees.values(): mdata.mt.make_lca(registry)
        state = self._recon_state(gene_trees, registry, retmap)

        step = "Reconciliation"
        self.logger.report_step(step, "In progress...")

        if 0 in mul_trees:
            self._if_multi_labelled(mul_trees[0].mt.flat_tree, registry, 
                    "Input tree (index 0) is multi-labelled: it is scored with the identity "
                    "leaf assignment, which is only comparable to the MUL-tree scores if the "
                    "gene trees are already labelled per sub-genome.", 'w')

        tasks = list(mul_trees.items())
        all_scores, detailed_res = self._dispatch_recon(tasks, state, retmap, "# Scoring   ")
        
        self.logger.report_step(step, "Success", full_update=True)
        return sorted(all_scores.items(), key=lambda kv: (kv[1], kv[0])), detailed_res # Tie-break on the index
    
    def recon_lowest_maps(self, target_idxs: List[int], mul_trees: Dict[int, MulTree],
                        gene_trees: Dict[int, SmrtTree], registry: NameRegistry) -> Dict[int, Dict[int, ReconResult]]:
        """
        Maps for the selected MUL-trees only.
        Flattening is defensive: recon_all does it up front, but the sweep pipeline materialises
        its winners AFTER scoring, so their flat trees do not exist yet. make_flat/make_lca reuse
        anything still valid, so this is a no-op on the standard path.
        """
        step = "Getting maps for relevant trees"
        self.logger.report_step(step, "In progress...")

        targets: List[Tuple[int, MulTree]] = []
        for i in target_idxs:
            mdata = mul_trees[i]
            mdata.mt.make_lca(registry)          # reconciliation TARGET -> needs O(1) LCA
            targets.append((i, mdata))
        if not targets:
            self.logger.report_step(step, "Success: no targets to map")
            return {}

        for gt in gene_trees.values(): gt.make_flat(registry)   # traversed only -> no Euler tour / RMQ

        state = self._recon_state(gene_trees, registry, True)
        _scores, detailed_res = self._dispatch_recon(targets, state, True, "# Mapping   ")

        self.logger.report_step(step, f"Success: got {len(detailed_res)}/{len(mul_trees)} maps", full_update=True)
        return detailed_res
    
    def _pairwise_high_demand(self, n_best: int, num_mts: int,
                              gene_trees: Dict[int, SmrtTree]) -> Tuple[bool, float]:
        """Adaptive 1-pass vs 2-pass break-even on the pairwise path.

        1-pass (retmap=True for all M MTs) beats 2-pass (retmap=False for M, then
        retmap=True for K winners) iff:
            M * C_map < M * C_score + K * C_map  <=>  K / M > 1 - C_score / C_map.
        Because retmap=True disables gene-tree de-duplication, C_score / C_map scales as
        r_dedup / rho_map, where r_dedup = |G_uniq| / |G| and rho_map is the per-tree
        mapping overhead (MAP_OVERHEAD_DP under DP, MAP_OVERHEAD_ENUM under enumeration).
        """
        if self.tcf.mode == 'st-only':
            return True, 0.0
        n_gts = len(gene_trees)
        if n_gts > 0 and self.rep_of:
            n_uniq = len({self.rep_of.get(g, g) for g in gene_trees})
            r_dedup = n_uniq / n_gts
        else:
            r_dedup = 1.0
        rho_map = MAP_OVERHEAD_DP if self.tcf.use_dp else MAP_OVERHEAD_ENUM
        threshold = max(0.0, 1.0 - r_dedup / rho_map)
        if n_best <= 0 or num_mts <= 0:
            return False, threshold
        return (n_best / num_mts) > threshold, threshold

    @staticmethod
    def _sweep_high_demand_auto(n_best: int, n_single: int,
                                route_costs: Optional[Dict[str, float]]) -> Tuple[bool, float]:
        """Exact AUTO_COST break-even inside run_sweep() for engine 'routed'.

        1-pass pairwise mapping of all M_single MTs beats (hybrid sweep/heavy scoring +
        materialising & mapping K winners) iff:
            (1 - K / M_single) * T_pw_1pass < T_hybrid_score
            <=> K / M_single > 1 - T_hybrid_score / T_pw_1pass.
        """
        if n_best <= 0 or n_single <= 0 or not route_costs:
            return False, 1.0
        pw_1pass = route_costs.get('pw_1pass_ms', 0.0)
        hybrid_score = route_costs.get('hybrid_score_ms', 0.0)
        if pw_1pass <= 0.0:
            return False, 1.0
        threshold = max(0.0, 1.0 - hybrid_score / pw_1pass)
        return (n_best / n_single) > threshold, threshold

    def run_recon(self, mul_trees: Dict[int, MulTree], gene_trees: Dict[int, SmrtTree],
                  registry: Optional[NameRegistry]) -> TaskResult:

        if registry is None: registry = NameRegistry()

        self._log_modes()

        num_mts = len(mul_trees)
        n_best = self._resolve_n_best(num_mts)
        input_idx = 0 if 0 in mul_trees else None

        # Adaptive high-map-demand threshold: f* = 1 - r_dedup / rho_map
        high_demand, hd_thresh = self._pairwise_high_demand(n_best, num_mts, gene_trees)

        # Run reconciliation
        try:
            if high_demand:
                if n_best > 0:
                    self.logger.log(
                        f"High map demand detected ({n_best}/{num_mts} > {hd_thresh:.1%}). "
                        f"Generating maps directly during scoring.", 'i')
                sorted_scores, detailed_res = self.recon_all(mul_trees, gene_trees, registry, retmap=True)
            else:
                sorted_scores, _ = self.recon_all(mul_trees, gene_trees, registry, retmap=False)
        except Exception:
            self.logger.log("Reconcile failed catastrophically: handling pickle files before exiting...", 'e', kill_on_error=False)
            try:
                from .ops import GeneTreeManager
                GeneTreeManager(self.tcf, self.logger, self.n_procs, self.pickle_action).handle_pickles()
            # Don't re-raise errors from cleanup to avoid masking main results
            except Exception as e: self.logger.log(f"Failed to clean up pickle files during crash recovery: {e}", 'w')
            # Re-raise original exception for logger handling
            raise

        scores, input_score, valleys, method = self._distribute_scores(sorted_scores)

        # Evaluate Selection
        target_idxs, passed_events = self.select_mts(n_best, sorted_scores, input_idx, input_score, valleys)

        # Retrieve/Trim Maps for targets
        if high_demand:
            detailed_res = {k: detailed_res[k] for k in target_idxs if k in detailed_res}
        else:
            detailed_res = self.recon_lowest_maps(target_idxs, mul_trees, gene_trees, registry)

        return self._finalise(sorted_scores, mul_trees, gene_trees, detailed_res, passed_events, scores, input_score, valleys, method, meta=None)
        
    # ----------------------------------------------------------------------
    # TARGET SWEEP PIPELINE  (--optim 4 / 5 / 6 / 7)
    # ----------------------------------------------------------------------

    def _sweep_index(
            self, meta: Dict[int, Tuple[str, List]], single: Sequence[int],
            st_flat: FlatTree, n2id: Dict[int, int], registry: NameRegistry
        ) -> Tuple[Dict[str, int], Dict[str, Set[int]], Dict[str, List[int]], Dict[int, int]]:

        from .core import TargetSweep
        def st_id(name: str) -> Optional[int]:
            nid = registry.find_id(name)
            return None if nid is None else n2id.get(nid)

        # The engine caps on units remaining AFTER sister-pinning, which is
        # target-dependent; pin_states gives that same count for every target, so the
        # filter now removes exactly the gene trees the standard path removes.
        clade_ids: Dict[str, set] = {}
        valid_t: Dict[str, List[int]] = {}
        h_id: Dict[str, int] = {}                    # donor clade name -> species-tree node
        for c_idx, (h1_name, matches) in meta.items():
            if h1_name not in h_id: # not seen yet
                h = st_id(h1_name)
                if h is None:
                    self.logger.log(f"Donor clade '{h1_name}' is absent from the flattened "
                                    f"species tree: the pairings and the ST are out of sync.", 'e')
                h_id[h1_name] = h
                valid_t[h1_name] = []
                clade_ids[h1_name] = {st_flat.node_to_name_id[v]
                                    for v in TargetSweep._clade_leaves(st_flat, h)}
            t = st_id(matches[0].name)
            if t is not None:
                # Make sure cap filtering is applied to the same set of targets as
                # the engine would see (here, single-target candidates only)
                if c_idx in single:
                    valid_t[h1_name].append(t)

        # candidate -> its (single) target node, resolved once
        t_id_of: Dict[int, int] = {}
        for c_idx in single:
            t = st_id(meta[c_idx][1][0].name)
            if t is not None:
                t_id_of[c_idx] = t

        return h_id, clade_ids, valid_t, t_id_of

    def _dispatch_sweep(self, donors: List[Tuple[str, int]], state: Dict[str, Any],
                        desc: str = "# Sweeping  ") -> Dict[str, Tuple]:
        """Run _worker_sweep_single over `donors` - one per donor clade."""
        # Under spawn (Windows), starting a fresh worker pool costs ~1.5s per worker.
        # Only skip spawning when no pool is live yet AND total (donor x distinct GT)
        # work is small enough that in-process execution finishes well before spawn pays off.
        min_par: Optional[int] = None
        if (not _USE_FORK and self.pool._pool is None
                and len(donors) * len(state.get('flat_gts', ())) < 6000):
            min_par = len(donors) + 1
        out: Dict[str, Tuple] = {}
        for h1_name, vt, totals in self._imap(_worker_sweep_single, donors, state, desc, "h1",
                                              min_parallel=min_par):
            out[h1_name] = (vt, totals)
        return out

    def run_sweep(self, mt_space: Tuple[Dict[int, list], List[int], List[int]],
                           st_wrapper: SmrtTree, gene_trees: Dict[int, SmrtTree], registry: NameRegistry,
                           gene_mgr: 'GeneTreeManager', mul_mgr: 'MulTreeManager') -> Optional[TaskResult]:
        """
        Scores every candidate placement without building its MUL-tree.

        Single-target candidates are scored by TargetSweep: one O(n_G + N) pass per
        (donor clade, gene tree, allele assignment) yields the score for EVERY target.
        Multi-target candidates (nesting='model' with a duplicated recipient) are outside
        the sweep's model, so they are built and reconciled by the normal engine; the two
        score sets share one index space.

        MUL-trees are then materialised only for the selected candidates.
        """
        from .core import SpeciesIndex, TargetSweep

        if registry is None:
            registry = NameRegistry()

        step = "Indexing MUL-tree components"
        self.logger.report_step(step, "In progress...")
        
        # ---------------- 0. candidate index space -------------------------
        # One stable index per candidate, shared by the sweep, the eager engine, the
        # group pickles and the output files.
        meta, single, multi = mt_space
        if not meta:
            # Same outcome as the standard path, which still scores the input tree: the
            # task then reports its input score and no event (identical history).
            self.logger.log("No candidate placements to evaluate.", 'w')

        # ---------------- 1. species tree ---------------------------------
        st_wrapper.make_lca(registry)            # sweep needs depths; reconcile_sl needs RMQ
        st_flat = st_wrapper.flat_tree
        self._if_multi_labelled(st_flat, registry,
                            "The target sweep requires a singly labelled species tree (it models "
                            "one graft producing two copies). This input is multi-labelled - run "
                            "without --optim 4 for this task.", 'e')

        dup_cost, loss_cost = self.tcf.weights
        sw = TargetSweep(SpeciesIndex(st_flat), dup_cost, loss_cost)

        n2id = st_flat.name_id_to_node_id           # keyed by FULL name id, not pure
        h_id, clade_ids, valid_t, t_id_of = self._sweep_index(meta, single, st_flat, n2id, registry)

        by_h1: Dict[str, List[int]] = {}
        for c_idx in single:
            by_h1.setdefault(meta[c_idx][0], []).append(c_idx)

        donors = [(name, h_id[name]) for name in by_h1 if name in h_id]

        self.logger.report_step(step, f"Success: {len(donors)} donor clades")

        # ---------------- 2. gene trees: single-target sweep cap --------------------------
        if self.tcf.group_cap < NO_CAP:
            gene_mgr.filter_by_sweep_cap(gene_trees, st_flat, clade_ids, h_id, valid_t, registry)
        elif not multi:
            # When eager multi-target MTs exist, gene_mgr.cull() below writes the filtered
            # trees file once after multi-MT culling (avoiding a redundant write & log line).
            gene_mgr.write_filtered_trees(gene_trees, {}, max(gene_trees) + 1 if gene_trees else 0)
        if not gene_trees:
            return None

        # ---------------- 3. eager set: the input tree + multi-target MTs ---
        mul_trees: Dict[int, MulTree] = {0: MulTree(mt=st_wrapper)}
        if multi: mul_mgr.build(meta, mul_trees=mul_trees, keep=multi, label='eager ')

        if len(mul_trees) > 1:
            if not gene_mgr.cull(mul_trees, gene_trees, registry):
                return None                       # check-nums mode
            if not gene_trees:
                return None
            # cull owns the de-duplication decision (threshold + serial latch). Adopting
            # it here so the eager half and the swept half share ONE decision and one
            # signature pass, exactly as the standard pipeline does via main.
            self.rep_of = gene_mgr.rep_of
            eager_scores, _ = self.recon_all(mul_trees, gene_trees, registry, retmap=False)

        # Engine routed: route AFTER cull() so heavy/light never retain gene trees that
        # multi-target culling removed (keeping single-target and eager scores on the
        # exact same gene-tree set). Both engines are exact, so a candidate's score is
        # the sum of the two parts (proofs, Props. 3.3 and 4.3).
        heavy: Dict[int, SmrtTree] = {}
        if self.tcf.auto_route:
            heavy_ids = gene_mgr.route_by_sweep_work(gene_trees, st_flat, clade_ids, h_id, valid_t, registry,
                                                     n_mts=len(single))
            heavy = {g: gt for g, gt in gene_trees.items() if g in heavy_ids}
        light = {g: gt for g, gt in gene_trees.items() if g not in heavy}

        # ONE task-wide de-duplication decision over all surviving gene trees (reused by
        # light sweep, MT-0 scoring, heavy pairwise DP, and selected-winner collapsing;
        # heavy/light is a union of complete canon_sig classes).
        self._ensure_dedup(gene_trees, gene_mgr, registry)
        rep_of, unique_gts, weight_of_rep = self._dedup_views(light)

        # Score eager multi-MTs
        if len(mul_trees) == 1:
            from .core import PairwiseRecon
            pr = PairwiseRecon(dup_cost, loss_cost, STRICT_TARGETS)
            # For now, only the input tree: score it directly, no pool, no pickles. Over
            # EVERY gene tree, routed to the DP or not.
            _r, all_gts, all_weights = (self._dedup_views(gene_trees) if heavy
                                        else (rep_of, unique_gts, weight_of_rep))
            st_score = 0.0
            for g_idx, gt_flat in all_gts.items():
                s, _ = pr.reconcile_sl(gt_flat, st_flat, registry=registry)
                st_score += s * all_weights.get(g_idx, 1.0)
            eager_scores = [(0, round(st_score, 3))]

        all_scores: Dict[int, float] = dict(eager_scores)
        precomputed_maps: Dict[int, Dict[int, ReconResult]] = {}

        # Precise AUTO_COST high-map-demand check for engine 'routed' (catches cases below
        # main.py's cheap 0.7 shortcut where the measured sweep/DP ratio makes 1-pass
        # pairwise scoring + mapping faster than sweep + materialising K winners).
        total_candidates = len(meta) + (0 if self.tcf.mode == "no-st" else 1)
        n_best_est = self._resolve_n_best(total_candidates)
        auto_hd, auto_hd_thresh = (
            self._sweep_high_demand_auto(n_best_est, len(single), getattr(gene_mgr, 'last_route_costs', None))
            if (self.tcf.auto_route and single and n_best_est > 1) else (False, 1.0)
        )

        self._log_modes()

        if auto_hd:
            self.logger.report_step(
                f"Adaptive high map demand ({n_best_est}/{len(single)} > {auto_hd_thresh:.1%}); "
                f"scoring and mapping single-target MTs in one pairwise pass ({self.tcf.engine})", 'INFO')
            mul_mgr.build(meta, mul_trees=mul_trees, keep=single, label='routed ')
            single_mts = {c_idx: mul_trees[c_idx] for c_idx in single if c_idx in mul_trees}
            gene_mgr.collapse_groups(single_mts, gene_trees, registry, label='routed ', rep_of=self.rep_of)
            single_scores, precomputed_maps = self.recon_all(single_mts, gene_trees, registry, retmap=True)
            for c_idx, sc in single_scores:
                all_scores[c_idx] = sc
        else:
            # ---------------- 4. the sweep -------------------------------------
            step = "Sweeping candidate placements"
            self.logger.report_step(step, "In progress...")

            sweep_state = dict(st_flat=st_flat, flat_gts=unique_gts, weights=weight_of_rep,
                               dup_cost=dup_cost, loss_cost=loss_cost, valid_t=valid_t,
                               use_exact=self.tcf.use_exact, rule=self.tcf.unit_rule, use_gray=self.tcf.use_gray)
            results = self._dispatch_sweep(donors, sweep_state)

            for h1_name, c_idxs in by_h1.items():
                got = results.get(h1_name)
                if got is None:
                    continue
                vt, totals = got
                pos = {int(t): k for k, t in enumerate(vt)}
                for c_idx in c_idxs:
                    t_id = t_id_of.get(c_idx)
                    if t_id is not None and t_id in pos:
                        all_scores[c_idx] = round(float(totals[pos[t_id]]), 3)

            self.logger.report_step(step, f"Success: scored {len(all_scores)-1} candidates", full_update=True)

            # ---------------- 4b. engine routed: the heavy gene trees, by the pairwise DP -------
            if heavy:
                swept = [c for c in single if c in all_scores]
                heavy_mts: Dict[int, MulTree] = {}
                mul_mgr.build(meta, mul_trees=heavy_mts, keep=swept, label='heavy ')
                # Reuse the task-wide de-duplication map (restricted to `heavy`), since
                # route_by_sweep_work partitions by canon_sig (complete equivalence classes).
                gene_mgr.collapse_groups(heavy_mts, heavy, registry, label='heavy ', rep_of=self.rep_of)
                heavy_scores, _ = self.recon_all(heavy_mts, heavy, registry, retmap=False)
                for c_idx, sc in heavy_scores:
                    all_scores[c_idx] = round(all_scores[c_idx] + sc, 3)
                # These group files cover the heavy gene trees only: drop them, so that the
                # winners' groups are computed over every gene tree in step 6.
                for c_idx in heavy_mts:
                    (self.tcf.pickle_dir / f"{self.tcf.run_prefix}_{c_idx}_groups.pickle").unlink(missing_ok=True)

        if self.tcf.mode == "no-st":
            # The input tree is scored above only as part of the eager set. In no-st mode
            # it is not a candidate (the standard pipeline never builds index 0), so it
            # must not be ranked: otherwise, when nothing beats it, it is returned as the
            # best MUL-tree without maps.
            all_scores.pop(0, None)
            mul_trees.pop(0, None)

        sorted_scores = sorted(all_scores.items(), key=lambda kv: (kv[1], kv[0]))

        # ---------------- 5. selection (same policy as run()) ---------------
        n_best = self._resolve_n_best(len(sorted_scores))
        input_idx = 0 if 0 in mul_trees else None

        scores, input_score, valleys, method = self._distribute_scores(sorted_scores)
        target_idxs, passed_events = self.select_mts(n_best, sorted_scores, input_idx,
                                                    input_score, valleys)

        # ---------------- 6. materialise & map the winners only --------------------
        target_idxs_not_built = [i for i in target_idxs if i not in mul_trees]
        mul_mgr.build(meta, mul_trees=mul_trees, keep=target_idxs_not_built, label='selected ')

        target_idxs = [i for i in target_idxs if i in mul_trees]

        # Groups exist only for the eager (or routed-1pass) MTs; collapse for newly built winners.
        if target_idxs_not_built: gene_mgr.collapse_groups(
            {i: mul_trees[i] for i in target_idxs if i != 0}, gene_trees, registry, label='selected ',
            rep_of=self.rep_of)

        need_maps = [i for i in target_idxs if i not in precomputed_maps]
        if need_maps:
            precomputed_maps.update(self.recon_lowest_maps(need_maps, mul_trees, gene_trees, registry))
        detailed_res = {i: precomputed_maps[i] for i in target_idxs if i in precomputed_maps}

        return self._finalise(sorted_scores, mul_trees, gene_trees, detailed_res, passed_events,
                              scores, input_score, valleys, method, meta=meta)

    def run_mswdp(
        self,
        mt_space: Tuple[Dict[int, list], List[int], List[int]],
        st_wrapper: SmrtTree,
        gene_trees: Dict[int, SmrtTree],
        registry: NameRegistry,
        gene_mgr: 'GeneTreeManager',
        mul_mgr: 'MulTreeManager',
    ) -> Optional[TaskResult]:
        """
        Engine `mswdp`: Unified polynomial Multi-Graft Target-Swept DP (Theorems 4.6-4.8,
        Proposition 4.9).

        Scores EVERY single-target (c = 2) AND multi-target (c = m + 1 >= 3) candidate
        directly in vectorized target space without building MUL-trees, collapsing groups,
        or enumerating (2c - 1)^g allele assignments. Only the winning top-n_best MUL-trees
        are materialized at the end for exact canonical DP mapping.
        """
        import math
        from .core import PairwiseRecon, SpeciesIndex, decompose_target_blocks

        if registry is None:
            registry = NameRegistry()

        step = "Indexing MUL-tree components"
        self.logger.report_step(step, "In progress...")

        meta, single, multi = mt_space
        if not meta:
            self.logger.log("No candidate placements to evaluate.", 'w')

        # ---------------- 1. species tree ---------------------------------
        st_wrapper.make_lca(registry)
        st_flat = st_wrapper.flat_tree
        self._if_multi_labelled(
            st_flat, registry,
            "Engine mswdp requires a singly labelled species tree in the reconciliation "
            "namespace. This input is multi-labelled - run with --engine dp.", 'e',
        )

        dup_cost, loss_cost = self.tcf.weights
        S = SpeciesIndex(st_flat)
        n2id = st_flat.name_id_to_node_id
        cs_st = st_flat.children_start

        def st_id(name: str) -> Optional[int]:
            return n2id.get(registry.get_id(name))

        # Resolve donors and deduplicated target tuples across ALL candidates (single + multi)
        h_id: Dict[str, int] = {}
        h_sp_by_id: Dict[int, Set[int]] = {}
        tuple_to_uid: Dict[Tuple[int, ...], int] = {}
        unique_tuples: List[Tuple[int, ...]] = []
        cand_info: List[Tuple[int, int, int]] = []   # (c_idx, h_node_id, unique_tuple_id)
        tin = S.tin

        for c_idx, (h1_name, matches) in meta.items():
            hid = h_id.get(h1_name)
            if hid is None:
                hid = st_id(h1_name)
                if hid is None:
                    continue
                h_id[h1_name] = hid
                h_sp_by_id[hid] = {
                    S.node_of_species[st_flat.node_to_name_id[v]]
                    for v in range(S.n)
                    if S.is_desc(v, hid) and cs_st[v] == cs_st[v + 1]
                }
            t_ids = [st_id(m.name) for m in matches]
            if any(t is None for t in t_ids):
                continue
            st_tup = tuple(sorted((int(t) for t in t_ids), key=lambda v: tin[v]))
            uid = tuple_to_uid.get(st_tup)
            if uid is None:
                uid = len(unique_tuples)
                tuple_to_uid[st_tup] = uid
                unique_tuples.append(st_tup)
            cand_info.append((c_idx, hid, uid))

        # Forest block decomposition (Theorem 4.6) across all unique single- and multi-target tuples
        raw_blocks = decompose_target_blocks(S, unique_tuples) if unique_tuples else []
        # Map each unique_tuple_id -> (block_idx, q_pos)
        uid_loc: Dict[int, Tuple[int, int]] = {}
        for b_idx, (_roots, orig_uids, _tmat) in enumerate(raw_blocks):
            for q_pos, uid in enumerate(orig_uids):
                uid_loc[uid] = (b_idx, q_pos)

        # Group candidates by (block_idx, h_id) -> [(c_idx, q_pos), ...]
        by_block_donor: List[Dict[int, List[Tuple[int, int]]]] = [{} for _ in raw_blocks]
        for c_idx, hid, uid in cand_info:
            b_idx, q_pos = uid_loc[uid]
            by_block_donor[b_idx].setdefault(hid, []).append((c_idx, q_pos))

        block_specs: List[Tuple] = []
        for b_idx, (roots, _orig_uids, tmat) in enumerate(raw_blocks):
            d_entries = [
                (hid, h_sp_by_id[hid], cands)
                for hid, cands in by_block_donor[b_idx].items()
            ]
            if d_entries:
                block_specs.append((roots, tmat, d_entries))

        self.logger.report_step(
            step,
            f"Success: {len(h_id)} donors, {len(block_specs)} block(s)",
        )

        # ---------------- 2. optional explicit cap filtering (-c) ---------------
        mul_trees: Dict[int, MulTree] = {0: MulTree(mt=st_wrapper)}
        if self.tcf.group_cap < NO_CAP:
            if single:
                _hid_s, clade_ids_s, valid_t_s, _ = self._sweep_index(meta, single, st_flat, n2id, registry)
                gene_mgr.filter_by_sweep_cap(gene_trees, st_flat, clade_ids_s, _hid_s, valid_t_s, registry)
                if not gene_trees:
                    return None
            if multi:
                # Preserve exact ENGINE_RULE cap parity when an explicit -c was supplied by the user
                mul_mgr.build(meta, mul_trees=mul_trees, keep=multi, label='cap-check ')
                if not gene_mgr.cull(mul_trees, gene_trees, registry):
                    return None
                if not gene_trees:
                    return None
                self.rep_of = gene_mgr.rep_of
        else:
            gene_mgr.write_filtered_trees(gene_trees, {}, max(gene_trees) + 1 if gene_trees else 0)
            if not gene_trees:
                return None

        # ---------------- 3. gene-tree de-duplication & input tree (MT 0) -------
        self._ensure_dedup(gene_trees, gene_mgr, registry)
        _rep_of, unique_gts, weight_of_rep = self._dedup_views(gene_trees)

        pr = PairwiseRecon(dup_cost, loss_cost, STRICT_TARGETS)
        st_score = 0.0
        for g_idx, gt_flat in unique_gts.items():
            s, _ = pr.reconcile_sl(gt_flat, st_flat, registry=registry)
            st_score += s * weight_of_rep.get(g_idx, 1.0)
        all_scores: Dict[int, float] = {0: round(st_score, 3)}

        self._log_modes()

        # ---------------- 4. unified target-swept DP across ALL blocks ----------
        step = "Sweeping candidate placements"
        self.logger.report_step(step, "In progress...")

        if block_specs and unique_gts:
            gt_items = [(g_idx, gt_flat, weight_of_rep.get(g_idx, 1.0))
                        for g_idx, gt_flat in unique_gts.items()]
            n_uniq = len(gt_items)
            n_procs = max(1, self.n_procs)
            # Evenly balance across workers (avoiding 2x tail imbalance when n_uniq > 64 * n_procs)
            chunk_size = max(1, math.ceil(n_uniq / n_procs))
            chunks = [gt_items[i:i + chunk_size] for i in range(0, n_uniq, chunk_size)]

            # Avoid Windows spawn overhead (~2.5s) on small/medium inputs where in-process finishes faster
            min_par: Optional[int] = None
            if not _USE_FORK and self.pool._pool is None and len(h_id) * n_uniq < 35000:
                min_par = len(chunks) + 1

            worker_state = {
                'st_flat': st_flat,
                'dup_cost': dup_cost,
                'loss_cost': loss_cost,
                'block_specs': block_specs,
            }
            accum: Dict[int, float] = {}
            for partial in self._imap(_worker_mswdp_chunk, chunks, worker_state,
                                      desc="# Sweeping  ", unit="chunk", min_parallel=min_par):
                for c_idx, val in partial.items():
                    accum[c_idx] = accum.get(c_idx, 0.0) + val

            for c_idx, val in accum.items():
                all_scores[c_idx] = round(val, 3)

        self.logger.report_step(step, f"Success: scored {len(all_scores) - 1} candidates", full_update=True)

        if self.tcf.mode == "no-st":
            all_scores.pop(0, None)
            mul_trees.pop(0, None)

        sorted_scores = sorted(all_scores.items(), key=lambda kv: (kv[1], kv[0]))

        # ---------------- 5. selection & delayed MT construction ----------------
        n_best = self._resolve_n_best(len(sorted_scores))
        input_idx = 0 if 0 in mul_trees else None

        scores, input_score, valleys, method = self._distribute_scores(sorted_scores)
        target_idxs, passed_events = self.select_mts(n_best, sorted_scores, input_idx,
                                                     input_score, valleys)

        target_idxs_not_built = [i for i in target_idxs if i not in mul_trees]
        mul_mgr.build(meta, mul_trees=mul_trees, keep=target_idxs_not_built, label='selected ')
        target_idxs = [i for i in target_idxs if i in mul_trees]

        if target_idxs_not_built:
            gene_mgr.collapse_groups(
                {i: mul_trees[i] for i in target_idxs_not_built if i != 0},
                gene_trees, registry, label='selected ', rep_of=self.rep_of,
            )

        detailed_res = self.recon_lowest_maps(target_idxs, mul_trees, gene_trees, registry)
        return self._finalise(sorted_scores, mul_trees, gene_trees, detailed_res, passed_events,
                              scores, input_score, valleys, method, meta=meta)

    # --------------------------------------------------------------------------
    # OUTPUT FUNCTIONS
    # --------------------------------------------------------------------------

    @staticmethod
    def score_to_str(score: Union[int, float]) -> str:
        if isinstance(score, float):
            return f"{score:.3f}"
        return str(score)
    
    def plot_score_distribution(self, scores: List[int], input_score: Optional[float],
                                valleys: Tuple[float, float, float],
                                method: str = '') -> None:
        import matplotlib
        matplotlib.use('Agg') # headless: safe on HPC nodes and in workers
        import matplotlib.pyplot as plt

        step = "Plotting score distribution"
        self.logger.report_step(step, "In progress...")

        plt.figure(figsize=(10, 6))
        plt.hist(scores, bins=30, color='lightgray', edgecolor='black')
        first_v, left_v, right_v = valleys

        # Plot vertical lines for input tree score and the valleys if present
        if input_score is not None:
            plt.axvline(x=input_score, color='red', linestyle='--', label='Input Tree Score')
            plt.axvline(x=left_v, color='green', linestyle='--')
            plt.axvline(x=right_v, color='green', linestyle='--')
        if method:
            plt.axvline(x=first_v, color='green', linestyle='--', label=f'Valleys ({method})')

        plt.legend()
        plt.title('Score Distribution of MUL-trees')
        plt.xlabel('Score')
        plt.ylabel('Frequency')
        plt.grid(axis='y', alpha=0.75)
        
        p = Path(self.tcf.output_dir) / f"{self.tcf.run_prefix}-score_distribution.png"
        plt.savefig(p)
        plt.close()
        
        self.logger.report_step(step, "Success")

    def write_detailed(self, detailed_res: Dict[int, Dict[int, ReconResult]],
                       gene_trees: Dict[int, SmrtTree]) -> None:

        def map_formatter(name: str, maps: Dict[str, List[str]], dups: Dict[str, int]) -> str:
            """
            Dynamically injects [Map-Dup] labels into the Newick string 
            using a formatter, completely avoiding slow tree copying/mutation.
            """
            if name in maps:
                cur_map = maps[name][0]
                # Append '+' if it mapped to the H1 (Base) copy
                if "*" not in cur_map: cur_map += "+"
                # Format: Node<|Map-Dups|> -> Node[Map-Dups]
                return f"{name}<|{cur_map}-{dups.get(name, 0)}|>"
            return name
        
        step = "Writing detailed output file"
        self.logger.report_step(step, "In progress...")
        
        p = Path(self.tcf.output_dir) / f"{self.tcf.run_prefix}-detailed.txt"
        with open(p, 'w') as f:
            
            header = "mul.tree\tgene.tree\tdups\tlosses\ttotal.score"
            header += "\tmaps\n" if self.to_map != 0 else "\n"
            f.write(header)

            for mul_idx, res_dict in detailed_res.items():

                f.write(f"# MUL-tree {mul_idx}\n")
                for gene_idx, res in res_dict.items():

                    # Handle multiple maps if present (with maps by DP, only the first in
                    # canonical order is kept, and n_maps counts the tied ones)
                    if (maps_len := (res.n_maps or len(res.maps))) > 1:
                        shown = "" if res.n_maps is None else " (the first in canonical order shown)"
                        f.write(f"# GT-{gene_idx+1} to MT-{mul_idx}\t{maps_len} maps found!{shown}\n")
                        
                    gt_obj = gene_trees[gene_idx]
                    score_str = self.score_to_str(res.score)
                    for map_obj in res.maps:
                        if self.to_map:
                            map_str = gt_obj.to_str(
                                internals=True,
                                name_formatter=map_formatter,
                                maps=map_obj.cor,
                                dups=map_obj.dups
                            )
                            map_str = '\t' + map_str.replace("<|", "[").replace("|>", "]") # Avoid Newick issues with angle brackets
                        else:
                            map_str = ''
                        f.write(f"{mul_idx}\t{gene_idx+1}\t{map_obj.n_dups}\t{map_obj.n_losses}\t{score_str}{map_str}\n")
                                 
        self.logger.report_step(step, f"Success: recorded {len(detailed_res)} trees{' with maps' if self.to_map else ''}")

    def write_scores_and_counts(self, sorted_scores: List[Tuple[int, Union[int, float]]],
                                mul_trees: Dict[int, MulTree],
                                detailed_res: Dict[int, Dict[int, ReconResult]],
                                meta: Optional[Dict[int, Tuple[str, List]]] = None) -> None:
        step = "Writing main output files"
        self.logger.report_step(step, "In progress...")

        p = Path(self.tcf.output_dir) / f"{self.tcf.run_prefix}-scores.txt"
        with open(p, 'w') as f:
            f.write("mul.tree\th1.node\thx.nodes\tscore\tlabeled.tree\n")
            for idx, score in sorted_scores:
                mul_data = mul_trees.get(idx)
                if mul_data is not None:
                    tree_str = mul_data.to_marked_str()
                    h1_name = mul_data.h1_node.name if mul_data.h1_node else "NA"
                    hx_names = ",".join(n.name for n in mul_data.hx_sisters) \
                        if mul_data.hx_sisters else "NA"
                elif meta and idx in meta:
                    # Swept candidate that was never built: report it from its metadata.
                    h1_name, matches = meta[idx]
                    hx_names = ",".join(n.name for n in matches)
                    tree_str = "NOT_BUILT"
                else:
                    raise RuntimeError(f"Index {idx} not found in mul_trees or meta; cannot write scores.")
                f.write(f"{idx}\t{h1_name}\t{hx_names}\t{self.score_to_str(score)}\t{tree_str}\n")

        self.write_dup_loss(detailed_res, mul_trees)

        self.logger.report_step(step, "Success")

    def write_dup_loss(self, detailed_res: Dict[int, Dict[int, ReconResult]],
                       mul_trees: Dict[int, MulTree]) -> None:
        p_dup = Path(self.tcf.output_dir) / f"{self.tcf.run_prefix}-dup-counts.txt"
        with open(p_dup, 'w') as f:
            f.write("mul.tree\tnode\tdups\tlosses\n")
            for mul_idx, res_dict in detailed_res.items():
                mul_data = mul_trees[mul_idx]
                hybrid_clade = mul_data.h_clade
                ordered_nodes = mul_data.mt.node_order

                # Pre-fill dictionary with 0s to guarantee NO missing rows
                main_dups = {node: 0 for node in ordered_nodes}
                main_losses = main_dups.copy()

                # Accumulate counts
                for _g_idx, res in res_dict.items():
                    first_map = res.maps[0]
                    cor_maps = first_map.cor
                    for gt_node, count in first_map.dups.items():
                        if count > 0:
                            map_node = cor_maps[gt_node][0]
                            main_dups[map_node] += count
                    for gt_node, count in first_map.losses.items():
                        if count > 0:
                            map_node = cor_maps[gt_node][0]
                            main_losses[map_node] += count

                # Write ordered output
                for node in ordered_nodes:
                    out_node = node + "+" if node in hybrid_clade else node
                    f.write(f"{mul_idx}\t{out_node}\t{main_dups[node]}\t{main_losses[node]}\n")