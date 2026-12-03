import os

# --- CLUSTER ENVIRONMENT SAFETY ---
# For imports of C-level libraries such as numpy to run in single-threaded mode,
# allowing Grandma's Process Pool to manage the parallelism without contention.
# May not be the best idea to set this globally, but TBD.
# Must appear before any imports of such libraries.
"""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
"""

import sys
import random
import dataclasses
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List, Union, Set

from .config import InitParser, GlobalContext, TaskConfig
from .flow import FlowManager
from .logger import GranLogger, LogInheritance
from .models import SmrtTree, MulTree, NameRegistry, TaskResult, HistoryType, ConcurrTask, TreeCache
from .ops import TreeLoader, GeneTreeManager, MulTreeManager
from .orthology import OrthologyLabeler
from .reconcile import Reconciler
from .parallel import WorkPool

import psutil
HAS_PSUTIL = psutil is not None

import multiprocessing.pool

# --- Top-level Helper Functions --- #

# --- Helper Classes for Nested Parallelism ---
class NoDaemonProcess(multiprocessing.Process):
    """A Process that can spawn children."""
    def _get_daemon(self):
        return False
    def _set_daemon(self, value):
        pass
    daemon = property(_get_daemon, _set_daemon)

class NoDaemonPool(multiprocessing.pool.Pool):
    """A Pool that creates NoDaemonProcesses, allowing nested pools."""
    def Process(self, *args, **kwds):
        proc = super(NoDaemonPool, self).Process(*args, **kwds)
        proc.__class__ = NoDaemonProcess
        return proc

# --- Standalone workers function supporting parallel processing --- #

def task_worker(
        payload: ConcurrTask, context: GlobalContext, config: TaskConfig,
        verbosity: int = 0, label: str = '', parent_logger: Optional[GranLogger] = None
    ) -> Tuple[str, Optional[TaskResult], Dict[str, Any], LogInheritance, str]:
    """
    Unified worker for both Sequential (Full) and Binary (Split) modes.
    Returns: (task_id, result, updates, logger_inheritance, search_state_id)
    """
    st, gts, task_id, search_state_id = payload

    out = context.get_task_dir(task_id, search_state_id, is_beam= config.n_best != 1 )
    out.mkdir(parents=True, exist_ok=True)
    # Note: pickle_dir is a property of TaskConfig derived from output_dir, 
    # so we don't set it via replace.

    # Create local TaskConfig for this step
    iter_tcf = config.update(output_dir=out, st=st, gts=gts)

    # Create local GlobalContext (e.g., to override verbosity for workers)
    iter_ctx = context.update(verbosity=verbosity)

    # If no parent logger provided (preferred in multiprocessing)
    # create logger without forwarding to parent
    iter_logger = GranLogger(iter_tcf.log_file, verbosity, context.debug, parent_logger=parent_logger, no_log=context.nolog, label=label)

    # BETA: TEMP FIX: If st is a GrandmaTree object (passed from split mode), refresh it
    if hasattr(st, 'refresh'):
        st.refresh()

    # Execute Task
    # Task.execute returns (StepResult, updates)
    # 'updates' contains ONLY the hydrated persistent config data (parsed ploidies, etc.)
    iter_logger.start_info(iter_ctx, iter_tcf)
    task = Task(iter_ctx, logger=iter_logger)
    res, updates = task.execute(iter_tcf)

    # Only the selected MUL-trees are read downstream (events, maps, the best tree); on
    # the pairwise path the result otherwise carries every candidate, which is pickled
    # back whenever the task ran in a pool worker.
    if res is not None:
        res = res.trimmed()

    return task_id, res, updates, iter_logger.inheritance, search_state_id

# --- Core Classes --- #

class Task:
    """
    Represents a discrete execution unit of GRAMPA analysis.
    It contains its own logger and configuration state specific to this execution.
    It does not know about iteration history or other runs.
    """
    def __init__(self, context: GlobalContext, logger: GranLogger = None):
        self.ctx = context
        self.logger = logger
        
        # State containers
        self.spec_tree = None
        self.gene_trees = {}
        self.mul_trees = {}
        self.registry = NameRegistry()
        
        # Components
        self.reconciler = None
        self.mul_mgr = None
        self.gene_mgr = None
             
    def reconciler_uses_sweep(self, tcf: TaskConfig) -> bool:
        """
        The sweep models ONE graft of a donor clade above ONE target, on a species tree
        that is singly labelled in name space. Every task the iterative modes create
        satisfies that: serial relabelling renames each copy (A -> A|i.k) and split
        partitioning trims copies, so no task's input carries two leaves of one name.
        Candidates that do need several simultaneous grafts (multi-target MTs, nesting
        'model') are never swept: run_sweep routes them to PairwiseRecon in the same index
        space. A raw multi-labelled input is rejected inside run_sweep, and predefined
        reticulations (MUL-tree input) take the standard path here.
        """
        plan = getattr(tcf, 'recovery', None)
        return tcf.use_sweep and tcf.mode not in ("st-only", "check-nums", "repair", "build-mts") \
            and not (plan is not None and plan.pending(tcf.st))
    
    def execute(self, tcf: TaskConfig) -> Tuple[Optional[TaskResult], Dict[str, Any]]:

        # Setup task
        Path(tcf.output_dir).mkdir(parents=True, exist_ok=True)
        if not self.logger:
            # Create a new logger if one wasn't passed
            log_file = Path(tcf.output_dir) / f"{tcf.run_prefix}.log"
            self.logger = GranLogger(log_file, self.ctx.verbosity, self.ctx.debug, no_log=self.ctx.nolog)

        if self.ctx.norun:
            return self.logger.norun_banner(), {}

        self.logger.report_step("", "", start=True, enable_benchmark=self.ctx.bench)

        # Load Species Tree
        self.spec_tree = TreeLoader.spec_tree(tcf, self.logger, root_str=self.ctx.root_spec)

        # If the ST is None, terminal label-sp mode successfully finished or a warning was logged. Exit smoothly.
        if not self.spec_tree:
            return self.logger.end_report(), {}

        self.mul_trees: Dict[int, MulTree] = {}
        mt_space = None

        if tcf.mode != "repair":
            # Re-init component with current task
            self.mul_mgr = MulTreeManager(tcf, self.spec_tree, self.logger)

            if self.reconciler_uses_sweep(tcf):
                # Enumerate valid H1/H2 pairings; build nothing yet.
                mt_space, h1_nodes, h2_nodes, ploidies = self.mul_mgr.index(
                    self.ctx.nesting, self.ctx.strict_max, self.ctx.allow_redun, sweep_mode=True)
                if not mt_space:
                    return self.logger.end_report(), {}
            else:
                # Build MUL-Trees
                self.mul_trees, h1_nodes, h2_nodes, ploidies = self.mul_mgr.index(
                    self.ctx.nesting, self.ctx.strict_max, self.ctx.allow_redun)
                # If build() returns an empty dict, a terminal mode (count-mts or build-mts) successfully finished or a warning was logged. Exit smoothly.
                if not self.mul_trees:
                    return self.logger.end_report(), {}
                if self.mul_mgr.guided:
                    # Recovery grafts of a MUL-tree input: every one is part of the input, so
                    # none is held to the cutoff - the beam only ranks them by score.
                    tcf = tcf.update(cutoff=('none', 'abs', 0))

        # Load Gene Trees, returns None only in Repair Mode
        self.gene_trees = TreeLoader.gene_trees(
            tcf, self.logger, self.spec_tree, registry=self.registry)
        if self.gene_trees is None:
            return self.logger.end_report(), {}

        # One pool for the whole task, shared by collapse, reconcile and sweep. Under
        # spawn it is created once and reused across every stage (interpreter start-up
        # and the package re-import are paid once); under fork it is re-forked whenever
        # the payload changes, which costs ~1 ms.
        self.pool = WorkPool(self.ctx.num_processes, spill_dir=tcf.pickle_dir,
                             logger=self.logger, name=tcf.run_prefix)
 
        # Re-init component with current task
        self.reconciler = Reconciler(
            tcf, self.logger, self.ctx.num_processes, self.ctx.pickles, self.ctx.maps, pool=self.pool)
        self.gene_mgr = GeneTreeManager(
            tcf, self.logger, self.ctx.num_processes, self.ctx.pickles, pool=self.pool)

        try:
            if mt_space is not None:
                # Sweep pipeline owns culling: it filters by the group cap itself, then culls
                # only the MUL-trees it actually builds.
                step_result = self.reconciler.run_sweep(
                    mt_space, self.spec_tree, self.gene_trees,
                    self.registry, self.gene_mgr, self.mul_mgr)
                if step_result is None:
                    # Nothing to score: no candidate placement survived the constraints
                    # (e.g. ploidy priors), or no gene tree survived the cap.
                    return self.logger.end_report(), {}
            else:
                # Collapse & Filter Groups
                # Note: In iterative modes, we are filtering the *memory* gene trees, 
                # which effectively filters them for subsequent iterations too.
                # TBD ?
                if not self.gene_mgr.cull(self.mul_trees, self.gene_trees, self.registry):
                    # check-nums mode: cull returns False after logging the counts and handling pickles.
                    return self.logger.end_report(), {}
                self.reconciler.rep_of = self.gene_mgr.rep_of        # decided once, reused
                # Reconciliation and MUL-tree Selection
                step_result = self.reconciler.run_recon(self.mul_trees, self.gene_trees, self.registry)
                if self.mul_mgr.guided and step_result is not None:
                    step_result = dataclasses.replace(step_result, guided=True)
                """if not step_result.sorted_scores:
                    self.logger.write("No valid MUL-trees scored.", level=1)
                    return None"""

        finally:
            # Under spawn the pool is deliberately long-lived, so the process would exit
            # with live children without this. cleanup() is idempotent and also removes
            # the spill files.
            self.pool.cleanup()
        
        # Extract Best Result from StepResult properties: kept_mul_maps is Dict[mul_idx, Dict[g_idx, Maps]]
        min_idx = step_result.mt_idx()
        min_data = step_result.mul_trees[min_idx]
        min_maps = step_result.kept_mul_maps[min_idx]
        
        # Orthology (TBD)
        if self.ctx.orth_opt and min_maps:
            # OrthologyLabeler expects dict of results. We pass min_maps directly.
            # NOTE: OrthologyLabeler might need adjustment if it expects a list vs dict, 
            # but standard dict iteration works for both.
            # We pass keys as gene_num, values as ReconResult
            # OrthologyLabeler.run signature: gene_trees, min_maps_dict
            # But ReconResult wraps maps. Orthology.py uses res[3] (maps) and res[4] (dups)
            # or attributes if updated. Assuming strict compat, we pass the wrapper.
            OrthologyLabeler.run(self.gene_trees, min_maps, min_data.mt, 
                                min_data.h_clade, tcf.output_dir, tcf.run_prefix)

        # Final Cleanup and Prep for Next Iteration
        self.gene_mgr.handle_pickles()

        # Important:
        # ST and GTs are not needed here, as they are prepared from StepResult in FlowManager; do NOT pass them here!
        tcf_updates = {
            'ploidies': ploidies,
            #'h1_nodes': h1_nodes, to be supported later
            #'h2_nodes': h2_nodes, to be supported later
            'repair': 'none', # Disable repair for subsequent runs
            'dedup_latch_next': self.gene_mgr.dedup_latch_next if self.gene_mgr else True,
        }

        return step_result, tcf_updates
        
class Engine:
    """
    Orchestrates the analysis flow based on the selected mode.
    Manages global state and sub-runs.
    """
    def __init__(self, context: GlobalContext, config: TaskConfig):
        self.ctx = context
        self.tcf = config
        
        # In Single mode, we don't need a separate engine logger.
        # In Full mode, we might want a flow logger.
        self.flow_logger = GranLogger(self.ctx.log_file, self.ctx.verbosity, self.ctx.debug, no_log=self.ctx.nolog, clear_log=False)
        """# In resume, append to log, don't clear
        is_resume = (self.tcf.history is not None and len(self.tcf.history) > 0)
        self.flow_logger = GrandmaLogger(log_path, self.cfg.verbosity, clear_log=not is_resume)"""

        # Flow Manager for Iterative Modes, lazy init
        self.flow_mgr = None

        # Seed Initialization
        if 'numpy' in sys.modules:
            import numpy; numpy.random.seed(self.ctx.seed)
        else:
            random.seed(self.ctx.seed)

    def run(self) -> Dict[str, Union[SmrtTree, HistoryType, Any]]:

        run_mode = self.tcf.mode
        recovering = self._load_mul_input(run_mode)
        # Init FlowManager for any iterative mode, and single - to return history.
        # Recovering a MUL-tree input is serial, whatever the mode that follows it.
        flow_mode = "full" if recovering and run_mode in ("single", "st-only", "no-st") else run_mode
        if run_mode in ("full", "split", "mixed", "single", "st-only", "no-st") and not self.ctx.norun:
            self.flow_mgr = FlowManager(self.ctx, flow_mode, self.flow_logger)

        self.flow_logger.start_info(self.ctx, self.tcf)

        final_smtree = None
        if recovering:
            final_smtree = self.run_recovered(run_mode)
        elif run_mode == "mixed":
            final_smtree = self.run_mixed()
        elif run_mode == "full":
            final_smtree = self.run_full()
        elif run_mode == "split":
            final_smtree = self.run_split()
        else:
            final_smtree = self.run_noniter()

        if final_smtree:
            final_smtree.write_forms(self.ctx.root_dir)
            is_iter = run_mode in ("full", "split", "mixed") or recovering
            task_tree_ascii = self.flow_mgr.create_problem_tree_ascii() if is_iter else None
            # Visualize with reticulate tree's built-in function (requires matplotlib)
            rt = final_smtree.to_rt() if self.ctx.debug else None
            orig_tree = TreeLoader.spec_tree(self.tcf, GranLogger.dummy()).ete_tree
            self.flow_logger.final_report(final_smtree, orig_tree, rt, task_tree_ascii, is_iter, self.ctx.plot)

        return {
            'final_tree': final_smtree,
            'history': self.ctx.history,
            'maps': None # to be supported later
        }

    # ------------------------------------------------------------------------------
    # MUL-tree (or network) input: recover its events, then search on
    # ------------------------------------------------------------------------------

    def _load_mul_input(self, run_mode: str) -> bool:
        """
        Reads the species tree up front when it is a MUL-tree or a network, so that the run
        knows it must first recover the input's events (TreeLoader._mul_input attaches the
        plan to the config). The run then starts from the backbone, held in memory.
        """
        if self.ctx.norun or run_mode not in ("single", "full", "split", "mixed", "st-only", "no-st"):
            return False
        if isinstance(self.tcf.st, SmrtTree) or not TreeLoader.peek_is_mul(self.tcf):
            return False
        if self.ctx.start_pt:
            self.flow_logger.log("Resuming a run whose input is a MUL-tree is not supported; run with "
                                 "--start 0 (or remove the output directory).", 'e')
        st = TreeLoader.spec_tree(self.tcf, self.flow_logger, root_str=self.ctx.root_spec)
        plan = getattr(self.tcf, 'recovery', None)
        if st is None or plan is None:
            return False
        self.tcf = self.tcf.update(st=self._best_backbone(plan, st))
        return True

    def _best_backbone(self, plan, first: SmrtTree) -> SmrtTree:
        """
        The backbone with the lowest score, as the run's input tree: the reference of the
        first depth (its 'In' score), so that the recovered events' deltas measure what
        they add to the best tree without them. The choice of decomposition does not depend
        on it (the first depth tries the grafts of every backbone, and universes are ranked
        by their final scores). Scored over all gene trees, unweighted, with the
        singly-labelled engine; on any failure the first backbone is kept.
        """
        if len(plan.backbones) == 1:
            return first
        from .core import PairwiseRecon
        from .recover import backbone_tree
        try:
            registry = NameRegistry()
            gts = TreeLoader.gene_trees(self.tcf.update(repair='none', mode='full'), GranLogger.dummy(),
                                        first, registry=registry)
            pr = PairwiseRecon(*self.tcf.weights, True)
            for gt in gts.values():
                gt.make_flat(registry)
            best, best_score = first, None
            for b in plan.backbones:
                tree = first if b == plan.backbones[0] else SmrtTree(tree_obj=backbone_tree(b))
                tree.make_lca(registry)
                score = sum(pr.reconcile_sl(gt.flat_tree, tree.flat_tree, registry=registry)[0]
                            for gt in gts.values())
                if best_score is None or score < best_score:
                    best, best_score = tree, score
        except Exception as e:
            self.flow_logger.log(f"Could not score the backbones of the input MUL-tree ({e}); "
                                 f"the first one is the input tree.", 'w')
            return first
        self.flow_logger.log(f"Input tree: the best of {len(plan.backbones)} backbones of the input "
                             f"MUL-tree (score {best_score} over all gene trees).", 'i')
        return best

    def run_recovered(self, run_mode: str) -> SmrtTree:
        """
        Two stages for a MUL-tree input M (grampack.recover):
          1. Recovery: serial depths whose candidates are the single grafts that lead to M.
             Every graft passes (it is part of the input); the beam keeps the best-scoring
             ones, so several backbones and orderings are explored, and the universe
             ranking picks the decomposition with the minimum score. Universes reach M
             after different numbers of grafts; each waits until all have.
          2. Continuation from every universe that reached M, at the common depth D, in the
             requested mode: 'st-only' stops at M (scoring only), 'single' / 'no-st' add one
             depth, serial goes on as usual, split / mixed start their split regime from M as
             mixed mode does from its serial tree. --iter and the mixed switch count the
             depths after D.
        """
        plan = self.tcf.recovery
        fm = self.flow_mgr
        self.flow_logger.title_banner("Recovering the events of the input MUL-tree")
        self.flow_logger.log(f"Input MUL-tree: {plan.describe()}. Its grafts are placed first, each "
                             f"accepted whatever its score; the best-scoring decomposition is kept.", 'i')

        perm_tcf = self.tcf.update(mode="full")
        root = (self.tcf.st, self.tcf.gts, (0, 0), "S0")
        self.recovered: List[ConcurrTask] = []
        self._run_serial([root], float('inf'), perm_tcf, hold=plan)
        if not self.recovered:
            self.flow_logger.log("No universe reached the input MUL-tree.", 'e')

        D = max(t[2][0] for t in self.recovered)
        held = [(st, gts, (D, 0), state) for st, gts, _tid, state in self.recovered]
        self.flow_logger.log(f"Recovery finished: {len(held)} universe(s) reached the input MUL-tree "
                             f"(after {plan.n_events[0]} to {plan.n_events[1]} grafts); the search "
                             f"continues from depth {D}.", 'i')
        self._log_exact_input_score(plan, [t[3] for t in held])

        max_iter = self.ctx.max_iter
        split_root = None
        # From here on, the search is the ordinary one: no more guided grafts.
        perm_tcf = perm_tcf.update(recovery=None)
        if run_mode == "st-only":
            self.flow_logger.log("Mode 'st-only': the input MUL-tree is scored, no further event is searched.", 'i')
        elif run_mode in ("single", "no-st"):
            self.flow_logger.title_banner("Single search from the input MUL-tree")
            self._run_serial(held, D + 1, perm_tcf)
        elif run_mode == "full":
            self.flow_logger.title_banner("Fully Sequential Mode from the input MUL-tree")
            self._run_serial(held, D + max_iter, perm_tcf)
        elif run_mode == "split":
            self.flow_logger.title_banner("Binary Split Mode from the input MUL-tree")
            split_root = (D, 0)
            fm.switch_override = fm.navigator.switch = D
            self._run_split_loop(held, split_root, perm_tcf.update(mode="split"), stop_depth=D + max_iter)
        elif run_mode == "mixed":
            switch = D + self.ctx.mixed_switch
            fm.switch_override = fm.navigator.switch = switch
            self.flow_logger.title_banner("Mixed Mode from the input MUL-tree")
            frontier, perm_tcf = self._run_serial(held, min(switch, D + max_iter), perm_tcf.update(mode="mixed"))
            if frontier and switch < D + max_iter:
                split_root = (switch, 0)
                self._run_split_loop(frontier, split_root, perm_tcf, stop_depth=D + max_iter)

        final_tree = self._final_tree(split_root=split_root)
        self.flow_logger.title_banner("Run from the input MUL-tree finished")
        return final_tree

    def _log_exact_input_score(self, plan, recovered_states: List[str]) -> None:
        """
        Logs the exact score of the input MUL-tree - every gene copy free to map to any copy
        of its species (proofs Thm. 6.3) - beside the best recovered decomposition's score.
        The recovered scores fix each event's maps before the next event (serial regime), so
        they are upper bounds; the gap is what that costs on this input.
        """
        from .rescore import exact_score
        from .recover import backbone_tree
        fm = self.flow_mgr
        nodes = fm.tracker.state['nodes']
        recovered = []
        for s in recovered_states:
            node = nodes.get(s)
            if node and node.get('parent'):
                ev = fm.navigator._get_hist_node(fm.navigator._parse_task(node['task']), node['parent'], s)
                if 'score' in ev:
                    recovered.append(float(ev['score']))
        try:
            registry = NameRegistry()
            gts = TreeLoader.gene_trees(self.tcf, GranLogger.dummy(), self.tcf.st, registry=registry)
            if fm.root_gene_ids is not None:
                gts = {g: t for g, t in gts.items() if g in fm.root_gene_ids}
            weights = {g: (t.Q if self.tcf.quota_gts == 'harmonic' else 1.0) for g, t in gts.items()}
            score, why = exact_score(SmrtTree(tree_obj=backbone_tree(plan.target)), gts, registry,
                                     *self.tcf.weights, weights=weights, use_gray=self.tcf.use_gray)
        except Exception as e:
            self.flow_logger.log(f"The exact score of the input MUL-tree could not be computed: {e}", 'w')
            return
        best = f"{min(recovered):g}" if recovered else "n/a"
        if score is None:
            self.flow_logger.log(f"Exact score of the input MUL-tree not computed ({why}); the best "
                                 f"recovered decomposition scores {best}.", 'i')
        else:
            self.flow_logger.log(f"Exact score of the input MUL-tree (every gene copy free to map to any "
                                 f"copy of its species): {score:g}; the best recovered decomposition, "
                                 f"which fixes the maps event by event, scores {best}.", 'i')

    def run_noniter(self) -> Optional[SmrtTree]:
        res, _ = Task(self.ctx, self.flow_logger).execute(self.tcf)
        # Extract best SmrtTree if applicable
        if res:
            min_score, min_idx, min_mult = res.unpacked_min_mt
            if self.tcf.mode != "st-only":
                self.flow_mgr.save_events(0, 0, res, None)
            # Terminal report for single-run modes (single, st-only, no-st)
            self.flow_logger.end_report(min_score, min_idx, min_mult.to_marked_str())
            return min_mult.mt
        return None

    # ------------------------------------------------------------------------------
    # Shared machinery for the iterative runners (serial / split / mixed)
    # ------------------------------------------------------------------------------
    #
    # All three regimes advance a FRONTIER of independent tasks, one depth at a time:
    #     payload = (species tree, gene trees, task id (depth, idx), search-state id)
    # A depth is dispatched as one batch, its events are saved and the beam filters
    # (lookahead / breadth) applied once over the whole batch, and only then is the next
    # frontier produced - by relabelling in the serial regime, by partitioning in the
    # split regime. The final tree is selected once, over every universe searched.

    def _dispatch_batch(self, tasks: List[ConcurrTask], depth: int, perm_tcf: TaskConfig,
                        label_fn, task_tcfs: Optional[List[TaskConfig]] = None) -> list:
        """
        Run every task of one batch and return the task_worker tuples.

        Cores are shared out as before: with fewer tasks than cores each task gets several
        (its own WorkPool uses them); with more tasks than cores each task gets one. When
        only one task can run at a time the batch runs in THIS process - no pool to stand
        up and nothing pickled back - which is also how the serial regime always ran.
        Larger species trees are dispatched first, so they receive the remainder cores.
        """
        num_tasks = len(tasks)
        total_procs = self.ctx.num_processes
        outer_pool_size = min(num_tasks, total_procs)
        inner_pool_size = max(1, total_procs // outer_pool_size)
        remainder = total_procs % outer_pool_size

        remainder_str = f" (+1 for {remainder} tasks)" if remainder > 0 else ""
        self.flow_logger.log(f"Dispatching {num_tasks} task(s) at depth {depth}. Resource strategy: "
                             f"{outer_pool_size} parallel task(s) x {inner_pool_size}{remainder_str} "
                             f"core(s) per task", 'i')

        ctx_standard = self.ctx.update(num_processes=inner_pool_size)
        ctx_remainder = self.ctx.update(num_processes=inner_pool_size + 1)

        def _size(payload: ConcurrTask) -> int:
            st = payload[0]
            return len(st.ete_tree) if isinstance(st, SmrtTree) else 0

        order = sorted(range(num_tasks), key=lambda k: _size(tasks[k]), reverse=True)
        batch_args = []
        for rank, k in enumerate(order):
            payload = tasks[k]
            tcf_k = task_tcfs[k] if task_tcfs is not None else perm_tcf
            ctx_k = ctx_remainder if rank < remainder else ctx_standard
            batch_args.append((payload, ctx_k, tcf_k, self.ctx.verbosity, label_fn(payload[2])))

        try:
            if outer_pool_size == 1:
                batch_results = []
                for args in batch_args:
                    # A task's logger installs itself as sys.excepthook; restore ours.
                    prev_hook = sys.excepthook
                    try:
                        batch_results.append(task_worker(*args))
                    finally:
                        sys.excepthook = prev_hook
            else:
                # NoDaemonPool lets each worker stand up its own inner pool.
                with NoDaemonPool(processes=outer_pool_size) as pool:
                    batch_results = pool.starmap(task_worker, batch_args)
        except Exception:
            # Bring every task log of this batch into the main log so the traceback is kept.
            self.flow_logger.log("A task crashed: assimilating batch logs to retrieve the traceback...",
                                 'e', kill_on_error=False)
            for payload, _ctx, tcf_k, _v, _l in batch_args:
                task_dir = self.ctx.get_task_dir(payload[2], payload[3], is_beam=tcf_k.n_best != 1)
                self.flow_logger.assimilate(task_dir / f"{tcf_k.run_prefix}.log")
            raise
        return batch_results

    @staticmethod
    def _absorb_updates(perm_tcf: TaskConfig, batch_results: list, serial: bool) -> TaskConfig:
        """
        Carry the parsed, run-wide inputs (ploidies, repair='none') from the first task
        that reports them into the config of the next depth.

        De-duplication latch: relabelling only REFINES the leaf labelling, so along a
        serial chain the duplicate fraction cannot recover - once a task finds it below
        threshold, descendants skip even the signature pass. Split partitioning creates
        duplicates, so the split regime always re-assesses. Speed only, never the result.
        """
        latches, absorbed = [], False
        for _task_id, _res, updates, _inh, _state in batch_results:
            if not updates:
                continue
            updates = dict(updates)
            latches.append(updates.pop('dedup_latch_next', True))
            if not absorbed:
                perm_tcf = perm_tcf.update(**updates)
                absorbed = True
        if serial:
            if latches and any(latches):
                perm_tcf = perm_tcf.update(dedup_latch=True)
        else:
            perm_tcf = perm_tcf.update(dedup_latch=False)
        return perm_tcf

    def _final_tree(self, split_root: Optional[Tuple[int, int]]) -> SmrtTree:
        """The tree of the best universe over everything searched (see
        FlowManager.select_final_tree); the input species tree when no event was accepted
        and the root task's result was not kept in this run (e.g. a split resume)."""
        tree = self.flow_mgr.select_final_tree(split_root)
        if split_root is not None and self.ctx.rescore_top > 0:
            tree = self._rescored_final_tree(split_root, tree)
        if tree is None:
            self.flow_logger.log("No accepted event in the best universe: returning the input species tree.", 'i')
            tree = TreeLoader.spec_tree(self.tcf, GranLogger.dummy(), root_str=self.ctx.root_spec)
        if self.ctx.plot:
            self.flow_mgr.plot_metrics()
        return tree

    def _rescored_final_tree(self, split_root: Tuple[int, int], tree: Optional[SmrtTree]) -> Optional[SmrtTree]:
        """--rescore K: the best of the search's top K universes by EXACT score (grampack.rescore).
        The search's own choice stands when no universe could be re-scored."""
        from .rescore import rescore_universes
        fm = self.flow_mgr
        ranked = rescore_universes(fm, self.tcf, split_root, self.ctx.rescore_top,
                                   gene_ids=fm.root_gene_ids)
        if not ranked or ranked[0].exact_delta is None:
            return tree
        best = ranked[0]
        fm.navigator.best_states = set(best.states)
        fm.best_history = fm.navigator._flatten_history(best.states, fm.tracker.state['nodes'])
        return best.tree

    # ------------------------------------------------------------------------------
    # Serial (Full) regime
    # ------------------------------------------------------------------------------

    def autocorrect(self, targets: List[str], multree: MulTree, genetrees: Dict[int, SmrtTree],
                    i: int, state_id: str, perm_tcf: TaskConfig
                    ) -> Tuple[MulTree, Dict[int, SmrtTree], str, TaskConfig, Optional[Tuple[float, Set[int]]]]:
        """
        Rectify / strict_rectify: place the copies of H1 that a nested event leaves
        missing, one target at a time.

        Each fix j is an ordinary task (i, j) restricted to the single candidate
        H1 -> target, chained under the state it corrects, and recorded in the history like
        any event (always accepted). Recording it is what keeps the universe score exact:
        with the fix's own delta in the chain, the deltas telescope to the final score
        (Prop. 15a), and the next depth's input score is the fix's output.

        Returns the corrected MulTree, its relabelled gene trees, the state id at the end
        of the chain, the (possibly updated) run config, and the chain's end point:
        (score of the last placed fix, ids of the gene trees that fix scored), or None
        when no fix was placed. The caller checks the whole chain against the depth's
        input with it (FlowManager.chain_improves).
        """
        fm = self.flow_mgr
        curr_mt, curr_gts, curr_state = multree, genetrees, state_id

        self.flow_logger.log(f"Nested Fix: {len(targets)} missing copies to place for state "
                             f"{state_id}: {targets}", 'i')

        placed = 0
        chain_end: Optional[Tuple[float, Set[int]]] = None
        for t_id, target in enumerate(targets):
            j = t_id + 1

            h2_loc = curr_mt.mt.get_node(target)
            if h2_loc is None:
                self.flow_logger.log(f"Nested Fix: Target node '{target}' not found in current MT. Skipping.", 'w')
                continue

            h1_str = ",".join(curr_mt.h1_node.iter_leaf_names())   # H1 is the reference
            h2_str = ",".join(h2_loc.iter_leaf_names())             # the missing copy's location
            self.flow_logger.log(f"Nested Fix {i}.{j}: locating the missing copy at the branch "
                                 f"leading to {h2_loc.name}", 'i')

            # mode 'single' (not 'no-st') so the input tree is scored as well: the fix's
            # delta needs its input score, and that score is a free check of relabelling.
            fix_tcf = perm_tcf.update(h1_nodes=h1_str, h2_nodes=h2_str, mode="single")
            batch = self._dispatch_batch([(curr_mt.mt, curr_gts, (i, j), curr_state)], i, fix_tcf,
                                         lambda t: f"Nested fix {t[0]}.{t[1]}")
            perm_tcf = self._absorb_updates(perm_tcf, batch, serial=True)

            rec = fm.assimilate_batch(batch, i, self.tcf.n_best, force_pass=True,
                                      apply_filters=False, check_serial=perm_tcf)[0]
            if not rec.events:
                self.flow_logger.log(f"Nested Fix {i}.{j}: no MUL-tree could be built for H1 -> "
                                     f"'{target}' (ploidy or redundancy constraints). Copy not placed.", 'w')
                if rec.res is not None:
                    rec.iter_logger.end_report(*rec.min_repr)
                continue

            event = rec.events[0]
            curr_mt, curr_gts, _ = fm.relabel_problem(
                i, rec.res, event, iter_out=rec.iter_out, iter_logger=rec.iter_logger,
                j=j, targets=targets)
            curr_state = event[2]
            placed += 1
            chain_end = (float(event[4]), set(rec.res.gene_trees))
            rec.iter_logger.end_report(*rec.min_repr)

        self.flow_logger.log(f"Nested check complete for state {state_id}: placed {placed} extra "
                             f"copies (chain ends at {curr_state}).", 'i')
        return curr_mt, curr_gts, curr_state, perm_tcf, chain_end

    def _run_serial(self, frontier: List[ConcurrTask], stop_depth: Union[int, float],
                    perm_tcf: TaskConfig, hold: Optional[Any] = None) -> Tuple[List[ConcurrTask], TaskConfig]:
        """
        Serial regime with beam: advance every surviving universe one event per depth.

        Per depth:
          1. run the frontier (one task per universe state);
          2. save every selected event as a child state; apply lookahead / breadth once,
             over the whole depth;
          3. for each UNBLOCKED passed event: relabel the species tree and gene trees
             (locking the event), place any missing nested copies (rectify), and queue the
             relabelled problem as a task of the next depth under that state.
        Blocked events get their species tree relabelled only, so every universe that
        survives as a candidate has a final tree.

        Returns the frontier left at stop_depth (empty when the search ended naturally)
        and the run config with the parsed inputs absorbed.

        hold (a RecoveryPlan): recovery of a MUL-tree input. A universe whose tree has
        become the input MUL-tree is not continued but collected in self.recovered, so
        that every universe resumes the ordinary search together (run_recovered). One
        that the beam blocks before it gets there is incomplete and scores +inf.
        """
        fm = self.flow_mgr
        n_best = self.tcf.n_best
        iter_msg = '(inf mode)' if stop_depth == float('inf') else f'of {int(stop_depth)}'
        labeller = lambda t: f"Iteration {t[0]} {iter_msg}"

        depth = frontier[0][2][0] if frontier else 0
        while frontier:
            if depth >= stop_depth:
                self.flow_logger.log(f"Serial regime stops at depth {depth} with {len(frontier)} "
                                     f"active universe(s).", 'i')
                return frontier, perm_tcf

            self.flow_logger.title_banner("")
            batch = self._dispatch_batch(frontier, depth, perm_tcf, labeller)
            perm_tcf = self._absorb_updates(perm_tcf, batch, serial=True)

            records = fm.assimilate_batch(batch, depth, n_best, check_serial=perm_tcf)

            next_frontier: List[ConcurrTask] = []
            for rec in records:
                if rec.res is None:
                    continue
                unblocked = [ev for ev in rec.events if not fm.is_blocked(ev[2])]
                for ev in rec.events:
                    if fm.is_blocked(ev[2]):
                        fm.relabel_blocked(depth, ev, guided=rec.res.guided)
                        if hold is not None and hold.pending(ev[1].mt):
                            fm.navigator.dead_states.add(ev[2])
                # The last unblocked event relabels the task's gene trees in place; the
                # others work on copies taken before that happens.
                last_idx = unblocked[-1][0] if unblocked else None
                for ev in unblocked:
                    next_mt, next_gts, targets = fm.relabel_problem(
                        depth, rec.res, ev, iter_out=rec.iter_out, iter_logger=rec.iter_logger,
                        copy_gts=(ev[0] != last_idx))
                    state = ev[2]
                    if targets:
                        next_mt, next_gts, state, perm_tcf, chain_end = self.autocorrect(
                            targets, next_mt, next_gts, depth, state, perm_tcf)
                        # The event passed the cutoff on its own score, before its fixes.
                        # Accept it only if the WHOLE chain (event + fixes) still improves on
                        # this depth's input; otherwise reject the chain and end the universe
                        # here. Without this, fixes may raise the score at every depth and
                        # Rectify can hill-climb forever (no monovariant across depths).
                        if chain_end is not None and not fm.chain_improves(rec.res, *chain_end, perm_tcf):
                            fm.reject_chain(ev[2], state)
                            continue
                    fm.serial_trees[state] = next_mt.mt
                    if hold is not None and not hold.pending(next_mt.mt):
                        self.recovered.append((next_mt.mt, next_gts, (depth + 1, 0), state))
                        continue
                    next_frontier.append((next_mt.mt, next_gts, (depth + 1, 0), state))
                rec.iter_logger.end_report(*rec.min_repr)

            if not next_frontier and hold is not None:
                self.flow_logger.log(f"Every active universe reached the input MUL-tree by depth {depth}.", 'i')
            elif not next_frontier:
                self.flow_logger.log(f"No valid events passed the cutoff at depth {depth}. "
                                     f"Serial search finished.", 'i')
            frontier = next_frontier
            depth += 1

        return [], perm_tcf

    def run_full(self) -> SmrtTree:
        """Serial ('full') mode: the serial regime to completion, then the best universe."""
        self.flow_logger.title_banner("Starting Fully Sequential Mode")
        if self.ctx.start_pt:
            self.flow_logger.log("Resuming serial mode from an intermediate iteration is not supported; "
                                 "run with --start 0 (or remove the output directory).", 'e')
        root = (self.tcf.st, self.tcf.gts, (0, 0), "S0")
        self._run_serial([root], self.ctx.max_iter, self.tcf)
        final_tree = self._final_tree(split_root=None)
        self.flow_logger.title_banner("Fully Sequential Mode Finished")
        return final_tree

    # ------------------------------------------------------------------------------
    # Split regime
    # ------------------------------------------------------------------------------

    def _run_split_loop(self, current_tasks: List[ConcurrTask], root_task_id: Tuple[int, int],
                        perm_tcf: TaskConfig, stop_depth: Optional[Union[int, float]] = None) -> TaskConfig:
        """
        Binary split regime: every accepted event spawns an outer and an inner subproblem
        at the next depth (FlowManager.extract_subproblems); all tasks of a depth run as
        one batch. With ploidy priors each task first gets the glued global tree of its
        own universe, so constraints are checked against the whole network.
        """
        fm = self.flow_mgr
        labeller = lambda it: f"Branch {it[0]}.{it[1]}"
        depth = current_tasks[0][2][0] if current_tasks else 0
        stop_depth = self.ctx.max_iter if stop_depth is None else stop_depth

        while current_tasks:
            if depth >= stop_depth:
                self.flow_logger.log(f"Reached the maximum depth set by user ({stop_depth}). Terminating.", 'i')
                break

            self.flow_logger.title_banner("")

            # Per-universe global tree for exact ploidy tracking
            task_tcfs = None
            if perm_tcf.ploidies and depth > 0:
                self.flow_logger.log(f"Reconstructing global trees at depth {depth} for exact ploidy tracking", 'd')
                glued = fm.get_bulk_state_caches(root_task_id, {t[3] for t in current_tasks})
                for s_id, tree in glued.items():
                    self.flow_logger.log(f"Global Tree for State {s_id}:\n"
                                         f"{tree.ete_tree.get_ascii(show_internal=True, attributes=['name', 'pure'])}", 'd')
                task_tcfs = [perm_tcf.update(global_tree_cache=TreeCache(glued[t[3]])) if t[3] in glued
                             else perm_tcf for t in current_tasks]

            batch = self._dispatch_batch(current_tasks, depth, perm_tcf, labeller, task_tcfs)
            perm_tcf = self._absorb_updates(perm_tcf, batch, serial=False)

            next_tasks = fm.process_depth_batch(batch, depth, self.tcf.n_best)
            self.flow_logger.log(f"Generated {len(next_tasks)} tasks at Depth {depth}", 'd')
            for t in next_tasks:
                self.flow_logger.log(f"  Task ID: {t[2]}, Number of Species Leaves: {len(t[0].ete_tree)}", 'd')

            current_tasks = next_tasks
            depth += 1

        return perm_tcf

    def run_split(self) -> SmrtTree:
        """
        Binary Split Mode. Folders are 'Depth.Index' (as tracked in 'history').
        Few tasks (< procs): each task gets several cores (low-level parallelism);
        many tasks (> procs): each task gets one core (high-level parallelism).
        """
        self.flow_logger.title_banner("Starting Binary Split Mode")

        root_task_id = (0, 0)
        current_tasks = [(self.tcf.st, self.tcf.gts, root_task_id, "S0")]
        if self.ctx.history:
            # Fast-Forward (Resume): reconstruct the frontier from history and disk.
            self.flow_logger.log(f"History found ({len(self.ctx.history)} entries). Checking for resume...", 'i')
            current_tasks = self.flow_mgr.fast_forward_split(current_tasks)

        self._run_split_loop(current_tasks, root_task_id, self.tcf)
        final_tree = self._final_tree(split_root=root_task_id)

        self.flow_logger.title_banner("Binary Split Mode Finished")
        return final_tree

    # ------------------------------------------------------------------------------
    # Mixed regime
    # ------------------------------------------------------------------------------

    def run_mixed(self) -> SmrtTree:
        """
        Serial regime for depths < switch, then the split regime from every universe that
        is still active at the switch. One task id, (switch, 0), roots the split regime of
        every such universe - they differ by state id, exactly like beam split tasks.
        The global --iter limit applies to the whole run, serial part included.
        """
        switch = self.ctx.mixed_switch
        self.flow_logger.log(f"Starting Mixed Mode: serial until depth {switch}, then split.", 'i')
        self.flow_logger.title_banner("Starting Fully Sequential Mode")
        if self.ctx.start_pt:
            self.flow_logger.log("Resuming mixed mode from an intermediate iteration is not supported; "
                                 "run with --start 0 (or remove the output directory).", 'e')

        root = (self.tcf.st, self.tcf.gts, (0, 0), "S0")
        stop = min(switch, self.ctx.max_iter)
        frontier, perm_tcf = self._run_serial([root], stop, self.tcf)

        if frontier and switch < self.ctx.max_iter:
            self.flow_logger.log(f"Switching to Split Mode at depth {switch} with {len(frontier)} "
                                 f"active universe(s).", 'i')
            self.flow_logger.title_banner("Starting Binary Split Mode")
            self._run_split_loop(frontier, (switch, 0), perm_tcf)
        else:
            self.flow_logger.log("Serial regime ended before the switch point: split regime not executed.", 'i')

        final_tree = self._final_tree(split_root=(switch, 0))
        self.flow_logger.title_banner("Mixed Mode Finished")
        return final_tree

def main(args_list: Optional[List[str]] = None, return_results: bool = False) -> Optional[dict]:
    """
    Main entry point for GRANDMA (CLI and API).
    
    :param args_list: List of string arguments. If None, uses sys.argv (CLI mode).
    :param return_results: If True, returns internal Python objects instead of exiting.
    :return: A dictionary of results if return_results is True, else None.
    """
    ctx, tcf = InitParser().parse(args_list)
    engine = Engine(ctx, tcf)
    final_results = engine.run()
    if return_results:
        # --- API PATH ---
        print("Returning results to Python API.")
        return final_results
    else:
        # --- CLI PATH ---
        sys.exit(0)

if __name__ == "__main__":
    main()