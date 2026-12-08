import os

# --- MULTIPROCESSING / BLAS THREAD SAFETY ---
# Keep C-level BLAS/OpenMP single-threaded by default so GRANDMA's process pool
# owns parallelism without N_procs x N_blas thread oversubscription (critical for
# TargetSweep's xw @ L_S matmul at N >= 60 taxa) and without OpenBLAS fork deadlocks.
# Uses setdefault so an explicit user override in the environment is respected.
for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import sys
import random
import dataclasses
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List, Union, Set

from .config import InitParser, GlobalContext, TaskConfig, SWEEP_TO_PW_FAST_THRESHOLD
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
        The sweep path scores single-target (TargetSweep) or both single- and multi-target
        (MultiTargetSweepDP / engine 'mswdp') placements on a species tree that is singly
        labelled in name space. Every task the iterative modes create satisfies that: serial
        relabelling renames each copy (A -> A|i.k) and split partitioning trims copies, so no
        task's input carries two leaves of one name. Under legacy TargetSweep (sw-pw, sw-dp,
        routed), multi-target MTs (nesting 'model') are routed to PairwiseRecon in the same
        index space; under default engine 'mswdp', both single- and multi-target candidates
        are scored directly via MultiTargetSweepDP with delayed MT construction. A raw
        multi-labelled input is rejected inside run_sweep/run_mswdp, and predefined
        reticulations (MUL-tree input) take the standard recovery path here.
        """
        plan = getattr(tcf, 'recovery', None)
        return tcf.use_sweep and tcf.mode not in ("st-only", "check-nums", "repair", "build-mts") \
            and not (plan is not None and plan.pending(tcf.st))
    
    @staticmethod
    def _maps_for_most(tcf: TaskConfig, n_candidates: int) -> bool:
        """Cheap pre-gene-tree high-map-demand shortcut for engines 'mswdp' and 'routed'.

        1-pass pairwise beats sweep + map-K-winners iff:
            (1 - K / M) * T_pw_1pass < T_sweep_all  <=>  K / M > 1 - T_sweep_all / T_pw_1pass.
        Because target sweeping avoids building and collapsing all (M - K) unselected MUL-trees,
        T_sweep_all / T_pw_1pass is typically <= 0.30, placing the break-even at ~0.70-0.75
        (NOT 0.10). We use SWEEP_TO_PW_FAST_THRESHOLD (0.7) here so obvious "map most/all"
        requests (e.g. n_best <= -4) skip the sweep setup immediately without needing the
        more expensive AUTO_COST routing pass; requests below 0.7 enter run_mswdp() or
        run_sweep() (where engine 'routed' evaluates the exact cost-model break-even).
        """
        num = n_candidates + (0 if tcf.mode == "no-st" else 1)
        n_best = num if (tcf.n_best <= -4 or tcf.n_best > num) else tcf.n_best
        return n_best > num * SWEEP_TO_PW_FAST_THRESHOLD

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
                if (tcf.auto_route or tcf.engine == 'mswdp') and self._maps_for_most(tcf, len(mt_space[0])):
                    # Engines mswdp / routed: when maps are wanted for most MUL-trees, the pairwise path,
                    # which maps as it scores, does once what the sweep would do twice.
                    self.logger.log(f"Engine {tcf.engine}: maps are wanted for most MUL-trees, so they are scored "
                                    "and mapped in one pairwise pass instead of the sweep.", 'i')
                    self.mul_trees = {} if tcf.mode == "no-st" else {0: MulTree(mt=self.spec_tree)}
                    self.mul_mgr.build(mt_space[0], self.mul_trees)
                    mt_space = None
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
                # Sweep / mswdp pipeline owns culling: it filters by the group cap itself (if set),
                # then builds and culls only the MUL-trees it actually selects.
                if tcf.engine == 'mswdp':
                    step_result = self.reconciler.run_mswdp(
                        mt_space, self.spec_tree, self.gene_trees,
                        self.registry, self.gene_mgr, self.mul_mgr)
                else:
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
        self._checkpointing = False             # set by run(): save a frontier after every depth

        # Seed Initialization: both generators (numpy is always loaded by now, so the old
        # either/or left Python's random - used by the debug sampler - unseeded)
        random.seed(self.ctx.seed)
        if 'numpy' in sys.modules:
            import numpy; numpy.random.seed(self.ctx.seed)

    def run(self) -> Dict[str, Union[SmrtTree, HistoryType, Any]]:

        run_mode = self.tcf.mode
        # Print top-level configuration first so Species tree input shows the real input path
        # (not "Memory object") and any MUL-tree preparation table sits cleanly beneath it.
        self.flow_logger.start_info(self.ctx, self.tcf)

        recovering = self._load_mul_input(run_mode)
        # Init FlowManager for any iterative mode, and single - to return history.
        # Recovering a MUL-tree input is serial, whatever the mode that follows it.
        flow_mode = "full" if recovering and run_mode in ("single", "st-only", "no-st") else run_mode
        if run_mode in ("full", "split", "mixed", "single", "st-only", "no-st") and not self.ctx.norun:
            is_iter_flow = flow_mode in ("full", "split", "mixed")
            multi_bb = recovering and getattr(self.tcf, 'recovery', None) is not None and len(self.tcf.recovery.backbones) > 1
            is_beam = is_iter_flow and (self.tcf.n_best != 1 or multi_bb)
            self.flow_mgr = FlowManager(self.ctx, flow_mode, self.flow_logger, is_beam=is_beam)

        # Frontiers are saved after every depth so that the run can be resumed (--start);
        # not while recovering a MUL-tree input, whose run cannot be resumed.
        self._checkpointing = not recovering and run_mode in ("full", "split", "mixed")
        ckpt = None
        if self.ctx.resume_from is not None:
            ckpt = self.flow_mgr.load_checkpoint(self.ctx.resume_from)
            self.flow_logger.log(f"Resumed the {ckpt['regime']} frontier of depth {ckpt['depth']} "
                                 f"({len(ckpt['frontier'])} task(s)).", 'i')

        final_smtree = None
        if recovering:
            final_smtree = self.run_recovered(run_mode)
        elif run_mode == "mixed":
            final_smtree = self.run_mixed(ckpt)
        elif run_mode == "full":
            final_smtree = self.run_full(ckpt)
        elif run_mode == "split":
            final_smtree = self.run_split(ckpt)
        else:
            final_smtree = self.run_noniter()

        assessment = None
        if final_smtree:
            final_smtree.write_forms(self.ctx.root_dir)
            if self.ctx.orth_opt:
                self._write_orthologies(final_smtree)
            is_iter = run_mode in ("full", "split", "mixed") or recovering
            task_tree_ascii = self.flow_mgr.create_problem_tree_ascii() if is_iter else None
            # Visualize with reticulate tree's built-in function (requires matplotlib)
            rt = final_smtree.to_rt() if self.ctx.debug else None
            if recovering:
                # For a recovered MUL-tree input, the winning decomposition may start from
                # any valid backbone in plan.backbones (not necessarily the standalone best-ST
                # backbone held in self.tcf.st); check containment against the winning backbone.
                plan = getattr(self.tcf, 'recovery', None)
                from .recover import backbone_tree
                orig_tree = self.tcf.st.ete_tree
                if plan is not None:
                    for b in plan.backbones:
                        cand_bb = SmrtTree(tree_obj=backbone_tree(b)).ete_tree
                        if final_smtree.contains(cand_bb):
                            orig_tree = cand_bb
                            break
            else:
                import tempfile
                with tempfile.TemporaryDirectory() as tmp:       # absorbs the loader's side files
                    orig_tree = TreeLoader.spec_tree(self.tcf.update(output_dir=Path(tmp)), GranLogger.dummy(),
                                                     root_str=self.ctx.root_spec).ete_tree
            if self.ctx.assess_backbone:
                assessment = self._assess_backbone(final_smtree, orig_tree)
            self.flow_logger.final_report(final_smtree, orig_tree, rt, task_tree_ascii, is_iter, self.ctx.plot)

        return {
            'final_tree': final_smtree,
            'history': self.ctx.history,
            'maps': None, # to be supported later
            'backbone_assessment': assessment,
        }

    def _write_orthologies(self, final_tree: SmrtTree) -> None:
        """--orthologies: classify the gene copies of every input gene tree (loaded and repaired
        exactly as the run's first task did) against the final MUL-tree (grandma.orthology)."""
        import tempfile
        step = "Orthology of gene copies"
        self.flow_logger.report_step(step, "In progress...")
        quiet = GranLogger.dummy()
        with tempfile.TemporaryDirectory() as tmp:           # absorbs the loader's side files
            tcf = self.tcf.update(output_dir=Path(tmp))
            spec = TreeLoader.spec_tree(tcf, quiet, root_str=self.ctx.root_spec)
            gene_trees = TreeLoader.gene_trees(tcf, quiet, spec, registry=NameRegistry()) if spec else None
        if not gene_trees:
            self.flow_logger.report_step(step, "Skipped: no gene trees to label")
            return
        orth_path, _ = OrthologyLabeler.run(gene_trees, final_tree, self.tcf.weights, self.ctx.root_dir,
                                            self.tcf.run_prefix, self.flow_logger)
        self.flow_logger.report_step(step, f"Success: {len(gene_trees)} gene trees, see {orth_path.name}")

    @staticmethod
    def enewick_grafts(enewick: str) -> int:
        """The grafts an eNewick string records: each #Hk is defined once and referenced once
        per grafted copy, so the references count the grafts (a clade present three times
        is two grafts under one tag) - the unit the peel count of a RecoveryPlan uses."""
        import re
        tags = re.findall(r"#H\d+", enewick)
        return len(tags) - len(set(tags))

    def _assess_backbone(self, final_tree: SmrtTree, orig_tree: Any, max_score_backbones: int = 512) -> Optional[Dict[str, Any]]:
        """--assess-backbone: decompose the final MUL-tree with maximal-only peeling and check
        whether an alternative singly-labelled backbone explains the same MUL-tree in fewer
        events or achieves a strictly lower singly-labelled parsimony score than the input ST."""
        import tempfile
        from .core import PairwiseRecon
        from .logger import HAS_PSUTIL
        from .recover import RecoveryError, RecoveryPlan, backbone_tree, leaf_pure, tree_canon

        self.flow_logger.title_banner("Post-run Backbone Assessment")
        self.flow_logger.report_step("", "", start=True, enable_benchmark=False)
        border = "=" * (175 if HAS_PSUTIL else 150)

        # Check whether the final tree actually contains polyploidy events
        pure_leaves = [leaf_pure(l) for l in final_tree.ete_tree.iter_leaves()]
        if len(pure_leaves) == len(set(pure_leaves)):
            self.flow_logger.report_step("Decomposing final MUL-tree", "Skipped: 0 events (singly-labelled)")
            self.flow_logger.log(border, 'i')
            self.flow_logger.log("Backbone assessment skipped: final tree has no polyploidy events.", 'i')
            return {'status': 'skipped_singly_labelled'}

        if not self.tcf.gts:
            self.flow_logger.report_step("Decomposing final MUL-tree", "Skipped: no gene trees provided")
            self.flow_logger.log(border, 'i')
            return {'status': 'skipped_no_gene_trees'}

        # Step 1: Decompose final MUL-tree with maximal_only=True (Exact Prime-Block A* + Beam fallback)
        step_dec = "Decomposing final MUL-tree"
        self.flow_logger.report_step(step_dec, "In progress...")
        try:
            plan = RecoveryPlan.from_tree(final_tree.ete_tree, maximal_only=True)
        except RecoveryError as e:
            self.flow_logger.report_step(step_dec, "Failed")
            self.flow_logger.log(border, 'i')
            self.flow_logger.log(f"Backbone assessment could not decompose the final MUL-tree: {e}", 'w')
            return {'status': 'failed', 'error': str(e)}

        lo, hi = plan.n_events
        ev_str = f"{lo}" if lo == hi else f"{lo}-{hi}"
        self.flow_logger.report_step(step_dec, f"Success: {ev_str} graft(s), {len(plan.backbones)} backbone(s)")
        if plan.is_heuristic:
            self.flow_logger.log("Backbone assessment used bounded Beam-A* fallback on a large interlocked block.", 'w')

        try:
            inferred_events = self.enewick_grafts(final_tree.to_enewick())
        except Exception:
            inferred_events = lo

        # Step 2: Score candidate backbones (+ input ST) under the exact same gene trees & weights
        step_sc = "Scoring candidate backbones"
        self.flow_logger.report_step(step_sc, "In progress...")
        orig_canon = tree_canon(orig_tree)
        candidates: List[str] = list(plan.backbones)
        capped = False
        if len(candidates) > max_score_backbones:
            candidates = candidates[:max_score_backbones]
            capped = True
        if orig_canon not in candidates:
            candidates.append(orig_canon)

        quiet = GranLogger.dummy()
        registry = NameRegistry()
        spec_ref = SmrtTree(tree_obj=orig_tree.copy())
        spec_ref.make_lca(registry)
        with tempfile.TemporaryDirectory() as tmp:
            tcf_tmp = self.tcf.update(output_dir=Path(tmp), mode='full')
            gt_dict = TreeLoader.gene_trees(tcf_tmp, quiet, spec_ref, registry=registry)
        if not gt_dict:
            self.flow_logger.report_step(step_sc, "Skipped: no gene trees loaded")
            self.flow_logger.log(border, 'i')
            return {'status': 'skipped_no_gene_trees'}

        pr = PairwiseRecon(*self.tcf.weights, True)
        use_q = (self.tcf.quota_gts == 'harmonic')
        gt_items = []
        for gt in gt_dict.values():
            gt.make_flat(registry)
            gt_items.append((gt.flat_tree, gt.Q if use_q else 1.0))

        scored: List[Tuple[float, str, bool, bool]] = []
        orig_score: Optional[float] = None
        for bb_canon in candidates:
            bb_smrt = SmrtTree(tree_obj=backbone_tree(bb_canon))
            bb_smrt.make_lca(registry)
            sc = sum(w * pr.reconcile_sl(gf, bb_smrt.flat_tree, registry=registry)[0] for gf, w in gt_items)
            is_orig = (bb_canon == orig_canon)
            in_plan = (bb_canon in plan.backbone_set)
            if is_orig:
                orig_score = sc
            scored.append((sc, bb_canon, is_orig, in_plan))

        # Sort by ascending score, breaking ties in favor of min-event backbones, then input ST, then canonical order
        scored.sort(key=lambda x: (x[0], 0 if x[3] else 1, 0 if x[2] else 1, x[1]))
        best_score, best_canon, best_is_orig, best_in_plan = scored[0]
        plan_scored = [x for x in scored if x[3]]
        best_plan_score, best_plan_canon, best_plan_is_orig, _ = plan_scored[0]
        assert orig_score is not None

        event_compressed = (lo < inferred_events)
        score_improved = (not best_is_orig) and (best_score < orig_score - 1e-9)
        better_found = score_improved or (event_compressed and not best_plan_is_orig)

        self.flow_logger.report_step(step_sc, f"Success: best {best_score:g} vs input {orig_score:g}")
        self.flow_logger.log(border, 'i')

        # Write <prefix>-backbone-assessment.txt and (when warranted) <prefix>-alt-backbone.tre
        report_path = self.ctx.root_dir / f"{self.tcf.run_prefix}-backbone-assessment.txt"
        alt_path: Optional[Path] = None
        chosen_alt_canon = best_canon if score_improved else best_plan_canon
        verdict = "BETTER_BACKBONE_FOUND" if better_found else (
            "EVENT_COMPRESSION_SAME_BACKBONE" if event_compressed else "INPUT_ST_CONSISTENT"
        )
        with open(report_path, 'w') as f:
            f.write("# GRANDMA Post-run Backbone Assessment (maximal_only=True)\n")
            f.write(f"# Inferred_events:\t{inferred_events}\n")
            f.write(f"# Min_maximal_peel_events:\t{lo}\n")
            f.write(f"# Candidate_backbones:\t{len(plan.backbones)}"
                    f"{' (scored first ' + str(max_score_backbones) + ')' if capped else ''}\n")
            f.write(f"# Input_ST_SL_score:\t{orig_score:g}\n")
            f.write(f"# Input_ST_in_min_event_backbones:\t{orig_canon in plan.backbone_set}\n")
            f.write(f"# Best_backbone_SL_score:\t{best_score:g}\n")
            f.write(f"# Heuristic_beam_fallback:\t{plan.is_heuristic}\n")
            f.write(f"# Verdict:\t{verdict}\n")
            f.write("Rank\tIs_Input_ST\tIn_Min_Backbones\tSL_Score\tDelta_vs_Input\tNewick\n")
            for rank, (sc, bb_c, is_orig, in_plan) in enumerate(scored, 1):
                f.write(f"{rank}\t{'yes' if is_orig else 'no'}\t{'yes' if in_plan else 'no'}\t"
                        f"{sc:g}\t{sc - orig_score:+g}\t{bb_c};\n")

        if better_found:
            alt_path = self.ctx.root_dir / f"{self.tcf.run_prefix}-alt-backbone.tre"
            alt_path.write_text(f"{chosen_alt_canon};\n")
            reasons = []
            if score_improved:
                reasons.append(f"lower SL parsimony score ({best_score:g} vs input {orig_score:g}, delta {best_score - orig_score:+g})")
            if event_compressed:
                reasons.append(f"fewer reticulation events ({lo} vs {inferred_events} inferred)")
            self.flow_logger.log(
                f"Backbone assessment: an alternative backbone of the final MUL-tree has "
                f"{' and '.join(reasons)}. Consider re-running GRANDMA with -s {alt_path}",
                'w',
            )
        elif event_compressed:
            self.flow_logger.log(
                f"Backbone assessment: the final MUL-tree can be decomposed in {lo} maximal graft(s) "
                f"(vs {inferred_events} inferred); input ST remains the best-scoring backbone ({orig_score:g}).",
                'i',
            )
        else:
            self.flow_logger.log(
                f"Backbone assessment: input ST is consistent with the final MUL-tree "
                f"({len(plan.backbones)} candidate backbone(s), input score {orig_score:g}, "
                f"best score {best_score:g}, {lo} event(s)).",
                'i',
            )
        self.flow_logger.log(f"Backbone assessment report written to: {report_path}", 'i')

        return {
            'status': 'ok',
            'verdict': verdict,
            'inferred_events': inferred_events,
            'min_events': lo,
            'n_backbones': len(plan.backbones),
            'input_st_score': orig_score,
            'input_st_in_min_backbones': orig_canon in plan.backbone_set,
            'best_backbone_score': best_score,
            'best_backbone_is_input': best_is_orig,
            'best_backbone_newick': f"{chosen_alt_canon if better_found else best_canon};",
            'is_heuristic': plan.is_heuristic,
            'report_file': report_path,
            'alt_backbone_file': alt_path,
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

        from .logger import HAS_PSUTIL
        self.flow_logger.title_banner("Preparing Input MUL-tree / Network")
        self.flow_logger.report_step("", "", start=True, enable_benchmark=self.ctx.bench)
        st = TreeLoader.spec_tree(self.tcf, self.flow_logger, root_str=self.ctx.root_spec)
        plan = getattr(self.tcf, 'recovery', None)
        if st is None or plan is None:
            self.flow_logger.log("=" * (175 if HAS_PSUTIL else 150), 'i')
            return False
        best_bb = self._best_backbone(plan, st)
        self.flow_logger.log("=" * (175 if HAS_PSUTIL else 150), 'i')
        if self.flow_logger.bench and self.flow_logger.benchmarks:
            bench_file = self.ctx.root_dir / f"{self.tcf.run_prefix}-prep-benchmarks.txt"
            try:
                with open(bench_file, 'w') as f:
                    f.write("Step\tTime_Seconds\n")
                    for step_name, elapsed in self.flow_logger.benchmarks:
                        f.write(f"{step_name}\t{elapsed}\n")
                self.flow_logger.log(f"Preparation benchmarks saved to: {bench_file}", 'i')
            except Exception as e:
                self.flow_logger.log(f"Failed to write preparation benchmarks: {e}", 'w')
            self.flow_logger.bench = False
        self.flow_logger.benchmarks = None

        self.tcf = self.tcf.update(st=best_bb)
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
        step = "Scoring candidate backbones"
        self.flow_logger.report_step(step, "In progress...")
        if len(plan.backbones) == 1:
            self.flow_logger.report_step(step, "Success: 1 unique backbone")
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
            self.flow_logger.report_step(step, "Skipped: keeping first backbone")
            self.flow_logger.log(f"Could not score the backbones of the input MUL-tree ({e}); "
                                 f"the first one is the input tree.", 'w')
            return first
        self.flow_logger.report_step(step, f"Success: best of {len(plan.backbones)} (score {best_score:g})")
        self.flow_logger.log(f"Input tree: the best of {len(plan.backbones)} backbones of the input "
                             f"MUL-tree (score {best_score} over all gene trees).", 'i')
        return best

    def run_recovered(self, run_mode: str) -> SmrtTree:
        """
        Two stages for a MUL-tree input M (grandma.recover):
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
        from .rescore import exact_score, dp_work_for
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
        import tempfile
        try:
            registry = NameRegistry()
            with tempfile.TemporaryDirectory() as tmp:       # absorbs the loader's side files
                gts = TreeLoader.gene_trees(self.tcf.update(output_dir=Path(tmp)), GranLogger.dummy(),
                                            self.tcf.st, registry=registry)
            if fm.root_gene_ids is not None:
                gts = {g: t for g, t in gts.items() if g in fm.root_gene_ids}
            weights = {g: (t.Q if self.tcf.quota_gts == 'harmonic' else 1.0) for g, t in gts.items()}
            score, why = exact_score(SmrtTree(tree_obj=backbone_tree(plan.target)), gts, registry,
                                     *self.tcf.weights, weights=weights, use_gray=self.tcf.use_gray,
                                     dp_work=dp_work_for(self.tcf))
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
                _blas_vars = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
                _saved_blas = {k: os.environ.get(k) for k in _blas_vars}
                for _k in _blas_vars:
                    if not os.environ.get(_k):
                        os.environ[_k] = "1"
                try:
                    with NoDaemonPool(processes=outer_pool_size) as pool:
                        batch_results = pool.starmap(task_worker, batch_args)
                finally:
                    for _k, _v in _saved_blas.items():
                        if _v is None:
                            os.environ.pop(_k, None)
                        else:
                            os.environ[_k] = _v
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
        """--rescore K: the best of the search's top K universes by EXACT score (grandma.rescore).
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
        (Prop. 5.3), and the next depth's input score is the fix's output.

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
                if rec.res is not None:
                    rec.iter_logger.end_report(*rec.min_repr)
                self.flow_logger.log(f"Nested Fix {i}.{j}: no MUL-tree could be built for H1 -> "
                                     f"'{target}' (ploidy or redundancy constraints). Copy not placed.", 'w')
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
        iter_msg = '' if stop_depth == float('inf') else f' of {int(stop_depth)}'
        labeller = lambda t: f"Depth {t[0]}{iter_msg}"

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
                relabelled = []
                for ev in unblocked:
                    next_mt, next_gts, targets = fm.relabel_problem(
                        depth, rec.res, ev, iter_out=rec.iter_out, iter_logger=rec.iter_logger,
                        copy_gts=(ev[0] != last_idx))
                    relabelled.append((ev, next_mt, next_gts, targets))
                # Close this task's log (summary + END TASK LOG) right after its handoff
                # step, before running any nested-fix sub-tasks (depth, 1), (depth, 2), ...
                rec.iter_logger.end_report(*rec.min_repr)

                for ev, next_mt, next_gts, targets in relabelled:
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

            if next_frontier and hold is None and self._checkpointing and (depth + 1) < self.ctx.max_iter:
                fm.save_checkpoint(depth + 1, 'serial', next_frontier, perm_tcf)
            if not next_frontier and hold is not None:
                self.flow_logger.log(f"Every active universe reached the input MUL-tree by depth {depth}.", 'i')
            elif not next_frontier:
                self.flow_logger.log(f"Depth {depth} complete: no valid events passed the cutoff. "
                                     f"Serial search finished.", 'i')
            else:
                self.flow_logger.log(f"Depth {depth} complete: {len(next_frontier)} active branch(es) "
                                     f"advancing to depth {depth + 1}.", 'i')
            frontier = next_frontier
            depth += 1

        return [], perm_tcf

    def run_full(self, ckpt: Optional[Dict[str, Any]] = None) -> SmrtTree:
        """Serial ('full') mode: the serial regime to completion, then the best universe.
        ckpt: a saved frontier (FlowManager.load_checkpoint) to resume from."""
        self.flow_logger.title_banner("Starting Fully Sequential Mode")
        if ckpt is not None:
            frontier, perm_tcf = ckpt['frontier'], ckpt['perm_tcf']
        else:
            frontier, perm_tcf = [(self.tcf.st, self.tcf.gts, (0, 0), "S0")], self.tcf
        self._run_serial(frontier, self.ctx.max_iter, perm_tcf)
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
            if next_tasks and self._checkpointing and (depth + 1) < stop_depth:
                fm.save_checkpoint(depth + 1, 'split', next_tasks, perm_tcf)
            if next_tasks:
                self.flow_logger.log(f"Depth {depth} complete: spawning {len(next_tasks)} subproblem(s) "
                                     f"at depth {depth + 1}.", 'i')
            else:
                self.flow_logger.log(f"Depth {depth} complete: no new subproblems passed the cutoff. "
                                     f"Split search finished.", 'i')
            for t in next_tasks:
                self.flow_logger.log(f"  Task ID: {t[2]}, Number of Species Leaves: {len(t[0].ete_tree)}", 'd')

            current_tasks = next_tasks
            depth += 1

        return perm_tcf

    def run_split(self, ckpt: Optional[Dict[str, Any]] = None) -> SmrtTree:
        """
        Binary Split Mode. Folders are 'Depth.Index' (as tracked in 'history').
        Few tasks (< procs): each task gets several cores (low-level parallelism);
        many tasks (> procs): each task gets one core (high-level parallelism).
        ckpt: a saved frontier (FlowManager.load_checkpoint) to resume from.
        """
        self.flow_logger.title_banner("Starting Binary Split Mode")

        root_task_id = (0, 0)
        if ckpt is not None:
            current_tasks, perm_tcf = ckpt['frontier'], ckpt['perm_tcf']
        else:
            current_tasks, perm_tcf = [(self.tcf.st, self.tcf.gts, root_task_id, "S0")], self.tcf

        self._run_split_loop(current_tasks, root_task_id, perm_tcf)
        final_tree = self._final_tree(split_root=root_task_id)

        self.flow_logger.title_banner("Binary Split Mode Finished")
        return final_tree

    # ------------------------------------------------------------------------------
    # Mixed regime
    # ------------------------------------------------------------------------------

    def run_mixed(self, ckpt: Optional[Dict[str, Any]] = None) -> SmrtTree:
        """
        Serial regime for depths < switch, then the split regime from every universe that
        is still active at the switch. One task id, (switch, 0), roots the split regime of
        every such universe - they differ by state id, exactly like beam split tasks.
        The global --iter limit applies to the whole run, serial part included.
        ckpt: a saved frontier (FlowManager.load_checkpoint) to resume from - serial (before
        the switch, or at it) or split.
        """
        switch = self.ctx.mixed_switch
        self.flow_logger.log(f"Starting Mixed Mode: serial until depth {switch}, then split.", 'i')
        if ckpt is not None and ckpt['regime'] == 'split':
            self.flow_logger.title_banner("Starting Binary Split Mode")
            self._run_split_loop(ckpt['frontier'], (switch, 0), ckpt['perm_tcf'])
            final_tree = self._final_tree(split_root=(switch, 0))
            self.flow_logger.title_banner("Mixed Mode Finished")
            return final_tree

        self.flow_logger.title_banner("Starting Fully Sequential Mode")
        if ckpt is not None:
            frontier, perm_tcf = ckpt['frontier'], ckpt['perm_tcf']
        else:
            frontier, perm_tcf = [(self.tcf.st, self.tcf.gts, (0, 0), "S0")], self.tcf
        stop = min(switch, self.ctx.max_iter)
        frontier, perm_tcf = self._run_serial(frontier, stop, perm_tcf)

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


if __name__ != "__main__":
    import types as _types

    class _CallableMainModule(_types.ModuleType):
        """Allows `from grandma import main; main(...)` to remain callable even after
        `grandma.main` is imported (which binds the submodule onto `grandma.main`)."""
        def __call__(self, args_list: Optional[List[str]] = None, return_results: bool = False) -> Optional[dict]:
            return main(args_list, return_results)

    sys.modules[__name__].__class__ = _CallableMainModule


if __name__ == "__main__":
    main()