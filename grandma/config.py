'''
Replaces params.py and global_vars.py. Holds constants and configuration dataclasses.
Handles the input parsing logic from opt_parse.py and spec_tree.py
'''

import re
import os
import shutil
import shlex
import argparse
import copy
import multiprocessing
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Union, List
from dataclasses import dataclass, field, replace, fields

from . import __version__
from .logger import GranLogger, split_command_line
from .models import SmrtTree, HistoryType, TreeCache

import datetime
import sys

# Replicating the dynamic default logic from the original opt_parse.py
def is_raw_input(v: Any) -> bool:
    """Whether an -s/-g value is Newick text rather than a path: it holds a character that
    every Newick string has and Windows paths forbid (the loader's rule, ops._identify_path)."""
    return isinstance(v, str) and any(c in v for c in ('(', ')', ';'))


def is_ploidy_text(v: Any, root: Optional[Path] = None) -> bool:
    """Whether an -x value is the ploidy list itself rather than a file: no such file exists
    (relative paths taken from `root`, default the working directory), and every line that is
    not blank or a '#' comment reads 'species n' with n a number."""
    if not isinstance(v, str) or not v.strip():
        return False
    p = Path(v)
    if root is not None and not p.is_absolute():
        p = root / p
    try:
        if p.exists():
            return False
    except OSError:                      # e.g. a name too long for the file system: not a file
        pass
    rows = [line.split() for line in v.splitlines()]
    rows = [r for r in rows if r and not r[0].startswith('#')]
    if not rows:
        return False
    for r in rows:
        if len(r) != 2:
            return False
        try:
            float(r[1])
        except ValueError:
            return False
    return True


def get_default_outdir() -> str:
    return "grandma_out_" + datetime.datetime.now().strftime("%m-%d-%Y.%I-%M-%S")

# --- Package Metadata (Literal) ---
@dataclass(frozen=True, slots=True)
class GranMetadata:
    """Immutable metadata about the GRANDMA software."""
    authors: str = "Ronen Shtein"
    doi: str = "TBD"
    github: str = "https://github.com/Roshex/Grandma"
    http: str = "TBD"
    release: str = "TBD 2026"
    version: str = __version__

    # GRAMPA Source Metadata
    source_authors: str = "Gregg Thomas, S. Hussain Ather, Matthew Hahn"
    source_doi: str = "https://doi.org/10.1093/sysbio/syx044"
    source_github: str = "https://github.com/gwct/grampa"
    source_http: str = "https://gwct.github.io/grampa/"
    source_release: str = "June 2024"
    source_version: str = "1.4.0"

# --- Global Environment (Static) ---
@dataclass(frozen=True, slots=True)
class GlobalContext:
    """
    Environmental settings that remain constant throughout the application lifecycle.
    Passed to the Engine/Run classes upon initialization.
    """
    # System Resources
    num_processes: int = 1
    seed: int = 42
    
    # Output & Logging Controls
    verbosity: int = 3
    pickles: str = "archive" # 'keep', 'clean', 'store', 'archive'
    maps: bool = False
    plot: bool = False
    norun: bool = False
    nolog: bool = False
    bench: bool = False
    debug: bool = False
    sample: int = 2

    # Global Flow/Algorithm Options
    orth_opt: bool = False
    assess_backbone: bool = False
    lookahead: int = 0
    breadth_max: int = 0
    rescore_top: int = 0     # Split / Mixed: re-rank the best K universes by exact score (0: off)
    max_iter: Union[int, float] = 0
    start_pt: int = 0                 # depth the run starts at (> 0: resumed from a saved frontier)
    resume_from: Optional[Path] = None  # the frontier file a resumed run continues from
    mixed_switch: int = 0
    root_spec: Optional[str] = None
    # For full mode
    # replaces ignore_nesting: bool = False -> ignore (False), rectify (True), strict_rectify (New), model (New)
    nesting: str = "model"
    # For split mode
    min_st_lvs: int = 1 
    min_gt_lvs: int = 2
    # For mt selection
    strict_max: bool = False
    allow_redun: bool = False
      
    # Paths that define the "Session"
    root_dir: Path = field(default_factory=lambda: Path(get_default_outdir()))
    log_file: Optional[Path] = None
    
    # History Tracking (Global State)
    history: HistoryType = field(default_factory=lambda: HistoryType(Path(get_default_outdir()) / "history.json"))

    @property
    def history_file(self) -> Path:
        """Dynamic property derived from the root output dir."""
        return self.root_dir / 'history.json'
    
    @property
    def beam_file(self) -> Path:
        """Dynamic property for the beam search file path."""
        return self.root_dir / 'beam_tracker.json'
    
    def update(self, **changes) -> 'GlobalContext':
        """
        Returns a new GlobalContext with specific fields updated.
        Validates that keys exist to prevent silent errors.
        """
        # Certain fields should not be allowed to be changed
        forbidden_keys = {"seed", "pickles", "maps", "plot", "norun", "nolog", "bench", "sample",
        "orth_opt", "assess_backbone", "lookahead", "breadth_max", "max_iter", "start_pt", "resume_from", "mixed_switch", "nesting",
        "min_gt_lvs", "min_st_lvs", "root_spec", "strict_max", "allow_redun", "root_dir", "log_file", "history"}
        # Safety check to ensure we aren't inventing new fields
        valid_fields = {f.name for f in fields(self)}
        for key in changes:
            if key not in valid_fields:
                raise TypeError(f"GlobalContext got an unexpected keyword argument '{key}'")
            if key in forbidden_keys:
                raise ValueError(f"GlobalContext field '{key}' is not allowed to be changed")

        return replace(self, **changes)
    
    def get_task_dir(self, task_id: Optional[Tuple[int, int]] = None, state_id: str = "S0", is_beam: bool = False) -> Path:
        """Centralized path management for consistent task output directory resolution."""
        if task_id is None:
            return self.root_dir / "output"
        
        depth, idx = task_id
        task_str = f"{depth}.{idx}" if idx is not None else f"{depth}"
        
        # Branch into isolated state folders only if beam search is actively splitting paths
        if is_beam and state_id != "S0":
            return self.root_dir / task_str / state_id / "output"
        
        return self.root_dir / task_str / "output"


# --- Unit of Reconciliation (Dynamic) ---
@dataclass(frozen=True, slots=True)
class TaskConfig:
    """
    Configuration for a SINGLE execution Step.
    Contains sanitized arguments specific to one reconciliation task (~Grampa).
    """
    # I/O for this specific step
    st: Union[str, Path, SmrtTree]
    gts: Optional[Union[str, Path, Dict[int, SmrtTree]]] = None
    output_dir: Path = field(default_factory=lambda: Path(get_default_outdir()))
    run_prefix: str = "grandma"
    repair: str = 'none'
    overwrite: bool = False

    # Mode Target
    mode: str = "single"

    # Algorithm Tunables
    h1_nodes: Optional[Union[str, List[str]]] = None
    h2_nodes: Optional[Union[str, List[str]]] = None
    ploidies: Optional[Union[Path, str, Dict[str, int]]] = None
    optim: int = 0
    unit_rule: int = 1 # 0=Strict, 1=Engine, 2=Maximal
    group_cap: int = 15                    # NO_CAP: no gene tree is filtered by its unit count
    engine: str = 'custom'                 # the --engine preset ('custom': a developer --optim)
    auto_route: bool = False               # engine routed: per gene tree, the sweep or the DP (sweep path),
                                           # and per gene tree and MUL-tree, enumeration or DP (pairwise)
    cap_by_work: bool = False
    quota_gts: str = "equal"
    weights: Tuple[int, int] = (1, 1) # (w_dup, w_loss)
    n_best: int = 1 # max mts to select for processing per Run (non-overlapping H clades & scoring above ST)
    cutoff: Tuple[str, str, Union[float, int]] = ('input', 'abs', 0) # (Reference, DiffFunc, Offset)

    disable_dedup_below: float = 0.05      # duplicate fraction under which dedup is skipped
    dedup_latch: bool = False              # set on child tasks once the serial phase has
                                           # decided against it (see plan_dedup)

    # Legacy Flags
    is_mul_input: bool = False
    # MUL-tree (or network) input: 'min' peels maximal repeated clades and keeps the
    # decompositions with the fewest grafts; 'all' keeps every peel and decomposition
    recover_peels: str = "min"

    # --- Global State Tracking ---
    # For Split/Mixed mode ploidy constraints
    global_tree_cache: Optional[TreeCache] = None
    # For MUL-tree (or network) inputs: the decompositions of the input into grafts, whose
    # events are recovered before the search goes on (grandma.recover.RecoveryPlan)
    recovery: Optional[Any] = None
    # For tracking multiple MT selection searches (i.e., not a simple greedy selection)
    search_state_id: str = "S0"

    def __post_init__(self):
        """Validate the optim bitmask right after dataclass initialization."""
        if not isinstance(self.optim, int) or not (0 <= self.optim <= 31):
            raise ValueError(f"Invalid optimization level: {self.optim}. Must be 0-31.")

    # --- Optimization Switches (Decoded dynamically on access) ---

    @property
    def dedup_gts(self) -> bool:
        """Bit 0 (+1): One representative per class of isomorphic gene trees."""
        return bool(self.optim & 1)

    @property
    def use_gray(self) -> bool:
        """Bit 1 (+2): Gray-code enumeration of ambiguous groups / units."""
        return bool(self.optim & 2)

    @property
    def use_sweep(self) -> bool:
        """Bit 2 (+4): Target sweep for single-target candidates."""
        return bool(self.optim & 4)

    @property
    def use_exact(self) -> bool:
        """Bit 3 (+8): Exact unit states. Without it, reproduces GRAMPA's collapsing exactly."""
        return bool(self.optim & 8)

    @property
    def use_dp(self) -> bool:
        """Bit 4 (+16): pairwise reconciliation by dynamic programming over the units' states
        instead of enumerating their combinations - for BOTH scoring (reconcile_dp) and winner
        mapping (reconcile_dp_map).

        Distinct output behaviour for detailed maps (grandma-detailed.txt):
          * use_dp=False (enumeration): lists EVERY tied optimal map per gene tree (legacy
            GRAMPA 1.4 format).
          * use_dp=True (DP): reports the single canonical optimal map alpha* (least under
            map_order_key) plus the count of tied optimal maps, avoiding exponential tie
            enumeration on uncapped/deep inputs. Under auto_route=True (-e routed), small pairs
            (<= 2^AUTO_ENUM_WORK) still enumerate via Gray code for speed and reduce their
            tied maps to (alpha*, n_maps) so output format matches DP identically."""
        return bool(self.optim & 16)

    @property
    def pickle_dir(self) -> Path:
        """Dynamic property derived from the step's output dir."""
        return self.output_dir / "pkls"
    
    @property
    def log_file(self) -> Path:
        """Dynamic property for the log file path."""
        return self.output_dir / f"{self.run_prefix}.log"
    
    def update(self, **changes) -> 'TaskConfig':
        """
        Returns a new TaskConfig with specific fields updated.
        Validates that keys exist to prevent silent errors.
        """
        # Certain fields should not be allowed to be changed
        forbidden_keys = {'optim', 'unit_rule', 'group_cap', 'cap_by_work', "quota_gts", 'weights',
                          'n_best', 'run_prefix', 'search_state_id', 'engine', 'auto_route'}
        # Safety check to ensure we aren't inventing new fields
        valid_fields = {f.name for f in fields(self)}
        for key in changes:
            if key not in valid_fields:
                raise TypeError(f"TaskConfig got an unexpected keyword argument '{key}'")
            if key in forbidden_keys:
                raise ValueError(f"TaskConfig field '{key}' is not allowed to be changed")

        return replace(self, **changes)

# --- Utility Functions ---

# --- Engines ---
#
# --engine presets: (optim bits, cap applies, auto routing). Bits:
# 1 de-duplication, 2 Gray code, 4 target sweep, 8 exact unit states, 16 DP (scores & maps).
# Every preset but 'grampa' uses exact states, so they all give the same scores on the gene
# trees they keep (proofs, Thm. 2.3, Props. 3.3 and 4.3); 'grampa' reproduces GRAMPA's
# constant states AND all-tied-maps detailed output (no bit 16). Bit 16 switches pairwise
# scoring AND winner mapping to DP (canonical alpha* + tie count, lifting the pairwise
# enumeration ceiling).
DEFAULT_CAP = 15
NO_CAP = 10 ** 9           # a cap no gene tree reaches
DEFAULT_ENGINE = 'mswdp'
ENGINES: Dict[str, Tuple[int, bool, bool]] = {
    'grampa': (1 | 2, True, False),
    'pw':     (1 | 2 | 8, True, False),
    'sw-pw':  (1 | 2 | 4 | 8, True, False),
    'dp':     (1 | 2 | 8 | 16, False, False),
    'sw-dp':  (1 | 2 | 4 | 8 | 16, True, False),
    'routed': (1 | 2 | 4 | 8 | 16, False, True),
    'mswdp':  (1 | 4 | 8 | 16, False, False),
}
# Engine routed picks, for each piece of work, the faster of two exact algorithms. Both give
# the same score and the same canonical map, so these numbers set the speed only; they were
# measured on the 'hard' and 'two' benchmark sets (GRANDMA 2.6.5 review, section 9).
#   Pairwise path: one gene tree against one MUL-tree is enumerated (Gray code) when it has
#   at most 2^AUTO_ENUM_WORK allele assignments, and solved by the DP above that.
AUTO_ENUM_WORK = 5.0
#   Sweep path: a gene tree is swept, or scored by the pairwise DP over every MUL-tree,
#   whichever the cost model below (milliseconds) estimates is cheaper, summed over the
#   donor clades. Sweep, per donor clade: SWEEP_PAIR + SWEEP_COMB x the unit-state
#   combinations it enumerates. DP, per MUL-tree: DP_MT + DP_UNIT x units + COLLAPSE_MT.
#   The DP part also builds every MUL-tree once (BUILD_MT each), so it is used only when
#   the estimated saving exceeds that.
AUTO_COST = dict(SWEEP_PAIR=0.6, SWEEP_COMB=0.012, DP_MT=0.03, DP_UNIT=0.04, COLLAPSE_MT=0.02, BUILD_MT=0.6)
# Relative per-gene-tree overhead of mapping (retmap=True) vs scoring (retmap=False),
# used for the adaptive high-map-demand break-even in Reconciler:
#   f*_pairwise = 1 - r_dedup / rho_map   (where r_dedup = |G_uniq| / |G|).
# Mapping disables de-duplication and adds Map/string construction (~1.4x under
# enumeration) plus canonical backtracking under DP (~2.2x in reconcile_dp_map).
MAP_OVERHEAD_ENUM = 1.4
MAP_OVERHEAD_DP = 2.2
# Cheap pre-gene-tree shortcut in main.py for engines 'mswdp' and 'routed': switching from
# target sweep to 1-pass pairwise beats sweep+map only when (1 - K/M) * T_pw_1pass < T_sweep_all,
# which empirically sits near 0.70-0.75 (since sweep avoids building & collapsing all
# unselected MTs). Below 0.7, engine 'routed' stays on run_sweep() and evaluates the exact
# AUTO_COST break-even once route_by_sweep_work() has measured T_sweep and T_pw_1pass.
SWEEP_TO_PW_FAST_THRESHOLD = 0.7


# --- Resuming a run ---
#
# An iterative run saves its frontier after every depth (FlowManager.save_checkpoint):
# checkpoints/frontier_<d>.pkl holds everything the run needs to go on with depth d.
# --start auto resumes from the last one (depth d is redone, whatever of it had run),
# --start N from frontier N, complete or not, and --start 0 (or --overwrite) starts over.
# Without --start, a folder that holds a previous run stops the program. The settings of a
# resumed run are the original ones, read back from the first "called as" line of the log.

CHECKPOINT_DIR = "checkpoints"
FINAL_FILES = ("final_multree.tre", "final_single_label_form.tre", "final_enriched_newick.tre")
CALLED_AS = "The program was called as:"
WORKING_DIR = "Working directory:"
_ITER_DIR = re.compile(r"^\d+\.\d+$")
_RUN_FILES = ("history.json", "beam_tracker.json", "best_history.json", "multiverse_evolution.png",
              "multiverse_rankings.png", "metrics_plot.png", "final_tree.png", "pkls.tar.gz") + FINAL_FILES


def checkpoints(out_dir: Path) -> Dict[int, Path]:
    """The saved frontiers of the run in out_dir: depth -> file."""
    found: Dict[int, Path] = {}
    folder = out_dir / CHECKPOINT_DIR
    if folder.is_dir():
        for p in folder.iterdir():
            m = re.fullmatch(r"frontier_(\d+)\.pkl", p.name)
            if m and p.is_file():
                found[int(m.group(1))] = p
    return found


def previous_run(out_dir: Path) -> bool:
    """Whether out_dir holds the results or the state of an earlier run."""
    return any((out_dir / name).exists() for name in ("history.json", "final_multree.tre", CHECKPOINT_DIR))


def clear_previous_run(out_dir: Path, prefix: str) -> None:
    """Remove what an earlier run left in out_dir - GRANDMA's own files and folders only (the
    names above, '<prefix>-*' files and the 'depth.index' task folders) - for a fresh start.
    The log is left to the logger, which clears it or appends to it."""
    for name in _RUN_FILES:
        p = out_dir / name
        if p.is_file() or p.is_symlink():
            p.unlink()
    for p in out_dir.glob(f"{prefix}-*"):
        if p.is_file() or p.is_symlink():
            p.unlink()
    folders = [out_dir / CHECKPOINT_DIR, out_dir / "pkls"]
    folders += [c for c in out_dir.iterdir() if _ITER_DIR.match(c.name)]
    for p in folders:
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)


def original_command(log_file: Path) -> Tuple[Optional[List[str]], Optional[str]]:
    """(arguments, working directory) of the run that started the log: its first "called as"
    line (quoted with shlex since 2.6.5, an argument with line breaks in bash's $'...' form since
    2.6.6 - logger.command_line; split on spaces when it holds no quotes, as older logs do) and the working directory logged just before it, if any."""
    if not log_file.is_file():
        return None, None
    cwd = None
    with open(log_file, errors="replace") as f:
        for line in f:
            if WORKING_DIR in line:
                cwd = line.split(WORKING_DIR, 1)[1].strip() or None
            elif CALLED_AS in line:
                rest = line.split(CALLED_AS, 1)[1].strip()
                tokens = split_command_line(rest) if ("'" in rest or '"' in rest) else rest.split()
                return tokens[1:], cwd
    return None, None


class InitParser:
    def __init__(self):
        self.parser = argparse.ArgumentParser(
            prog="grandma",
            description="GRANDMA: Gene-tree Reconciliation Algorithm with MUL-trees.", ###### TBD
            epilog=f"For full documentation, visit: {GranMetadata.github}",
            formatter_class=argparse.RawTextHelpFormatter
        )
        self.parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
        self._add_arguments()
        self.logger = None

    def _add_arguments(self):
        # --- Base Options ---
        g_general = self.parser.add_argument_group("General Options")
        g_general.add_argument("-s", dest="spec_input", default=None, type=str,
            help="A file or string containing a newick formatted species tree on which to search "
                 "for polyploid events. May be a singly-labeled or multi-labeled tree. Required argument, "
                 "unless resuming a previous run or step (such as --plot).")
        g_general.add_argument("-g", dest="genes_input", default=None, type=str,
            help="A file or string containing one or more newick formatted gene trees to reconcile. Known gene "
                 "names if present should be in the format 'geneID_speciesID', where IDs are separated by the 1st "
                 "underscore. May be a singly-labeled or multi-labeled tree (required unless --buildmultrees).")
        g_general.add_argument("-o", "--out", dest="outdir", default=get_default_outdir(), type=str,
            help="Output directory. If it does not exist, it will be created. Default = 'grandma_out_' + timestamp.")
        g_general.add_argument("-f", "--prefix", default="grandma", type=str,
            help="A string prepended to all output files. Default = 'grandma'.")
        g_general.add_argument('-r', '--repair', nargs='?', const='best', default='none', choices=['fast', 'f', 'best', 'b', 'none', 'n'],
            help="If set, attempt to repair input files by forcing bifurcating trees, rooting, valid tip names, and more. "
                 "If used without arguments, defaults to 'best' (Notung-like optimal rooting and polytomy resolution).")
        g_general.add_argument("-p", "--procs", type=int, default=1,
            help="Number of processes to use for parallelizable tasks. Default = 1. Non-positive to autodetect and " 
                 "use all available cores.")
        g_general.add_argument("-v", "--verbosity", type=int, default=2, choices=range(5),
            help="Level of verbosity printed to the screen. 0 = none; 1 = run info; 2 = standard; "
                 "3 = debug; 4 = verbose debugging. Default = 2.")
        g_general.add_argument("--overwrite", action="store_true",
            help="Start over in an output directory that holds a previous run (legacy; the same as --start 0).")
        g_general.add_argument("--generate", type=str, metavar="JSON_CONFIG",
            help="Path to JSON configuration file. Enters Generation Mode (ignores other flags).")

        # --- Algorithmic Options ---
        g_algo = self.parser.add_argument_group("Algorithmic Options")
        g_algo.add_argument("-h1", "--h1", type=str, nargs='+',
            help="Node name or a comma-separated leaves list of one or more (space-separated) nodes from the species "
                 "tree to be considered as parental node 1 (H1). For each node given as a list, the LCA is taken. "
                 "If no labels are specified, all nodes in the species tree are considered.")
        g_algo.add_argument("-h2", "--h2", type=str, nargs='+', help="As -h1, but for parental node 2 (H2).")
        g_algo.add_argument("-x", "--ploidy", type=str, default=None,
            help="Ploidy file, or the same text given directly (one 'species n' per line, e.g. -x 'A 1' or "
                 "-x $'A 1\\nB 2'): a counter of diploid subgenomes ('A 1' = A is at most diploid). Text is read when "
                 "no file of that name exists. If provided, H1 and H2 nodes will be enforced by ploidy levels. "
                 "Default: None.")
        g_algo.add_argument("-c", "--cap", type=int, default=None,
            help="The maximum number of groups with polyploid species a gene tree is allowed to have given a MUL-tree. "
                 "A GT with more than --cap groups for at least one MT, will be skipped entirely. Default: 15 for the "
                 "grampa, pw, sw-pw and sw-dp engines; no cap for mswdp, routed and dp, which do not need one.")
        g_algo.add_argument("-q", "--quota-gts", dest="quota_gts", type=str, choices=['equal', 'e', 'harmonic', 'h', 'per-clade', 'p'], default='equal',
            help="Method for balancing the influence of gene trees during reconciliation. "
                 "(e)qual: No balancing; all GTs contribute equally to the parsimony score [default]. "
                 "(h)armonic: Balance by the harmonic mean Q of topology and support. GTs with Q will have less influence. "
                 "(p)er-clade: Balance directly during reconciliation. Clades with low support will have less influence [Not implemented].")
        g_algo.add_argument("-w", "--weights", type=int, nargs=2, default=[1, 1],
            help="Space-separated integer weights for the parsimony score calculation: 'w_dup w_loss'. Default = '1 1'.")
        g_algo.add_argument("-n", "--n-best", dest="n_best", type=int, default=1,
            help="Maximum top-ranked MUL-trees to select per run for postprocessing and detailed outputs. Default: 1, i.e., only the best "
                 "scoring MT is considered per iteration (Default: 1, All_until_input_st_inclusive: 0, ALL: any negative int).")
        g_algo.add_argument("--min-st-lvs", dest="min_st_lvs", type=int, default=1,
            help="Minimum species tree leaves for a species tree to be considered valid. Specifically relevant for the "
                 "split mode. Default: 1.")
        g_algo.add_argument("--min-gt-lvs", dest="min_gt_lvs", type=int, default=2,
            help="Minimum gene trees leaves per tree for a gene tree to be considered valid. Specifically relevant for "
                 "the split mode. Default: 2.")
        g_algo.add_argument('--nesting', type=str, choices=['ignore', 'i', 'rectify', 'r', 'model', 'm', 'strict_rectify', 's'], default='model',
            help="Behavior for nested hybridization events treatment during the full and mixed modes. "
                 "(i)gnore: Do nothing, ignore nesting scenarios. "
                 "(r)ectify: Autocorrect nested events between iterations, including via sister relationships. "
                 "(s)trict_rectify: Rectify, but only consider internally nested events when tracing missing subgenomes. "
                 "(m)odel: Model nested copies during MT creation. Computationally heaviest, but most exact [default].")
        g_algo.add_argument('--strict-constraint', dest='strict_constraint', action='store_true',
            help="If set, ploidy constraints will apply strictly to number of copies of a species, rather than to "
                 "number of their monophyletic clades.")
        g_algo.add_argument('--allow-redundant-mts', dest='allow_redundant_mts', action='store_true',
            help="If set, the program will not filter out redundant MUL-trees where taxa are grafted below themselves (i.e., having "
                 "identical groupings and scores with those grafted above themselves). This may be useful for debugging and for exact "
                 "reproduction of legacy-GRAMPA output, but is not recommended for general use due to increased runtime and algorithmic " 
                 "incompatibility with full/mixed modes.")
        
        g_algo.add_argument('-e', '--engine', dest='engine', type=str, default=DEFAULT_ENGINE,
            choices=['mswdp', 'routed', 'dp', 'sw-dp', 'sw-pw', 'pw', 'grampa'],
            help="How MUL-trees are scored. 'mswdp' [default]: exact, polynomial multi-graft target-swept DP "
                 "(TS-DP) for BOTH single-target (c=2) and multi-target (c>=3) candidates with delayed MT "
                 "construction and canonical DP maps, no cap (optional -c only); deviates to 1-pass pairwise DP "
                 "only when maps are requested for >70%% of all MTs. 'routed': exact, no cap; 2-step router that "
                 "splits each gene tree between single-target enumeration sweep and pairwise DP, and each pair "
                 "between Gray-code enumeration and DP. 'dp': exact, pairwise dynamic programming (polynomial), "
                 "no cap. 'sw-dp': exact, target sweep for single-target candidates plus DP for multi-target "
                 "candidates and canonical maps, with the cap (-c). 'sw-pw': exact, target sweep for single-target "
                 "candidates plus pairwise enumeration for multi-target candidates and all-tied maps, with the "
                 "cap (-c). 'pw': exact, pairwise enumeration, with the cap. 'grampa': GRAMPA's scores (constant "
                 "unit states, the cap). All but 'grampa' give the same scores on the gene trees they keep. "
                 "Maps: 'mswdp', 'routed', 'dp' and 'sw-dp' report each gene tree's canonical optimal map and "
                 "the number of tied maps; 'sw-pw', 'pw' and 'grampa' list every tied map.")
        g_algo.add_argument('--optim', dest='optim', type=int, default=None,
            help="Developer option, replaces --engine: a bitmask of the algorithms, for testing. 1 = de-duplicate "
                 "gene trees, 2 = Gray-code enumeration, 4 = target sweep, 8 = exact unit states (without it: "
                 "GRAMPA's constant states), 16 = pairwise scores by dynamic programming. The cap applies and maps "
                 "are enumerated, as in GRANDMA 2.6.4. Note: --unit-rule maximal without exact states is NOT sound.")
        g_algo.add_argument('--disable-dedup-below', dest='disable_dedup_below', type=float, default=0.05, metavar='FRAC',
            help="Duplicate fraction below which gene-tree de-duplication is disabled for "
                "SUBSEQUENT iterations of a serial chain. The map is always used in the task "
                "that computed it (the signature pass is already paid). 1.0 disables it "
                "entirely, including the signature pass; to switch it off completely, clear "
                "bit 0 of --optim.")
        g_algo.add_argument('-u', '--unit-rule', dest='unit_rule', default='auto', choices=['auto', 0, 'strict', 1, 'engine', 2, 'maximal'],
        help="How gene-copy clades are collapsed into mapping units. 'auto' (default) uses 'maximal' when exact grouping "
              "is enabled (--optim bit 3) and 'engine' otherwise, which is what preserves GRAMPA score parity. "
              "'maximal' without exact grouping is NOT sound. 'strict' (0) is duplicate-freeness (transitive) and is "
              "for rule comparisons in the tests only (rejected here); 'engine' (1) is sibling-disjointedness, and "
              "'maximal' (2) is maximally-movable.")
        g_algo.add_argument('--cap-by-work', dest='cap_by_work', action='store_true',
        help="Apply --cap to log2 of the number of allele assignments under the grouping actually in use, instead "
              "of to GRAMPA's unit count ('engine' rule). With coarse units (--unit-rule maximal) this retains "
              "more gene trees, but scores are then NOT comparable with runs that use the default metric.")
        
        # --- Flow Control Options ---
        g_flow = self.parser.add_argument_group("Flow Control Options")
        g_flow.add_argument("-m", "--mode", type=str, default="single",
            help="Execution mode. Supported options: "
                 "single: Simple run with a single iteration, equivalent to running Grampa [default]. "
                 "serial (alias: full): Fully sequential search allowing for nested hybridization event inference [computationally expensive]. "
                 "split: Binary split search reducing each depth into outer/inner subproblems [cheap; supports subproblem parallelism]. "
                 "mixed-<int>: Start with serial mode, then switch to split mode after <int> iterations [default w/o int: mixed-3]. "
                 "label-sp: Only label input species tree internal nodes. "
                 "repair: Repair the input trees (defaults to '-r best'), export them, and exit: the species tree alone, or with the gene trees when -g is given. "
                 "count-mts: Count possible MUL-trees only. "
                 "build-mts: Build MUL-trees only. "
                 "check-nums: Count groups only. "
                 "no-st: Skip reconciliation to input. "
                 "st-only: Reconciliation to input only.")
        g_flow.add_argument("-l", "--lookahead", type=int, default=0,
            help="Controls the 'delay' in path selection: a lookahead of `l` at depth `d` evaluates paths which originated at depth `d-l`. "
                 "Keeps only the paths which originated from the origin that produced the best path (at depth `d`), capping the maximum "
                 "active paths back to n^l. Only relevant for iterative modes with n>1. Default: 0 (disabled), Unbounded (=disabled): any "
                 "non-positive int.")
        g_flow.add_argument("-b", "--breadth-max", dest="breadth_max", type=int, default=0,
            help="Controls the maximum number of active paths allowed to proceed at any given depth, keeping only the top `b` paths. "
                 "Only relevant for iterative modes with n>1. Default: 0 (disabled), Unbounded (=disabled): any non-positive int.")
        g_flow.add_argument("--rescore", type=int, default=0, metavar="K",
            help="Split and mixed modes: re-rank the best K universes of the search by the exact score of their "
                 "final MUL-trees against the original gene trees (the search's sum of subproblem deltas is a "
                 "heuristic there), and keep the best. Default: 0 (off).")
        g_flow.add_argument('-i', '--iter', type=int, default=0,
            help="Maximun number of iterations or (~depth) event num for iterative modes; <int>, non-positive to be unlimited. Default = 0.")
        g_flow.add_argument('--start', type=str, default=None,
            help="When the output directory holds a previous run: 'auto' resumes it from its last saved "
                 "frontier (the first incomplete depth is redone), a positive <int> N redoes it from the "
                 "frontier of depth N (complete or not), 0 starts over (same as --overwrite). The resumed run "
                 "uses the original settings, read from the log; differing options are reported and ignored. "
                 "Without --start, a previous run in the output directory stops the program.")
        
        # Cutoff Mode (-c, --cutoff-mode)
        """
        Controls how the top non-input Multi-Trees are filtered during reconciliation.
        Options:
        'input' (0)     : (Default) Filters based on the absolute/relative difference from the input score (using the existing threshold logic).
        'fvall' (-1)    : Creates a score distribution histogram of the current reconciliation. Finds the first local minimum (valley) in frequency and uses its score as the cutoff threshold.
        'lvall' (-2)     : Creates a score distribution histogram of the current reconciliation. Finds the first local minimum (valley) in frequency and uses its score as the cutoff threshold.
        'rvall' (-3)    : Creates a score distribution histogram of the current reconciliation. Finds the first local minimum (valley) in frequency and uses its score as the cutoff threshold.
        'none' (<=-4)     : No cutoff. All top `n_best` MTs will be accepted.
        """

        g_flow.add_argument('--cutoff', type=str, nargs='+', default=['auto'],
            help="Strategy to pass or filter the top non-input MT(s) during reconciliation. Recieves up to 3 space-separated arguments: "
                 "- Reference: 'input' [default] for input tree's score, 'fvall' for first valley in score distribution, 'lvall' for valley "
                 "             left of the input score, 'rvall' for valley right of the input score, or 'none' for no cutoff. "
                 "- Difference function (if Ref is not 'none'): 'abs' for absolute difference [default], or 'rel' for relative difference. "
                 "- Offset (if Ref is not 'none'): <int> for absolute, or <float> for relative. Default = 0 (i.e., no difference from Ref). "
                 "These are optional and may be given in any order. 'auto' [default] is a shorthand for 'input abs 0'. ")
        
        g_flow.add_argument("--root", type=str, default=None,
            help="Root the species tree on the specified node/leaf string or comma-separated clade.")
        g_flow.add_argument("--recover-peels", dest="recover_peels", choices=['min', 'all'], default='min',
            help="How the events of a MUL-tree (or network) species tree are recovered (see --multree). "
                 "'min' [default]: peel only maximal repeated clades and keep the decompositions with the "
                 "fewest grafts (exact A*; a beam search on very large blocks). 'all': every peel and every "
                 "decomposition, as before 2.8 - slower, but it reaches backbones that 'min' does not "
                 "(e.g. ones that split a repeated clade); when that needs more than 50,000 intermediate "
                 "trees, the run falls back to 'min' with a warning.")
        g_flow.add_argument("--orthologies", action="store_true",
            help="After the run, classify every pair of gene copies of one species in each input gene tree "
                 "against the final MUL-tree (paralog, homeolog, ohnolog; over every optimal allele map): "
                 "writes <prefix>-orthologies.txt and <prefix>-labeled-trees.txt.")
        g_flow.add_argument("--assess-backbone", dest="assess_backbone", action="store_true",
            help="After the run, decompose the final MUL-tree into maximal-clade backbones and check "
                 "whether an alternative species tree explains the same MUL-tree in fewer events or "
                 "achieves a lower singly-labelled parsimony score than the input species tree: "
                 "writes <prefix>-backbone-assessment.txt (and <prefix>-alt-backbone.tre if a better "
                 "backbone is found).")

        # --- Output Options ---
        g_output = self.parser.add_argument_group("Output Options")
        g_output.add_argument("--pickles", type=str, choices=['keep', 'k', 'clean', 'c', 'archive', 'a', 'store', 's'], default='archive',
            help="Action to take on the pickle directory after an inference step: "
                 "(k)eep: leave files untouched for instant resuming. "
                 "(c)lean: delete the directory (Warning: prevents resuming). "
                 "(s)tore: store the entire directly as a .tar uncompressed file. "
                 "(a)rchive: compresses the entire directory into a single .tar.gz file (Default; auto-resumed).")
        g_output.add_argument("--maps", action='store_true',
            help="If set, the detailed output file will contain node mappings for each gene tree to each of the lowest "
                 "scoring MUL-tree in the file.")
        g_output.add_argument('--plot', action='store_true',
            help="Plot taxon count, MP score, and normalized score over iterations. Relevant only for iterative modes.")
        g_output.add_argument("--norun", action="store_true",
            help="If set, only print the run info and exit.")
        g_output.add_argument("--nolog", action="store_true",
            help="If set, do not write a log file.")
        g_output.add_argument("--bench", action="store_true",
            help="If set, write a benchmark tsv file with runtime for each step. Only applicable if --norun is not set.")
        g_output.add_argument('--debug', action='store_true',
            help="Enable debug mode for additional outputs to the log file (whereas --v 3 only prints debug messages to screen).")
        g_output.add_argument('--seed', type=int, default=42,
            help="Random seed for sampling and reproducibility. Default = 42.")
        g_output.add_argument('--sample', type=int, default=2,
            help="Number of samples to sample from large iterables. Default = 2.")

        # --- Legacy Flags ---
        g_legacy = self.parser.add_argument_group("Legacy Support")
        g_legacy.add_argument("--multree", dest="is_mul_input", action="store_true",
            help="The species tree is a MUL-tree (auto-detected when a species labels several leaves; a network "
                 "in extended Newick with #H tags is unfolded into its MUL-tree). Its events are recovered first: "
                 "the decompositions into single grafts are explored as serial depths (beam: -n/-b) and the "
                 "best-scoring one is kept. The run then continues from the MUL-tree in the chosen mode: "
                 "'-m st-only' only scores it, 'single' adds one event, serial/split/mixed search on (--iter and "
                 "the mixed switch count the depths after the recovery).")
        g_legacy.add_argument("--labeltree", action="store_true",
            help="If set, the program will read the species tree, print it with internal nodes labeled, and exit.")
        g_legacy.add_argument("--numtrees", action="store_true",
            help="If set, the program will count the number of possible MUL-trees from the inputs and exit.")
        g_legacy.add_argument("--buildmultrees", action="store_true",
            help="If set, only build the MUL-trees from the species tree and exit. "
                 "No reconciliation will be performed. Equivalent to -m build-mts.")
        g_legacy.add_argument("--checknums", action="store_true",
            help="If set, only count the number of groups in each gene tree for each MUL-tree and write them "
                 "to file. No reconciliation will be performed. Equivalent to -m check-nums.")
        g_legacy.add_argument("--no-st", dest="no_st", action="store_true",
            help="If set, the standard reconciliation (reconciling to the singly-labeled species tree) "
                 "will be skipped. Equivalent to -m no-st.")
        g_legacy.add_argument("--st-only", dest="st_only", action="store_true",
            help="If set, only the standard reconciliation (reconciling to the singly-labeled species tree) "
                 "will be performed. Equivalent to -m st-only.")

    @staticmethod
    def resolve_unit_rule(unit_rule: str, use_exact: bool, use_sweep: bool) -> str:
        """
        'maximal' is the coarsest valid decomposition and is strictly cheaper under exact
        grouping - merging k units trades a factor >= 2^k in the outer product for O(|U|) in
        the local DP. It is NOT sound without exact states: collapsing a clade that is not
        duplicate-free is exactly GRAMPA's second grouping defect.
        """
        unit_rule_2_num = {'maximal': 2, 'engine': 1, 'strict': 0}
        if unit_rule == 'auto':
            return 2 if use_exact else 1
        if unit_rule in (2, 'maximal') and not use_exact:
            raise ValueError("--unit-rule maximal requires exact grouping (--optim bit 3): "
                            "without the mixed unit states it under-counts the score.")
        if unit_rule in (0, 'strict', '0'):
            raise ValueError("--unit-rule strict exists for rule comparisons in the tests only: every run "
                            "ends with a pairwise reconciliation of the best MUL-tree, and the pairwise "
                            "grouping (compute_groups) has no strict rule.")
        if unit_rule in (0, 1, 2, '0', '1', '2'):
            return int(unit_rule)
        try:
            return unit_rule_2_num[unit_rule]
        except KeyError:
            raise ValueError(f"Invalid unit rule: {unit_rule}")

    def parse_cutoff(self, vals: List[str]) -> Tuple[str, str, Union[float, int]]:
        """Parses stopping condition list into a typed tuple (Reference, DiffFunc, Offset)."""
        # Failsafe if argparse hasn't converted it to a list yet
        if isinstance(vals, str):
            vals = [vals]
        if len(vals) > 3:
            self.logger.log(f'Cutoff argument received too many values: {vals}', 'e')
        vals = [v.strip().lower() for v in vals]

        # Shorthand overrides
        if 'auto' in vals:
            if len(vals) > 1:
                self.logger.log(f'"auto" cutoff overrides other cutoff arguments. Ignoring: {[v for v in vals if v != "auto"]}', 'w')
            return ('input', 'abs', 0)
        if 'none' in vals:
            if len(vals) > 1:
                self.logger.log(f'"none" cutoff overrides other cutoff arguments. Ignoring: {[v for v in vals if v != "none"]}', 'w')
            return ('none', 'abs', 0)

        # Defaults
        ref, func, offset = 'input', 'abs', 0

        # Order-independent parsing
        for val in vals:
            if val in ('input', 'fvall', 'lvall', 'rvall'):
                ref = val
            elif val in ('abs', 'rel'):
                func = val
            else:
                try:
                    if '.' in val:
                        offset = float(val)
                    else:
                        offset = int(val)
                except ValueError:
                    self.logger.log(f'Ignored invalid cutoff argument: "{val}"', 'w')
                    
        return (ref, func, offset)

    def resolve_mode_logic(self, mode: str, lgflags: Dict[str, bool]) -> Tuple[str, int]:
        """
        Consolidates modern --mode and legacy flags into a single mode string.
        Returns resolved mode and mixed switch value.
        """
        # Sum boolean values safely
        num_set_legacy = sum(bool(v) for v in lgflags.values())
        
        if num_set_legacy > 1:
            self.logger.log("Multiple legacy flags set! One will be chosen according to precedence.", 'w')

        # Priority 1: Direct --mode selection (if not single)
        if mode != "single" and num_set_legacy:
            self.logger.log("Flag --mode overrides legacy flags!", 'w')

        # 'serial' is the name used for the fully sequential regime (split vs serial);
        # 'full' remains the internal name and a valid alias.
        if mode == "serial":
            mode = "full"

        # Parse Complex / Modern Modes
        if mode.startswith("mixed"):
            mixed_switch = 3 # default switch point in mixed mode
            if '-' in mode:
                try:
                    _, mixed_switch_str = mode.split('-')
                    mixed_switch = int(mixed_switch_str)
                    assert mixed_switch > 0
                except (ValueError, AssertionError):
                    self.logger.log(f"Invalid mixed mode format: {mode}. Expected 'mixed' or 'mixed-<int>', where <int> is strictly positive.", 'e')
            mode = "mixed"
        else:
            mixed_switch = 0 # for bin_id in normal split mode
            
            # Map valid legacy aliases from the --mode string into the dictionary
            if mode in {"label-sp", "label_sp", "labeltree"}:
                lgflags['label-sp'] = True
            elif mode in {"count-mts", "count_mts", "numtrees"}:
                lgflags['count-mts'] = True
            elif mode in {"build-mts", "build_mts", "buildmultrees"}:
                lgflags['build-mts'] = True
            elif mode in {"check-nums", "check_nums", "checknums"}:
                lgflags['check-nums'] = True
            elif mode in {"st-only", "st_only"}:
                lgflags['st-only'] = True
            elif mode in {"no-st", "no_st"}:
                lgflags['no-st'] = True
            elif mode not in {"single", "split", "full", "repair"}:
                self.logger.log(f"Unknown mode '{mode}'. Valid modes: single, serial (or full), split, "
                                f"mixed or mixed-<int>, repair, label-sp, count-mts, build-mts, check-nums, "
                                f"st-only, no-st.", 'e')

        # Standardize the final output string based on precedence
        if mode in {"mixed", "split", "full", "repair"}:
            # Major computational modes override all legacy booleans
            pass 
        else:
            # Resolve legacy modes in strict order from "earliest exit" to "longest execution"
            precedence_order = ['label-sp', 'count-mts', 'build-mts', 'check-nums', 'st-only', 'no-st']
            for flag in precedence_order:
                if lgflags.get(flag):
                    mode = flag
                    break
            # No-break clause of the for-else loop: if no legacy flags are set True, default to "single"
            else:
                mode = "single"
                
        return mode, mixed_switch

    @staticmethod
    def resolve_nesting(val: str) -> str:
        if val in ['ignore', 'i']: return 'ignore'
        # if val in ['rectify', 'r']: return 'rectify'
        if val in ['strict_rectify', 's']: return 'strict_rectify'
        if val in ['model', 'm']: return 'model'
        return 'rectify'

    @staticmethod
    def resolve_repair(val: str) -> str:
        if val in ['best', 'b']: return 'best'
        if val in ['fast', 'f']: return 'fast'
        # if val in ['none', 'n']: return 'none'
        return 'none'

    @staticmethod
    def resolve_quota(val: str) -> str:
        if val in ['harmonic', 'h']: return 'harmonic'
        if val in ['per-clade', 'p']: return 'per-clade'
        return 'equal'

    # Options a resumed run may change: they do not affect what is computed.
    RESUME_FREE = frozenset({'start', 'overwrite', 'procs', 'verbosity', 'debug', 'bench', 'plot', 'nolog', 'outdir'})
    # Options that are paths: relative ones are resolved against the original working directory.
    PATH_ARGS = ('spec_input', 'genes_input', 'ploidy')

    def resolve_start(self, args: argparse.Namespace) -> Optional[Union[str, int]]:
        """--start as None (not given), 'auto' or an int >= 0; --overwrite is --start 0."""
        start = args.start
        if start is not None and start != 'auto':
            try:
                start = int(start)
            except ValueError:
                self.parser.error(f"--start must be 'auto' or a non-negative integer, not {args.start!r}")
            if start < 0:
                self.parser.error(f"--start must be 'auto' or a non-negative integer, not {args.start!r}")
        if args.overwrite:
            if start not in (None, 0):
                self.parser.error("--overwrite (start over) contradicts --start " + str(args.start))
            start = 0
        return start

    def option_name(self, dest: str) -> str:
        """The command-line spelling of an option (its longest flag)."""
        for action in self.parser._actions:
            if action.dest == dest and action.option_strings:
                return max(action.option_strings, key=len)
        return dest

    def _explicit_options(self, argv: List[str]) -> Dict[str, Any]:
        """The options given on this command line, without the defaults."""
        parser = copy.deepcopy(self.parser)
        for action in parser._actions:
            if action.dest != 'help':
                action.default = argparse.SUPPRESS
        return vars(parser.parse_args(argv))

    def resume_args(self, argv: List[str], args: argparse.Namespace, log_file: Path, out_dir: Path
                    ) -> Tuple[Optional[argparse.Namespace], List[Tuple[str, Any, Any]]]:
        """
        The settings of a resumed run: the original command, read back from the log (relative
        paths taken from the original working directory, when it was logged), with the
        options of RESUME_FREE taken from this command. Returns them and the deviations: the
        other options of this command whose value differs from the original - reported, and
        not used. (None, []) when the log records no command.
        """
        orig_argv, orig_cwd = original_command(log_file)
        if orig_argv is None:
            return None, []
        orig = self.parser.parse_args(orig_argv)
        base = Path(orig_cwd) if orig_cwd else Path.cwd()

        def as_path(v: Any, root: Path) -> Any:
            # A relative path is resolved against the directory the run was started from;
            # raw Newick or ploidy text is an input, not a path, and is kept as it was given.
            if (not isinstance(v, str) or not v or is_raw_input(v) or is_ploidy_text(v, root)
                    or Path(v).is_absolute()):
                return v
            return str((root / v).resolve())

        for dest in self.PATH_ARGS:
            setattr(orig, dest, as_path(getattr(orig, dest, None), base))
        deviations = []
        for dest, value in self._explicit_options(argv).items():
            if dest in self.RESUME_FREE:
                setattr(orig, dest, value)
                continue
            if dest in self.PATH_ARGS:
                value = as_path(value, Path.cwd())
            if getattr(orig, dest, None) != value:
                deviations.append((dest, getattr(orig, dest, None), value))
        orig.outdir, orig.start, orig.overwrite = str(out_dir), args.start, False
        return orig, deviations

    def parse(self, args_=None) -> Tuple[GlobalContext, TaskConfig]:
        """
        Parses arguments and returns strictly typed configuration objects.
        """
        argv = list(sys.argv[1:]) if args_ is None else [str(a) for a in args_]
        args = self.parser.parse_args(argv)

        # --- Setup Environment and Banner ---
        out_dir = args.outdir if args.outdir else get_default_outdir()
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        
        log_file = out_dir / f"{args.prefix}.log"

        # --- GENERATION MODE INTERCEPT (its own folders: no resume logic) ---
        if args.generate:
            from .generator import DatasetGenerator
            self.logger = GranLogger(log_file, args.verbosity, args.debug, no_log=args.nolog)

            if not args.spec_input:
                # We reuse the -s flag for the base species tree
                self.logger.log("Generation mode requires a base species tree template via -s.", 'e')
                
            if not os.path.exists(args.generate):
                self.logger.log(f"Generator requires a valid JSON configuration file. Not found: {args.generate}", 'e')
            
            generator = DatasetGenerator(args, out_dir, self.logger)
            
            try:
                generator.run()
                print("Generation complete.")
            except Exception as e:
                print(f"Generation failed: {e}")
                import traceback
                traceback.print_exc()
            
            sys.exit(0)

        # --- A previous run in the output directory: stop, resume it, or start over ---
        start = self.resolve_start(args)
        extant = previous_run(out_dir)
        if extant and start is None:
            # Logged as a warning: an error line would mark a finished run as failed.
            msg = (f"The output directory {out_dir} holds a previous run: nothing was done. Use --start auto "
                   f"to resume it, --start N to redo it from depth N, or --start 0 (or --overwrite) to start over.")
            GranLogger(log_file, args.verbosity, args.debug, no_log=args.nolog, clear_log=False).log(msg, 'w')
            print(msg, file=sys.stderr)
            raise SystemExit(2)
        resuming = extant and start != 0
        if extant and start == 0:
            clear_previous_run(out_dir, args.prefix)
        self.logger = GranLogger(log_file, args.verbosity, args.debug, no_log=args.nolog, clear_log=not resuming)
        if not extant and isinstance(start, int) and start > 0:
            self.logger.log(f"--start {start}: the output directory {out_dir} holds no run to resume.", 'e')

        deviations: List[Tuple[str, Any, Any]] = []
        if resuming:
            merged, deviations = self.resume_args(argv, args, log_file, out_dir)
            if merged is None:
                self.logger.log(f"Cannot resume: {log_file.name} does not record the command of the original run. "
                                f"Run with --start 0 to start over.", 'e')
            args = merged

        self.logger.log_software_banner(GranMetadata(), [sys.argv[0]] + argv)
        for dest, was, now in deviations:
            self.logger.log(f"Resuming: {self.option_name(dest)} {now!r} differs from the original run "
                            f"({was!r}); the original setting is used.", 'w')

        quota_gts = self.resolve_quota(args.quota_gts)
        
        if quota_gts == 'per-clade':
            raise NotImplementedError("The 'per-clade' balancing option is not yet implemented.")

        # --- Resolve Argument Logistics ---
        legacy_mode_flags = {
            'label-sp': args.labeltree, 'count-mts': args.numtrees,
            'build-mts': args.buildmultrees, 'check-nums': args.checknums,
            'st-only': args.st_only, 'no-st': args.no_st
        }
        mode, mixed_switch = self.resolve_mode_logic(args.mode, legacy_mode_flags)

        repair = self.resolve_repair(args.repair)
        if mode == 'repair' and repair == 'none':
            self.logger.log("Mode 'repair' selected without choosing a level from --repair. Defaulting to 'best'.", 'i')
            repair = 'best'

        nesting = self.resolve_nesting(args.nesting)

        # Where the run starts: a saved frontier when resuming an iterative mode
        start_pt, resume_from = 0, None
        if resuming:
            iterative = mode in ("full", "split", "mixed")
            saved = checkpoints(out_dir)
            if start == 'auto':
                if (out_dir / "final_multree.tre").exists():
                    self.logger.log(f"The run in {out_dir} is complete: nothing to resume (--start N redoes it "
                                    f"from depth N, --start 0 starts over).", 'i')
                    raise SystemExit(0)
                start_pt = max(saved) if (iterative and saved) else 0
            else:
                if not iterative:
                    self.logger.log(f"--start {start}: mode '{mode}' has no depths to resume from; use --start auto "
                                    f"or --start 0.", 'e')
                if start not in saved:
                    self.logger.log(f"--start {start}: no frontier was saved for depth {start} "
                                    f"(saved: {sorted(saved) or 'none'}).", 'e')
                start_pt = start
            if start_pt > 0:
                resume_from = saved[start_pt]
                for depth, path in saved.items():          # later depths are redone
                    if depth > start_pt:
                        path.unlink()
                for name in FINAL_FILES:
                    if (out_dir / name).exists():
                        (out_dir / name).unlink()
                self.logger.log(f"Resuming from the frontier of depth {start_pt} ({resume_from.name}): depth "
                                f"{start_pt} and every later depth are redone.", 'i')
            else:
                self.logger.log("No complete frontier to resume from: the run starts again from the beginning.", 'i')
                clear_previous_run(out_dir, args.prefix)

        if args.spec_input is None:
            self.logger.log("Species tree input (-s) is required for this mode.", 'e')

        # 1. Determine CPU Count
        if args.procs > 0:
            # User specified value takes precedence
            n_procs = args.procs
        else:
            # Check Cluster Environment Variables
            if 'SLURM_CPUS_PER_TASK' in os.environ:
                # Slurm
                n_procs = int(os.environ['SLURM_CPUS_PER_TASK'])
            elif 'PBS_NP' in os.environ:
                # PBS / Torque
                n_procs = int(os.environ['PBS_NP'])
            elif 'LSB_DJOB_NUMPROC' in os.environ:
                # LSF
                n_procs = int(os.environ['LSB_DJOB_NUMPROC'])
            elif 'NSLOTS' in os.environ:
                # GridEngine
                n_procs = int(os.environ['NSLOTS'])
            else:
                # Local Machine fallback
                try:
                    n_procs = multiprocessing.cpu_count()
                except NotImplementedError:
                    n_procs = 1

        # --- The engine: a preset of the algorithm bits, or a developer --optim ---
        if args.optim is not None:
            optim, engine, auto_route = args.optim, 'custom', False
            use_cap = True
            if args.engine != DEFAULT_ENGINE:
                self.logger.log(f"--optim {optim} replaces --engine {args.engine}.", 'w')
        else:
            engine = args.engine
            optim, use_cap, auto_route = ENGINES[engine]
        if not isinstance(optim, int) or not (0 <= optim <= 31):
            raise ValueError(f"Invalid optimization level: {optim}. Must be 0-31.")
        if args.cap is not None:
            group_cap = args.cap                  # an explicit cap always applies
        else:
            group_cap = DEFAULT_CAP if use_cap else NO_CAP
        use_sweep, use_exact = bool(optim & 4), bool(optim & 8)

        # --mode takes priority over --optim. build-mts exists to output every MUL-tree,
        # and the target sweep scores candidates without building them, so the two
        # cannot be combined: drop the sweep bit for this run.
        if use_sweep and mode == "build-mts":
            self.logger.log("The target sweep (--optim bit 4) skips MUL-tree building, which is all "
                            "--mode build-mts does: running build-mts without the sweep.", 'w')
            optim &= ~4
            use_sweep = False

        # --- Build Global Context ---
        ctx = GlobalContext(
            num_processes = n_procs,
            verbosity     = args.verbosity,
            pickles       = args.pickles,
            maps          = args.maps,
            plot          = args.plot,
            norun         = args.norun,
            nolog         = args.nolog,
            bench         = args.bench,
            debug         = args.debug,
            seed          = args.seed,
            sample        = args.sample,
            orth_opt      = args.orthologies,
            assess_backbone = args.assess_backbone,
            lookahead     = args.lookahead,
            breadth_max   = args.breadth_max,
            rescore_top   = max(0, args.rescore),
            max_iter      = float('inf') if args.iter <= 0 else args.iter,
            start_pt      = start_pt,
            resume_from   = resume_from,
            mixed_switch  = mixed_switch,
            root_spec     = args.root,
            nesting       = nesting,
            min_gt_lvs    = args.min_gt_lvs,
            min_st_lvs    = args.min_st_lvs,
            strict_max    = args.strict_constraint,
            allow_redun   = args.allow_redundant_mts,
            root_dir      = out_dir,
            log_file      = log_file,
            history       = HistoryType(out_dir / "history.json")
        )

        if not 0.0 <= args.disable_dedup_below <= 1.0:
            self.parser.error("--disable-dedup-below must be in [0, 1]")

        # --- Prepare Step Config ---
        tcf = TaskConfig(
            st            = args.spec_input,
            gts           = args.genes_input,
            output_dir    = ctx.root_dir,
            run_prefix    = args.prefix,
            repair        = repair,
            overwrite     = args.overwrite,
            mode          = mode,
            h1_nodes      = args.h1,
            h2_nodes      = args.h2,
            ploidies      = args.ploidy,
            optim         = optim,
            unit_rule     = self.resolve_unit_rule(args.unit_rule, use_exact=use_exact, use_sweep=use_sweep),
            group_cap     = group_cap,
            engine        = engine,
            auto_route    = auto_route,
            cap_by_work   = args.cap_by_work,
            quota_gts     = quota_gts,
            weights       = tuple(args.weights),
            n_best        = args.n_best,
            cutoff        = self.parse_cutoff(args.cutoff),
            is_mul_input  = args.is_mul_input,
            recover_peels = args.recover_peels,

            disable_dedup_below = args.disable_dedup_below,
        )

        return ctx, tcf
    