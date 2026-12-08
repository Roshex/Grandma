import json
import random
from pathlib import Path
from typing import List, Tuple, Optional, Union, Any
from ete3 import Tree, TreeNode

from .models import SmrtTree
from .ops import TreeLoader
from multree.reticulate_tree import ReticulateTree


def split_exec_args(exec_args: str) -> List[str]:
    """One execution's arguments, split as a shell would. On Windows a backslash is a path
    separator there, not an escape character (shlex would drop it)."""
    import os
    import shlex
    if not exec_args:
        return []
    return shlex.split(exec_args.replace("\\", "/") if os.name == "nt" else exec_args)


def exec_dir_name(exec_args: str, prefix: str = "out3_") -> str:
    """The folder of one execution of a dataset: its arguments joined by '_', dashes stripped, e.g.
    "-m full --nesting r" -> "out3_m_full_nesting_r". Characters that cannot be in a folder name
    (path separators, ':' and the like) become '-': "-x data/p.txt" -> "out3_x_data-p.txt"."""
    import re
    parts = split_exec_args(exec_args)
    clean = [re.sub(r'[\\/:*?"<>|]+', '-', p.strip('-')).strip('-') for p in parts]
    return f"{prefix}{'_'.join(clean)}" if parts else f"{prefix}default"


# Modes that end without a final tree: finished when their log reaches the end report.
_NO_TREE_MODES = r"(label-sp|label_sp|labeltree|count-mts|count_mts|numtrees|build-mts|build_mts|buildmultrees" \
                 r"|check-nums|check_nums|checknums|repair)"


def run_finished(run_dir: Union[str, Path]) -> bool:
    """Whether the GRANDMA run in run_dir got to its end: it wrote final_multree.tre (written once,
    at the very end), or - for --norun and the modes without a final tree - its log reached the end
    report. A log with a fatal exception is not finished. (The log's "Total execution time" alone
    is not enough: an iterative run writes one per task.)"""
    import re
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return False
    log = run_dir / "grandma.log"
    if not log.exists():
        logs = sorted(p for p in run_dir.glob("*.log") if "benchmark" not in p.name)
        log = logs[0] if logs else None
    text = log.read_text(errors="replace") if log else ""
    if "FATAL EXCEPTION" in text or "Traceback (most recent call last)" in text:
        return False
    if (run_dir / "final_multree.tre").exists() or "--norun SET" in text:
        return True
    called = re.search(r"The program was called as:(.*)", text)
    no_tree = called and re.search(r"(?:-m|--mode)[ =]" + _NO_TREE_MODES + r"(?:\s|$)|--(?:labeltree|numtrees|buildmultrees|checknums)\b",
                                   called.group(1))
    return bool(no_tree) and "Total execution time" in text

class DatasetGenerator:
    def __init__(self, 
                 args: Optional[Any],
                 output_dir: Union[str, Path], 
                 logger: Optional[Any]):
        
        self.base_st_text = Path(args.spec_input).read_text().strip()
        self.output_dir = Path(output_dir)
        self.args = args
        self.logger = logger
        self.is_execute = False
        self.is_generate = False
        
        # Load JSON Configuration
        with open(args.generate, 'r') as f:
            self.config = json.load(f)

        task = self.config.get("task", "generate")
        if not task in {"generate", "g", "execute", "e", "g+e", "e+g"}:
            self.logger.log(f"Invalid task '{task}' in config. Must be one of '(g)enerate', '(e)xecute', or 'g+e'.", 'e')
        else:
            if task in {"execute", "e", "g+e", "e+g"}:
                self.is_execute = True
            if task in {"generate", "g", "g+e", "e+g"}:
                self.is_generate = True
            
        self.n_gts = self.config.get("n", 50)
        
        # Parse rates (can be float or dict)
        rates = self.config.get("rates", 0.1)
        if isinstance(rates, (float, int)):
            self.h_err = float(rates)
            self.dup_err = float(rates)
            self.loss_err = float(rates)
        else:
            self.h_err = rates.get("h_err", 0.1)
            self.dup_err = rates.get("dup_err", 0.1)
            self.loss_err = rates.get("loss_err", 0.1)

        self.executions = self.config.get("executions", [""])
        # "skip_finished": true - executions whose folder holds a finished run are not run again
        # (to continue an interrupted batch); a folder with an unfinished run is run again in place.
        self.skip_finished = bool(self.config.get("skip_finished", False))

    def run(self):
        datasets = self.config.get("datasets", {})
        if self.is_generate:
            self.logger.log(f"\n# --- Generating Histories for {len(datasets)} Datasets ---\n#", 'i')

        ds_dirs = []
        for name, events in datasets.items():
            if self.is_generate:
                self.logger.log(f"Generating dataset: {name} with {len(events)} event(s).", 'i')
                self._generate_dataset(name, events)
            ds_dirs.append(self.output_dir / name)

        # --- EXECUTE GRANDMA ON GENERATED DATASETS ---
        if self.is_execute:

            import sys
            import shlex
            import subprocess

            self.logger.log(f"\n# --- Starting Batch Execution on {len(ds_dirs)} Datasets ---\n#", 'i')
            
            # 1. Construct Base Command
            # We filter out the --generate flag and any existing input/output flags
            # to avoid conflicts when we append the new ones.
            # `python -m grandma` works however this run was started (the `grandma` command,
            # python -m grandma, gran.py); sys.argv[0] does not (a console-script .exe on
            # Windows, a relative-import module with -m). The package's parent folder goes on
            # PYTHONPATH so that an uninstalled checkout runs the same code.
            import os
            base_cmd = [sys.executable, "-m", "grandma"]
            env = dict(os.environ)
            pkg_parent = str(Path(__file__).resolve().parent.parent)
            env["PYTHONPATH"] = os.pathsep.join(p for p in (pkg_parent, env.get("PYTHONPATH", "")) if p)

            skip_next = False
            # Flags we must remove so we can override them
            override_flags = {'-s', '--species-tree', '-g', '--gene-trees', '-o', '--output-dir', '--generate', '-m', '--mode', '--nesting',
                              '--start'}
            
            for arg in sys.argv[1:]:
                if skip_next:
                    skip_next = False
                    continue
                if arg == '--overwrite':           # decided per execution below
                    continue
                
                # Handle flag=value syntax
                if any(arg.startswith(f"{f}=") for f in override_flags):
                    continue
                
                if arg in override_flags:
                    skip_next = True 
                    continue
                
                base_cmd.append(arg)

            # 2. Loop Datasets and Executions
            for ds_dir in ds_dirs:
                self.logger.log(f">> Running GRANDMA on {ds_dir.name}...", 'i')
                
                for exec_args_str in self.executions:
                    cmd = base_cmd.copy()
                    
                    # Parse the string into safe CLI arguments
                    exec_args = split_exec_args(exec_args_str)
                    
                    # Build a clean directory name from the arguments (e.g. "-m full --nesting r" -> "out3_m_full_nesting_r")
                    mode_str = exec_dir_name(exec_args_str)
                    if self.skip_finished and run_finished(ds_dir / mode_str):
                        self.logger.log(f"  Finished already, skipped: {ds_dir.name}/{mode_str}", 'i')
                        continue
                    # An execution folder that already holds a run: resume it when only the
                    # unfinished ones are run (skip_finished), otherwise start it over.
                    start = []
                    if (ds_dir / mode_str).exists():
                        if self.skip_finished:
                            self.logger.log(f"  Unfinished, resumed in its folder: {ds_dir.name}/{mode_str}", 'w')
                            start = ['--start', 'auto']
                        else:
                            start = ['--start', '0']
                    
                    # Inject paths and execution args
                    cmd.extend(['-s', str(ds_dir / "species_tree.tre")])
                    cmd.extend(['-g', str(ds_dir / "gene_trees.tre")])
                    cmd.extend(['-o', str(ds_dir / mode_str)])
                    cmd.extend(exec_args)
                    cmd.extend(start)
                    
                    self.logger.log(f"  Command: {' '.join(cmd)}", 'i')
                    
                    try:
                        # Run in subprocess to ensure clean memory/state for every run
                        subprocess.check_call(cmd, env=env)
                    except subprocess.CalledProcessError as e:
                        self.logger.log(f"Failed to run on {ds_dir.name} with args '{exec_args_str}'. Error code: {e.returncode}", 'w')
                    except Exception as e:
                        self.logger.log(f"Critical error executing {ds_dir.name} with args '{exec_args_str}': {e}", 'w')
                        
            self.logger.log(f"\n--- Batch Execution Completed ---\n", 'i')

    def _generate_dataset(self, name: str, events: List[Tuple[str, str]]):
        ds_dir = self.output_dir / name
        ds_dir.mkdir(parents=True, exist_ok=True)

        # Reproducible: every draw below comes from `random`, seeded from --seed and the dataset's
        # name (a str seed is hashed with SHA-512, so it does not depend on PYTHONHASHSEED). A
        # dataset is therefore the same whatever else the plan holds or in which order it runs.
        random.seed(f"{getattr(self.args, 'seed', 42)}|{name}")

        # 1. Build Ground Truth ST (Cumulative)
        # Parse with format=1 to support internal node names
        rt = ReticulateTree(self.base_st_text, is_multree=True)
        if rt.retnodes:
            self.logger.log(f"Species tree used by the generator must be singly-labelled. Found reticulation nodes: {rt.retnodes}", 'e')
        base_tree_obj = Tree(self.base_st_text, format=1)
        st_wrapper = SmrtTree(tree_obj=base_tree_obj)

        # Apply all events to ST to get the Ground Truth
        if events:
            for k, (h1_name, h2_name) in enumerate(events):
                # 1. Find Source (Single Lineage)
                h1_node = st_wrapper.get_node(h1_name)
                
                # 2. Find Targets (All matching copies)
                # Resolve pure name to find all instances (e.g., SpeciesA, SpeciesA*)
                # If h2_name is a specific node name (e.g. <3>), get its pure form
                temp_node = st_wrapper.get_node(h2_name)
                targets = st_wrapper.match(temp_node.pure) if temp_node else []
                
                if not h1_node or not targets:
                    self.logger.log(f"  Dataset {name}: Skipping event {k} ({h1_name}->{h2_name}) in ground truth: source or target nodes not found.", 'w')
                    continue
                
                # Apply Graft to ALL targets
                for i, target in enumerate(targets):
                    # We copy H1 for each target
                    h1_copy = SmrtTree.copy_lineage(h1_node, tag=f"|{k+1}.{i}")
                    graft_name = f"<P{k+1}|{k+1}.{i}>"
                    st_wrapper.ete_tree = SmrtTree.graft_subtree(st_wrapper.ete_tree, target, h1_copy, graft_name)
                
                st_wrapper.refresh()

        final_true_st = st_wrapper.to_str(internals=True)
        
        # 2. Generate Gene Trees
        all_simulated_gts = []
        # Reference for naming the gene leaves (gene_species, unique): the singly-labelled base
        name_ref = SmrtTree(tree_obj=Tree(self.base_st_text, format=1))
        generated_count = 0
        attempts = 0
        max_attempts = self.n_gts * 50

        while generated_count < self.n_gts and attempts < max_attempts:
            attempts += 1
            
            # Start fresh from base
            gt_base_obj = Tree(self.base_st_text, format=1)
            gt_wrapper = SmrtTree(tree_obj=gt_base_obj)
            gt_wrapper._index_nodes()

            # Apply Events with Perturbation
            gt_success = True
            for k, (h1_name, h2_name) in enumerate(events):
                # Source is usually a specific lineage in the base
                p_h1_node = self._perturb_location(gt_wrapper, h1_name)
                
                # Targets: Find all matching candidates in current GT structure
                # We must find matches FIRST, then perturb each one individually
                temp_node = gt_wrapper.get_node(h2_name)
                raw_targets = gt_wrapper.match(temp_node.pure) if temp_node else []
                
                if not p_h1_node or not raw_targets:
                    self.logger.log(f"  Dataset {name}: Skipping event {k} ({h1_name}->{h2_name}) in gene tree: source or target nodes not found.", 'w')
                    gt_success = False; break

                tag = f"" 
                
                # Graft onto ALL perturbed targets (pass the TreeNode object itself — not target_node.name,
                # which collides across copies when tag == "" and would stack every graft onto one copy)
                for target_node in raw_targets:
                    # Perturb this specific target location
                    p_target = self._perturb_location(gt_wrapper, target_node)
                    
                    # If perturbation moved off tree or node lost, try to stick to original
                    if not p_target: p_target = target_node
                    
                    gt_h1_copy = SmrtTree.copy_lineage(p_h1_node, tag=tag) 
                    gt_wrapper.ete_tree = SmrtTree.graft_subtree(gt_wrapper.ete_tree, p_target, gt_h1_copy, "<Graft>")
                
                gt_wrapper.refresh()

            if gt_success:
                # 3. Apply Noise (Duplication Pass)
                # This modifies the tree in-place by expanding nodes
                self._apply_duplication_recursive(gt_wrapper.ete_tree)
                
                # 4. Apply Noise (Loss Pass)
                # Identify survivors and prune everything else
                survivors = self._select_survivors(gt_wrapper.ete_tree)
                
                if len(survivors) >= 3: # Minimal tree size check
                    try:
                        gt_wrapper.ete_tree.prune(survivors, preserve_branch_length=True)
                        
                        # 5. Repair Tips: unique gene_species names (the call needs repair=True and
                        # the species tree; without them it raised, and every gene tree was skipped)
                        ok, _msg = TreeLoader._check_and_fix_names(gt_wrapper.ete_tree, True, ref=name_ref)
                        if not ok:
                            continue
                        all_simulated_gts.append(gt_wrapper.ete_tree.write(format=9))
                        generated_count += 1
                    except Exception:
                        pass # Prune failed (e.g. root issues), skip

        # 3. Save Files
        st_out = ds_dir / "species_tree.tre"
        with open(st_out, 'w') as f:
            f.write(Tree(self.base_st_text, format=1).write(format=9) + "\n") 
            
        true_st_out = ds_dir / "true_mul_tree.tre"
        with open(true_st_out, 'w') as f:
            f.write(final_true_st + "\n")

        gt_out = ds_dir / "gene_trees.tre"
        with open(gt_out, 'w') as f:
            for gt_str in all_simulated_gts:
                f.write(gt_str + "\n")
                
        self.logger.log(f"  Saved {len(all_simulated_gts)} gene trees to {ds_dir}", 'i')

    def _perturb_location(self, tree: SmrtTree, start: Union[str, TreeNode]) -> Optional[TreeNode]:
        """Randomly walks up or down from start_node based on h_err."""
        curr = start if isinstance(start, TreeNode) else tree.get_node(start)
        if not curr: return None
        
        # Simple geometric walk
        while random.random() < self.h_err:
            if random.random() < 0.5:
                if curr.up: curr = curr.up
            else:
                if not curr.is_leaf(): curr = random.choice(curr.children)
        return curr

    def _apply_duplication_recursive(self, node: TreeNode):
        """
        Pass 1: Structurally expands nodes based on dup_err.
        Modifies tree in-place.
        """
        # Recurse first (bottom-up prevents infinite recursion on new nodes)
        for child in node.children:
            self._apply_duplication_recursive(child)
            
        if random.random() < self.dup_err:
            # Create Dup Event: Node -> (Node_Left, Node_Right)
            # We copy the *children* to the new nodes, effectively duplicating the subtree structure
            # But since we are bottom-up, the children are already processed/expanded.
            
            # Detach current children, using a static snapshot for duplication
            children = [c.detach() for c in list(node.children)]
            
            # Create two copies of the branch point
            left = TreeNode(); left.dist = 0; left.name = node.name
            right = TreeNode(); right.dist = 0; right.name = node.name
            
            # Clone children to both
            for c in children:
                left.add_child(c.copy())
                right.add_child(c) # Original objects go to right
            
            node.add_child(left)
            node.add_child(right)
            node.name = f"Dup_{node.name}" if node.name else "Dup"

    def _select_survivors(self, node: TreeNode) -> List[TreeNode]:
        """
        Pass 2: Selects surviving leaves based on loss_err.
        Returns list of leaf nodes to KEEP.
        """
        survivors = []
        for leaf in node.iter_leaves():
            # Roll for survival (1 - loss_err)
            if random.random() >= self.loss_err:
                survivors.append(leaf)
        return survivors