import json
import random
import shutil
from typing import Tuple, List, Optional, Dict, Set, Callable, Any, NamedTuple
from collections import defaultdict
from pathlib import Path
from functools import partial
from dataclasses import dataclass, field

from .config import GlobalContext, TaskConfig
from .models import Tree, TreeNode, SmrtTree, TaskResult, MulTree, Map, ConcurrTask, GraftRecord, ProtectedDict, HistoryType
from .ops import CommonOps
from .logger import GranLogger


class BatchRecord(NamedTuple):
    """One assimilated task result of a batch (see FlowManager.assimilate_batch)."""
    task_id: Tuple[int, int]
    state_id: str                   # the search state this task ran under
    res: Optional[TaskResult]
    iter_out: Path
    iter_logger: GranLogger
    events: List[Tuple]             # every SELECTED event: (mt_idx, MulTree, new_state_id, _, score)
    min_repr: Optional[Tuple]       # (score, idx, marked tree string) of the task's best tree

class BeamTracker:
    """Manages the Beam Search Tree as a JSON-backed Adjacency List for O(1) tracking."""
    def __init__(self, filepath: Path, fresh: bool = False, persist: bool = True):
        self.filepath = filepath
        self.persist = persist
        # node_id -> {"mt_idx": int, "task": "i.j", "parent": parent_id, "children": [child_ids]}
        initial_state = {"S0": {"mt_idx": 0, "task": "0.0", "parent": None, "children": []}}
        self.state = {
            "next_id": 1,
            "nodes": ProtectedDict(initial_state)
        }
        self.fake_to_real = {}
        self.symlink_anchors = set()
        # A tracker is only meaningful together with the history it indexes: when the run
        # starts without history, a tracker file left in the output directory by an
        # earlier run must not be loaded (its states would have no events behind them).
        if not fresh and self.persist:
            self.load()

    def load(self):
        if self.filepath.exists():
            with open(self.filepath, 'r') as f:
                data = json.load(f)
                self.state['next_id'] = data['next_id']
                # Load JSON and wrap nodes in protection
                self.state['nodes'] = ProtectedDict(data['nodes'])

    def save(self):
        if not self.persist:
            return
        with open(self.filepath, 'w') as f:
            json.dump(self.state, f, indent=4)

    def spawn_child(self, parent_id: str, task: str, mt_idx: int, save: bool = True) -> str:
        """Registers a new branch in the search space and returns its unique ID (e.g. 'S42')."""
        child_id = f"S{self.state['next_id']}"
        self.state['next_id'] += 1
        
        self.state['nodes'][child_id] = {
            "mt_idx": mt_idx,
            "task": task, # strictly string "i.j"
            "parent": parent_id,
            "children": []
        }
        if parent_id in self.state['nodes']:
            self.state['nodes'][parent_id]['children'].append(child_id)
            
        if save:
            self.save()
        return child_id

    def get_descendants(self, node_id: str) -> List[str]:
        """O(V) Fast iterative DFS to fetch all downstream search branches for pruning."""
        descendants = []
        stack = list(self.state['nodes'][node_id]["children"])
        while stack:
            curr = stack.pop()
            descendants.append(curr)
            stack.extend(self.state['nodes'][curr]["children"])
        return descendants

    def get_leaves(self, node_id: str) -> List[str]:
        """Returns all terminal leaf nodes for a given search branch."""
        if node_id not in self.state['nodes']: return []
        leaves = []
        stack = [node_id]
        while stack:
            curr = stack.pop()
            children = self.state['nodes'][curr]["children"]
            if not children:
                leaves.append(curr)
            else:
                stack.extend(children)
        return leaves
    
    @staticmethod
    def _index_symlinks(history: Optional[HistoryType]) -> Tuple[Dict[Tuple[str, str], str], Dict[Tuple[str, str], List[str]]]:
        """Build forward `(task_str, sym_parent) -> src_parent` and reverse `(task_str, src_parent) -> [sym_parent]` maps."""
        fwd: Dict[Tuple[str, str], str] = {}
        rev: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        if not history:
            return fwd, rev
        for task_tuple, parent_dict in history.items():
            t_str = f"{task_tuple[0]}.{task_tuple[1]}"
            for p_id, events in parent_dict.items():
                if isinstance(events, dict) and "__symlink__" in events:
                    src = events["__symlink__"]
                    fwd[(t_str, p_id)] = src
                    rev[(t_str, src)].append(p_id)
        return fwd, rev

    def is_node_blocked(self, node_id: str, history: Optional[HistoryType] = None,
                        _rev_sym: Optional[Dict[Tuple[str, str], List[str]]] = None) -> bool:
        """True iff `node_id` is marked blocked OR has no unblocked path from root (including symlink edges)."""
        nodes = self.state['nodes']
        if node_id not in nodes:
            return False
        if _rev_sym is None:
            _, _rev_sym = self._index_symlinks(history)

        memo: Dict[str, bool] = {}

        def _is_alive(nid: str, visiting: Set[str]) -> bool:
            if nid in memo:
                return memo[nid]
            if nid in visiting:
                return False
            nd = nodes.get(nid)
            if nd is None or nd.get('blocked', False):
                memo[nid] = False
                return False
            parent = nd.get('parent')
            if not parent:
                memo[nid] = True
                return True
            visiting.add(nid)
            # Alive if direct parent is alive OR any symlink parent pointing to direct parent for this task is alive
            alive = _is_alive(parent, visiting)
            if not alive and _rev_sym:
                for sp in _rev_sym.get((nd['task'], parent), ()):
                    if _is_alive(sp, visiting):
                        alive = True
                        break
            visiting.remove(nid)
            memo[nid] = alive
            return alive

        return not _is_alive(node_id, set())

    def block_branch(self, node_id: str, history: Optional[HistoryType] = None, save: bool = True) -> Set[str]:
        """Marks `node_id` and all descendants not kept alive by an unblocked symlink parent as blocked."""
        nodes = self.state['nodes']
        if node_id not in nodes:
            return set()
        if history is None:
            bad_descendants = set(self.get_descendants(node_id))
            bad_descendants.add(node_id)
            for nid in bad_descendants:
                if nid in nodes:
                    nodes[nid]['blocked'] = True
            if save:
                self.save()
            return bad_descendants

        fwd_sym, rev_sym = self._index_symlinks(history)
        nodes[node_id]['blocked'] = True
        blocked_set: Set[str] = {node_id}

        # Traverse both direct children and any symlinked task children whose last live parent just got blocked.
        queue = list(nodes[node_id]['children'])
        for (t_str, sym_p), src_p in fwd_sym.items():
            if sym_p == node_id and src_p in nodes:
                for cid in nodes[src_p]['children']:
                    if nodes[cid]['task'] == t_str:
                        queue.append(cid)

        seen_q: Set[str] = set()
        while queue:
            cid = queue.pop()
            if cid in seen_q or cid not in nodes:
                continue
            seen_q.add(cid)
            if nodes[cid].get('blocked', False):
                continue
            # Check if cid still has ANY unblocked path from root (e.g. via an unblocked symlink sibling)
            if not self.is_node_blocked(cid, history, _rev_sym=rev_sym):
                continue
            nodes[cid]['blocked'] = True
            blocked_set.add(cid)
            queue.extend(nodes[cid]['children'])
            for (t_str, sym_p), src_p in fwd_sym.items():
                if sym_p == cid and src_p in nodes:
                    for scid in nodes[src_p]['children']:
                        if nodes[scid]['task'] == t_str:
                            queue.append(scid)

        if save:
            self.save()
        return blocked_set

    def build_virtual_graph(self, history: HistoryType):
        """Refreshes read-only symlink indices (`symlink_anchors`, legacy `fake_to_real`) from `history`
        without mutating `self.state['nodes']` (preventing stale/frozen virtual clones across depths)."""
        self.fake_to_real.clear()
        self.symlink_anchors.clear()
        nodes = self.state['nodes']

        # Backward compatibility if loading an older checkpoint/beam_tracker.json containing `is_copy` nodes.
        for nid, ndata in nodes.items():
            if ndata.get('is_copy'):
                p = ndata.get('parent')
                if p and p in nodes and not nodes[p].get('is_copy'):
                    self.symlink_anchors.add(p)
                if 'real_source' in ndata:
                    self.fake_to_real[nid] = ndata['real_source']

        for _task_tuple, parent_dict in history.items():
            for p_id, events in parent_dict.items():
                if isinstance(events, dict) and "__symlink__" in events:
                    self.symlink_anchors.add(p_id)

class PathNavigator:
    """Handles all Dynamic Programming, Greedy Pathing, and Graph Visualizations."""
    def __init__(self, tracker: BeamTracker, history: HistoryType, out_dir: Path, switch: str, logger: GranLogger, max_combs: int = 500, is_beam: bool = True):
        self.tracker = tracker
        self.history = history
        self.out_dir = out_dir
        self.switch = switch
        self.logger = logger
        self.max_combs = max_combs
        self.is_beam = is_beam
        # States of the universe chosen by the last get_multiverse_history() call
        self.best_states: Set[str] = set()
        # States at which a universe ends before reaching the input MUL-tree (recovery cut
        # short by the beam): such universes are not complete and score +inf.
        self.dead_states: Set[str] = set()
        # Prep happens strictly here
        self.tracker.build_virtual_graph(self.history)

    def _parse_task(self, task_str: str) -> Tuple[int, int]:
        """Helper to standardize task string formatting."""
        return tuple(map(int, task_str.split('.')))

    def _get_hist_node(self, task_tuple: Tuple[int, int], parent_id: str, node_id: str) -> dict:
        """Safely fetches history data natively from HistoryType."""
        if task_tuple not in self.history: return {}
        
        real_parent = self.tracker.fake_to_real.get(parent_id, parent_id)
        real_node = self.tracker.fake_to_real.get(node_id, node_id)
        
        parent_data = self.history[task_tuple].get(real_parent, {})
        
        if "__symlink__" in parent_data:
            src_parent = parent_data["__symlink__"]
            return self.history[task_tuple][src_parent][real_node]
            
        return parent_data.get(real_node, {})

    def _build_dag_indices(self):
        """Build read-only symlink-aware indices over `self.history` and `self.tracker.state['nodes']`
        in O(|history| + |V|), without mutating `tracker.state['nodes']`."""
        nodes = self.tracker.state['nodes']
        hist_pos = {t: k for k, t in enumerate(self.history)}
        tasks_of: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        symlink_map: Dict[Tuple[Tuple[int, int], str], str] = {}
        for t_tuple, parent_dict in self.history.items():
            for parent, events in parent_dict.items():
                tasks_of[parent].append(t_tuple)
                if isinstance(events, dict) and "__symlink__" in events:
                    symlink_map[(t_tuple, parent)] = events["__symlink__"]

        children_by_task: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        for nid, ndata in nodes.items():
            if ndata.get('is_copy'):
                continue
            for cid in ndata.get('children', ()):
                cnode = nodes.get(cid)
                if cnode is not None and not cnode.get('is_copy'):
                    children_by_task[(nid, cnode['task'])].append(cid)

        return hist_pos, tasks_of, symlink_map, children_by_task

    @staticmethod
    def _resolve_owner(symlink_map: Dict[Tuple[Tuple[int, int], str], str],
                       t_tuple: Tuple[int, int], node_id: str) -> str:
        curr = node_id
        seen: Set[str] = set()
        while (t_tuple, curr) in symlink_map and curr not in seen:
            seen.add(curr)
            curr = symlink_map[(t_tuple, curr)]
        return curr

    @staticmethod
    def _merge_sorted_top_k(option_lists: List[List[Tuple[float, Set[str], str]]], k: int
                            ) -> List[Tuple[float, List[Tuple[float, Set[str], str]]]]:
        """Exact O(K log K) best-first merge of sorted option lists to top-k combinations.
        Returns `[(sum_delta, [chosen_opt_per_task, ...]), ...]` sorted ascending by sum_delta."""
        import heapq

        if not option_lists or any(not lst for lst in option_lists):
            return []
        acc: List[Tuple[float, List[Tuple[float, Set[str], str]]]] = [
            (opt[0], [opt]) for opt in option_lists[0][:k]
        ]
        for nxt in option_lists[1:]:
            if not acc or not nxt:
                return []
            heap = [(acc[0][0] + nxt[0][0], 0, 0)]
            visited = {(0, 0)}
            merged: List[Tuple[float, List[Tuple[float, Set[str], str]]]] = []
            while heap and len(merged) < k:
                s, i, j = heapq.heappop(heap)
                merged.append((s, acc[i][1] + [nxt[j]]))
                if i + 1 < len(acc) and (i + 1, j) not in visited:
                    visited.add((i + 1, j))
                    heapq.heappush(heap, (acc[i + 1][0] + nxt[j][0], i + 1, j))
                if j + 1 < len(nxt) and (i, j + 1) not in visited:
                    visited.add((i, j + 1))
                    heapq.heappush(heap, (acc[i][0] + nxt[j + 1][0], i, j + 1))
            acc = merged
        return acc

    def compute_exact_dp(self, start_node: str = "S0", max_depth: Optional[int] = None
                         ) -> Tuple[Dict[str, float], Dict[str, Dict[Tuple[int, int], Optional[str]]],
                                    Dict[str, float], Dict[str, List[Tuple[Tuple[int, int], str]]],
                                    Dict[Tuple[Tuple[int, int], str], str]]:
        """Exact O(|V| + |E|) bottom-up DAG DP (zero `max_combs` truncation, live symlink resolution).
        Returns `(best_down, best_choice, local_deltas, expected_tasks_of, symlink_map)`."""
        self.tracker.build_virtual_graph(self.history)
        nodes = self.tracker.state['nodes']
        hist_pos, tasks_of, symlink_map, children_by_task = self._build_dag_indices()

        best_down: Dict[str, float] = {}
        best_choice: Dict[str, Dict[Tuple[int, int], Optional[str]]] = {}
        local_deltas: Dict[str, float] = {}
        expected_tasks_of: Dict[str, List[Tuple[Tuple[int, int], str]]] = {}

        def dfs(node_id: str) -> float:
            if node_id in best_down:
                return best_down[node_id]
            node = nodes[node_id]
            task = self._parse_task(node['task'])
            parent_id = node['parent']
            current_depth = task[0]

            passed = True
            blocked = node.get('blocked', False)
            local_delta = 0.0
            if parent_id:
                ev = self._get_hist_node(task, parent_id, node_id)
                in_data = self._get_hist_node(task, parent_id, "In")
                in_score = in_data['score']
                passed = ev.get('passed', True)
                local_delta = (ev['score'] - in_score) if passed else 0.0
            local_deltas[node_id] = local_delta

            if not passed or blocked or (max_depth is not None and current_depth >= max_depth):
                val = float('inf') if node_id in self.dead_states else local_delta
                best_down[node_id] = val
                best_choice[node_id] = {}
                expected_tasks_of[node_id] = []
                return val

            real_node = self.tracker.fake_to_real.get(node_id, node_id)
            listed = set(tasks_of.get(real_node, ())) | set(tasks_of.get(node_id, ()))
            expected_tasks = [
                (t_tuple, f"{t_tuple[0]}.{t_tuple[1]}")
                for t_tuple in sorted(listed, key=hist_pos.__getitem__)
            ]
            expected_tasks_of[node_id] = expected_tasks

            if not expected_tasks:
                val = float('inf') if node_id in self.dead_states else local_delta
                best_down[node_id] = val
                best_choice[node_id] = {}
                return val

            total = local_delta
            choices: Dict[Tuple[int, int], Optional[str]] = {}
            for t_tuple, t_str in expected_tasks:
                owner = self._resolve_owner(symlink_map, t_tuple, real_node)
                cids = children_by_task.get((owner, t_str), [])
                if cids:
                    best_c = min(cids, key=dfs)
                    choices[t_tuple] = best_c
                    total += dfs(best_c)
                else:
                    choices[t_tuple] = None  # failed branch: delta 0.0

            best_down[node_id] = total
            best_choice[node_id] = choices
            return total

        if start_node in nodes:
            dfs(start_node)
        return best_down, best_choice, local_deltas, expected_tasks_of, symlink_map

    def compute_all_universes(self, start_node: str = "S0", max_depth: Optional[int] = None,
                              max_combs: Optional[int] = None
                              ) -> Tuple[List[Tuple[float, Set[str], str]], Dict[str, float]]:
        """
        Computes top-k combinatorial universes using Delta Scoring (Parsimony Savings),
        read-only live symlink resolution, per-node DAG memoization, and O(K log K) top-K merge.
        Returns a sorted list of: (Delta Score, Set of Node IDs, Formatted Lineage String)
        """
        self.tracker.build_virtual_graph(self.history)
        k_limit = self.max_combs if max_combs is None else max_combs
        nodes = self.tracker.state['nodes']
        memo: Dict[str, float] = {}
        results_cache: Dict[str, List[Tuple[float, Set[str], str]]] = {}
        hist_pos, tasks_of, symlink_map, children_by_task = self._build_dag_indices()

        def traverse(node_id: str) -> List[Tuple[float, Set[str], str]]:
            if node_id in results_cache:
                return results_cache[node_id]

            node = nodes[node_id]
            task = self._parse_task(node['task'])
            parent_id = node['parent']
            current_depth = task[0]

            # --- Calculate Local Delta (Parsimony Savings) ---
            passed = True
            blocked = node.get('blocked', False)
            local_delta = 0.0
            if parent_id:
                ev = self._get_hist_node(task, parent_id, node_id)
                in_data = self._get_hist_node(task, parent_id, "In")
                in_score = in_data['score']
                passed = ev.get('passed', True)
                local_delta = (ev['score'] - in_score) if passed else 0.0

            # --- Base Case: Forced Leaf ---
            if not passed or blocked or (max_depth is not None and current_depth >= max_depth):
                if node_id in self.dead_states:
                    local_delta = float('inf')
                memo[node_id] = local_delta
                res = [(local_delta, {node_id}, node_id)]
                results_cache[node_id] = res
                return res

            # --- Identify Expected Tasks from History ---
            real_node = self.tracker.fake_to_real.get(node_id, node_id)
            listed = set(tasks_of.get(real_node, ())) | set(tasks_of.get(node_id, ()))
            expected_tasks = [
                (t_tuple, f"{t_tuple[0]}.{t_tuple[1]}")
                for t_tuple in sorted(listed, key=hist_pos.__getitem__)
            ]

            # --- Base Case: Natural Leaf ---
            if not expected_tasks:
                if node_id in self.dead_states:
                    local_delta = float('inf')
                memo[node_id] = local_delta
                res = [(local_delta, {node_id}, node_id)]
                results_cache[node_id] = res
                return res

            # --- Build Sorted Options for ALL Expected Branches (resolving symlinks read-only) ---
            task_options: List[List[Tuple[float, Set[str], str]]] = []
            for t_tuple, t_str in expected_tasks:
                owner = self._resolve_owner(symlink_map, t_tuple, real_node)
                cids = children_by_task.get((owner, t_str), [])
                if cids:
                    options: List[Tuple[float, Set[str], str]] = []
                    for cid in cids:
                        options.extend(traverse(cid))
                    options.sort(key=lambda x: x[0])
                    task_options.append(options[:k_limit])
                else:
                    task_options.append([(0.0, set(), f"FAIL({t_str})")])

            # --- Exact O(K log K) Merge ---
            merged = self._merge_sorted_top_k(task_options, k_limit)
            pruned: List[Tuple[float, Set[str], str]] = []
            for child_delta_sum, combo in merged:
                delta_sum = local_delta + child_delta_sum
                combined_nodes = {node_id}
                for c in combo:
                    combined_nodes.update(c[1])
                if len(combo) == 1:
                    lineage_str = f"{node_id} -> {combo[0][2]}"
                else:
                    branches = " & ".join(f"({c[2]})" for c in combo)
                    lineage_str = f"{node_id} -> [{branches}]"
                pruned.append((delta_sum, combined_nodes, lineage_str))

            memo[node_id] = pruned[0][0] if pruned else float('inf')
            results_cache[node_id] = pruned
            return pruned

        final_universes = traverse(start_node)
        return final_universes, memo
        
    def _get_greedy_universe(self, start_node: str = "S0", max_depth: Optional[int] = None) -> Set[str]:
        """Fast, top-down extraction of the purely greedy path, symlink- and block-aware."""
        nodes = self.tracker.state['nodes']
        hist_pos, tasks_of, symlink_map, children_by_task = self._build_dag_indices()
        greedy_states = set()
        active = [start_node]
        
        while active:
            next_active = []
            for node_id in active:
                if node_id in greedy_states or node_id not in nodes:
                    continue
                greedy_states.add(node_id)
                node = nodes[node_id]
                if node.get('blocked', False):
                    continue
                task = self._parse_task(node['task'])
                if node['parent']:
                    ev = self._get_hist_node(task, node['parent'], node_id)
                    if not ev.get('passed', True):
                        continue
                if max_depth is not None and task[0] >= max_depth:
                    continue

                real_node = self.tracker.fake_to_real.get(node_id, node_id)
                listed = set(tasks_of.get(real_node, ())) | set(tasks_of.get(node_id, ()))
                expected_tasks = sorted(listed, key=hist_pos.__getitem__)

                for t_tuple in expected_tasks:
                    t_str = f"{t_tuple[0]}.{t_tuple[1]}"
                    owner = self._resolve_owner(symlink_map, t_tuple, real_node)
                    cids = children_by_task.get((owner, t_str), [])
                    best_score = float('inf')
                    best_cid = None
                    for cid in cids:
                        ev = self._get_hist_node(t_tuple, owner, cid)
                        if ev.get('passed', True):
                            s = ev['score']
                        else:
                            s = self._get_hist_node(t_tuple, owner, "In")['score']
                        if s < best_score:
                            best_score = s
                            best_cid = cid
                    if best_cid:
                        next_active.append(best_cid)
            active = next_active
            
        return greedy_states

    def _flatten_history(self, state_ids: Set[str], nodes: Dict[str, Dict]) -> Dict[Tuple[int, int], Dict]:
        """Extracts and formats the flat history sequence from a set of state IDs."""
        flat_hist = {}
        
        for state_id in state_ids:
            if state_id == "S0": continue
            node = nodes.get(state_id)
            if not node: continue
            
            parent_id = node['parent']
            task = self._parse_task(node['task'])
            
            ev = self._get_hist_node(task, parent_id, state_id).copy()
            if not ev: continue
                
            in_data = self._get_hist_node(task, parent_id, "In")
            if in_data:
                ev['in_score'] = in_data.get('score')
                ev['in_tree']  = in_data.get('sp_tree')
                ev['num_gts']  = in_data.get('num_gts')
                
            flat_hist[task] = ev

        return dict(sorted(flat_hist.items()))

    def get_bulk_histories(self, target_states: Set[str]) -> Dict[str, Tuple[Dict, str, Set[str]]]:
        """Computes exact O(|V| + |E|) rerooting DP ONCE (no `max_combs` truncation), then
        reconstructs the exact best universe containing each target state in O(|V_univ|)."""
        nodes = self.tracker.state['nodes']
        best_down, best_choice, local_deltas, expected_tasks_of, symlink_map = self.compute_exact_dp(start_node="S0")
        if "S0" not in best_down:
            return {}

        # Top-down DP over the symlink DAG: compute exact `best_up[u]` = minimum delta of a valid
        # universe from "S0" down to `u` (excluding `best_down[u]`, including all sibling AND-branches),
        # and record the optimal incoming edge `(parent_id, t_tuple)` into `u`.
        _, _, _, children_by_task = self._build_dag_indices()
        best_up: Dict[str, float] = {"S0": 0.0}
        best_in_edge: Dict[str, Tuple[str, Tuple[int, int]]] = {}

        # Process reachable nodes in topological order: S0 first, then ascending (depth, task_idx),
        # so Rectify fix chains (d, 0) -> (d, 1) -> (d, 2) at the same depth stay strictly parent-before-child.
        def _topo_key(nid: str):
            if nid == "S0":
                return (-1, -1, 0)
            t = self._parse_task(nodes[nid]['task'])
            num = int(nid[1:]) if nid.startswith('S') and nid[1:].isdigit() else 0
            return (t[0], t[1], num)

        topo = sorted(best_down.keys(), key=_topo_key)
        for u in topo:
            if u not in best_up or best_up[u] == float('inf'):
                continue
            exp_tasks = expected_tasks_of.get(u, [])
            if not exp_tasks:
                continue
            task_best = {}
            for t_tuple, _t_str in exp_tasks:
                bc = best_choice[u].get(t_tuple)
                task_best[t_tuple] = best_down[bc] if bc is not None else 0.0
            sum_all = sum(task_best.values())
            base_u = best_up[u] + local_deltas[u]
            real_u = self.tracker.fake_to_real.get(u, u)
            for t_tuple, t_str in exp_tasks:
                sib_sum = sum_all - task_best[t_tuple]
                cand_up = base_u + sib_sum
                owner = self._resolve_owner(symlink_map, t_tuple, real_u)
                for cid in children_by_task.get((owner, t_str), ()):
                    if cid not in best_down:
                        continue
                    if cand_up < best_up.get(cid, float('inf')):
                        best_up[cid] = cand_up
                        best_in_edge[cid] = (u, t_tuple)

        def _reconstruct_with_forced(forced: Dict[Tuple[str, Tuple[int, int]], str]) -> Tuple[Set[str], str]:
            state_set: Set[str] = set()

            def build(u: str) -> str:
                state_set.add(u)
                exp_tasks = expected_tasks_of.get(u, [])
                if not exp_tasks:
                    return u
                parts = []
                for t_tuple, t_str in exp_tasks:
                    chosen = forced.get((u, t_tuple), best_choice[u].get(t_tuple))
                    if chosen is not None:
                        parts.append(build(chosen))
                    else:
                        parts.append(f"FAIL({t_str})")
                if len(parts) == 1:
                    return f"{u} -> {parts[0]}"
                return f"{u} -> [" + " & ".join(f"({p})" for p in parts) + "]"

            lineage = build("S0")
            return state_set, lineage

        results: Dict[str, Tuple[Dict, str, Set[str]]] = {}
        for s_id in target_states:
            if s_id not in best_up or best_down.get(s_id, float('inf')) == float('inf'):
                continue
            forced: Dict[Tuple[str, Tuple[int, int]], str] = {}
            curr = s_id
            while curr in best_in_edge:
                p_id, t_tuple = best_in_edge[curr]
                forced[(p_id, t_tuple)] = curr
                curr = p_id
            if curr != "S0":
                continue
            best_states, lineage_str = _reconstruct_with_forced(forced)
            flat_hist = self._flatten_history(best_states, nodes)
            results[s_id] = (flat_hist, lineage_str, best_states)

        return results

    def get_multiverse_history(self, target_state_id: Optional[str] = None, start_node: str = "S0", max_depth: Optional[int] = None) -> Tuple[Dict[Tuple[int, int], Dict], str]:

        self.tracker.build_virtual_graph(self.history)
        all_universes, memo = self.compute_all_universes(start_node=start_node, max_depth=max_depth)
        
        valid_universes = all_universes
        if target_state_id:
            valid_universes = [u for u in all_universes if target_state_id in u[1]]
            
        if not valid_universes:
            self.logger.log(f"No valid universes found (Target: {target_state_id})", 'w')
            self.best_states = set()
            return {}, ""
            
        # Unpack the new 3-tuple
        root_score, best_universe_states, lineage_str = valid_universes[0]
        self.best_states = set(best_universe_states)

        nodes = self.tracker.state['nodes']
        flat_hist = self._flatten_history(best_universe_states, nodes)

        if self.is_beam:
            self.logger.log("-" * 125, 'i')
            self.logger.log("BEAM / UNIVERSE EVALUATION:", 'i')
            self.logger.log(f"Evaluated {len(valid_universes)} universe(s); best cumulative delta: {root_score}", 'i')
            self.logger.log(f"Selected Lineage: {lineage_str}", 'd')

            greedy_paths = []
            for opt_state in best_universe_states:
                greedy_suffix = self._get_greedy_universe(start_node=opt_state, max_depth=max_depth)
                prefix = set()
                curr = opt_state
                while curr:
                    prefix.add(curr)
                    curr = nodes[curr]['parent']
                greedy_paths.append(prefix | greedy_suffix)

            debug_file = self.out_dir / "best_history.json"
            try:
                import json
                with open(debug_file, 'w') as f:
                    json.dump({str(k): v for k, v in flat_hist.items()}, f, indent=4)
            except Exception as e:
                self.logger.log(f"Failed to save Universe History: {e}", 'w')

            self.plot_multiverse_evolution(best_universe_states, greedy_paths, memo)
            self.plot_multiverse_rankings(all_universes, best_universe_states, greedy_paths)
        else:
            # Beam search is off (single linear search path): skip beam-only artifacts
            # (best_history.json, multiverse_*.png) and log a concise path summary.
            self.logger.log(f"Cumulative parsimony delta across accepted events: {root_score}", 'i')

        return flat_hist, lineage_str

    def plot_multiverse_evolution(self, best_universe_states: Set[str], greedy_paths: List[Set[str]], memo: Dict[str, float], show_copies: bool = False):
        """
        Plots the multiverse search graph using a hierarchical, crossing-free layout with color-coded nodes and edges.
        Displayed scores represent the optimal cumulative downstream parsimony (from the leaves up to that node), rather than isolated root-to-leaf
        path totals. As a result, only the states comprising the globally optimal universe will display all constituent scores of that universe.
        """
        try:
            import networkx as nx
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            
            nodes = self.tracker.state['nodes']
            G = nx.DiGraph()
            labels, node_colors = {}, []
            switch = self.switch
            
            # Helper to definitively identify branch intention based on active mode
            def get_branch_type(task_tuple) -> str:
                i, j = task_tuple
                if i < switch:
                    # Full mode regime
                    return 'nested' if j > 0 else 'standard'
                else:
                    # Split mode regime
                    return 'inner' if j % 2 == 1 else 'outer'

            # Build the graph and assign edge colors dynamically
            for n_id, n_data in nodes.items():
                if not show_copies and n_data.get('is_copy'): continue
                
                G.add_node(n_id)
                parent = n_data['parent']
                if parent:
                    if not show_copies and nodes[parent].get('is_copy'): continue
                    
                    task = self._parse_task(n_data['task'])
                    b_type = get_branch_type(task)
                    
                    if b_type == 'inner': e_color = 'dodgerblue'
                    elif b_type == 'outer': e_color = 'saddlebrown'
                    elif b_type == 'nested': e_color = 'dimgray'
                    else: e_color = 'gray'
                        
                    G.add_edge(parent, n_id, color=e_color)
                    
            # Determine Topological Depth (Y-axis)
            depths = {}
            def get_depth(node):
                if node not in depths:
                    parent = nodes[node]['parent']
                    # Safer parent check since we might have hidden the parent
                    if parent and parent in G.nodes():
                        depths[node] = get_depth(parent) + 1
                    else:
                        depths[node] = 0
                return depths[node]
                
            for n_id in G.nodes(): get_depth(n_id)

            # Determine Horizontal Position (X-axis) via DFS
            x_positions = {}
            leaf_counter = 0

            def assign_x(node):
                nonlocal leaf_counter
                children = list(G.successors(node))
                
                # Sort numerically (e.g., S1 before S2) for predictable left-to-right ordering
                children.sort(key=lambda x: int(x.replace('S', '')) if x.startswith('S') and x[1:].isdigit() else x)
                
                if not children:
                    x_positions[node] = leaf_counter
                    leaf_counter += 1
                else:
                    for child in children:
                        assign_x(child)
                    x_positions[node] = sum(x_positions[c] for c in children) / len(children)

            roots = [n for n, d in G.in_degree() if d == 0]
            if roots:
                assign_x(roots[0])
            else:
                for n in G.nodes():
                    if n not in x_positions: assign_x(n)

            pos = {node: (x_positions[node] * 2, -depths[node]) for node in G.nodes()}
            
            # Build visuals
            greedy_universe_states = set().union(*greedy_paths) if greedy_paths else set()
            for n_id in G.nodes():

                score = memo.get(n_id, None)
                if score is not None:
                    score_str = f"{score:.0f}"
                else:
                    # Differentiate between actual parsimony failures and blocked searches
                    passed = True
                    p_id = nodes[n_id]['parent']
                    if p_id:
                        task = self._parse_task(nodes[n_id]['task'])
                        ev = self._get_hist_node(task, p_id, n_id)
                        passed = ev.get('passed', True)
                    score_str = "0" if not passed else "BLOCK"

                labels[n_id] = f"{n_id}\n({score_str})"

                if getattr(self.tracker, 'symlink_anchors', None) and n_id in self.tracker.symlink_anchors:
                    node_colors.append('orange') # It's a symlink anchor
                elif n_id in best_universe_states:
                    node_colors.append('lightgreen')
                elif n_id in greedy_universe_states: 
                    node_colors.append('lightcoral')
                else:
                    node_colors.append('lightgrey')

            edge_colors = [G[u][v]['color'] for u, v in G.edges()]
                    
            plt.figure(figsize=(16, 10))
            nx.draw(G, pos, with_labels=True, labels=labels, node_color=node_colors, 
                    node_size=2400, font_size=8, font_weight="bold", 
                    edge_color=edge_colors, width=1.5, arrows=True)
            
            legend_elements = [
                Line2D([0], [0], color='w', marker='o', markerfacecolor='lightgreen', markersize=12, label='Optimal Universe'),
                Line2D([0], [0], color='w', marker='o', markerfacecolor='orange', markersize=12, label='Deduplication Nodes'),
                Line2D([0], [0], color='w', marker='o', markerfacecolor='lightcoral', markersize=12, label='Greedy Path Divergence'),
                Line2D([0], [0], color='gray', lw=2, label='Sequential'),
                Line2D([0], [0], color='saddlebrown', lw=2, label='Outer Split'),
                Line2D([0], [0], color='dodgerblue', lw=2, label='Inner Split')
            ]
            plt.legend(handles=legend_elements, loc='upper left', fontsize=10, 
                       title="Branch Types", title_fontsize='11', framealpha=0.9)
            
            plt.title("Multiverse Evolution:\nHierarchical Layout of All Search Paths", fontsize=14)
            out_file = self.out_dir / "multiverse_evolution.png"
            plt.savefig(out_file, dpi=600, bbox_inches='tight')
            plt.close()
            self.logger.log(f"Saved Multiverse Evolution plot to {out_file}", 'd')
            
        except ImportError:
            self.logger.log("NetworkX or Matplotlib not installed. Skipping multiverse evolution plot.", 'w')

    def plot_multiverse_rankings(self, all_universes: List[Tuple[float, Set[str], str]], best_universe_states: Set[str], greedy_paths: List[Set[str]]):
        """
        Plots a comparison ranking of all complete root-to-leaf universes evaluated.
        Scores are the absolute total parsimony savings (lower is better): each bar is an entire universe.
        Colors are green for the optimal universe, red for any universe that shares nodes with any of the greedy paths, and blue for others.
        """
        try:
            import matplotlib.pyplot as plt
            
            valid_universes = [u for u in all_universes if u[0] != float('inf')]
            len_universes = len(valid_universes)
            if not valid_universes or len_universes < 2: return
            if len_universes > 30:
                self.logger.log(f"Too many universes to plot ({len_universes}). Top 30 will be shown.", 'i')
                valid_universes = valid_universes[:30]
            
            u_labels = []
            s_vals = []
            colors = []
            
            for rank, (score, combined_nodes, lineage_str) in enumerate(valid_universes):
                # Truncate string if it gets too long for plotting
                if len(lineage_str) > 14:
                    label = lineage_str[:14] + "..."
                else:
                    label = lineage_str
                    
                label = f"{label} (#{rank+1})"
                u_labels.append(label)
                s_vals.append(score)

                # Highlight logic (Winner takes priority)
                is_winner = combined_nodes == best_universe_states
                is_greedy = any(combined_nodes.issubset(g_path) for g_path in greedy_paths)
                
                if is_winner:
                    colors.append('lightgreen')
                elif is_greedy:
                    colors.append('lightcoral')
                else:
                    colors.append('skyblue')

            fig_width = max(12, len(u_labels) * 0.35)
            plt.figure(figsize=(fig_width, 7))
            
            bars = plt.bar(u_labels, s_vals, color=colors)
            
            plt.ylabel("Total Score-Loss [Lower is better]")
            plt.xlabel("Universe Trajectory")
            plt.title(f"All Complete Universes Ranked by Score Improvement (Top {len(valid_universes)})")
            
            plt.xticks(rotation=45, ha='right', fontsize=8)
            
            if len(bars) <= 60:
                for bar in bars:
                    plt.text(bar.get_x() + bar.get_width()/2.0, bar.get_height(), 
                             f'{bar.get_height():.1f}', va='bottom', ha='center', 
                             fontsize=8, rotation=90)
                
            plt.tight_layout()
            out_file = self.out_dir / "multiverse_rankings.png"
            plt.savefig(out_file, dpi=600)
            plt.close()
            self.logger.log(f"Saved Multiverse Ranking plot to {out_file}", 'd')
            
        except ImportError:
            self.logger.log("Matplotlib not installed. Skipping multiverse scores plot.", 'w')

class FlowManager:
    def __init__(self, ctx: GlobalContext, mode: str, logger: GranLogger, is_beam: bool = True):
        self.ctx = ctx
        self.mode = mode
        self.is_beam = is_beam
        self.sample = self.set_sampling_func(ctx.sample)
        self.logger = logger
        self.tracker = BeamTracker(self.ctx.beam_file, fresh=not self.ctx.history, persist=is_beam)
        self.navigator = PathNavigator(self.tracker, self.ctx.history, self.ctx.root_dir, self._infer_switch(), self.logger, is_beam=is_beam)
        self.best_history = None
        # Serial regime: the relabelled species tree at the END of each state's chain
        # (after its event and any nested fixes). "S0" is the input species tree. These are
        # the final trees of universes that end in the serial regime.
        self.serial_trees: Dict[str, SmrtTree] = {}
        # Blocked serial states whose rectify fixes were never placed (tree incomplete).
        self.incomplete_states: Set[str] = set()
        # Serial regime: per-gene-tree weighted cost of the event that created each state,
        # read by its child task's relabelling check (check_serial_invariant).
        self.event_costs: Dict[str, Dict[int, float]] = {}
        # Depth at which the split regime starts when it follows the recovery of a MUL-tree
        # input (Engine.run_recovered); None: from the mode and --mixed switch as usual.
        self.switch_override: Optional[int] = None
        # Gene trees kept by the root task (see save_events)
        self.root_gene_ids: Optional[Set[int]] = None
       
    # --- Init Methods ---

    def set_sampling_func(self, n: int) -> callable:
        if self.ctx.debug:
            if self.ctx.seed:
                def _random_spacing(iterable, n):
                    """Returns n random values from iterable using fixed seed."""
                    idxs = sorted(random.sample(range(len(iterable)), min(n, len(iterable))))
                    return [iterable[i] for i in idxs]
                return partial(_random_spacing, n=n)
            else:
                def _equal_spacing(iterable, n):
                    """Returns n evenly spaced values from iterable."""
                    length = len(iterable)
                    if n >= length:
                        return list(iterable)
                    step = length / n
                    return [iterable[int(i * step)] for i in range(n)]
                return partial(_equal_spacing, n=n)
        def _noop(iterable):
            return []
        return _noop

    # --- Overlapping Methods for Full and Split Modes ---

    def _get_nonin_rank(self, res: TaskResult) -> int:
        """Returns the index of the best non-input MulTree."""
        # If input is best (idx 0), return idx of the second-best tree (rank 1)
        # Else, return idx of the best tree (rank 0)
        nonin_rank = 1 if res.mt_idx() == 0 else 0
        if nonin_rank not in res.mul_trees:
            nonin_rank = None
        return nonin_rank
    
    def save_events(self, i: int, j: int,
                     res: TaskResult,
                     search_state_id: str,
                     transform: Optional[Callable] = None,
                     force_pass: bool = False) -> List[Tuple[int, MulTree, str, Optional[Any], float]]:
        """
        Records the task's input score and every SELECTED non-input MT as a child state
        of `search_state_id`. Returns the passed ones as
        (mt_idx, MulTree, new_state_id, transform_result, score).
        force_pass: nested fixes (rectify) are placed regardless of the cutoff.
        """
        if search_state_id == "S0" and (i, j) == (0, 0):
            # The gene trees of the whole run (the cap acts at the root): the exact
            # re-scoring of universes reconciles exactly these (grandma.rescore).
            self.root_gene_ids = set(res.gene_trees)

        self.ctx.history[(i, j)][search_state_id]["In"] = {
            'num_gts': len(res.gene_trees),
            'sp_tree': res.mul_trees[0].mt.to_str(internals=True) if 0 in res.mul_trees else "NA",
            'score': res.input_score
        }

        passed_events = []
        
        # Kept scores are in res.passed_events
        kept_idxs = [idx for idx in res.passed_events.keys() if idx != 0]
        kept_scores = [(idx, score) for idx, score in res.sorted_scores if idx in kept_idxs]

        if not kept_scores or search_state_id is None:
            self.ctx.history.save()
            return []

        for nonin_idx, nonin_score in kept_scores:
            nonin_mt = res.mul_trees[nonin_idx]
            passed = True if force_pass else res.passed_events[nonin_idx]

            h_nodes = [nonin_mt.h1_node] + nonin_mt.hx_nodes
            transform_result = transform(nonin_mt, i, j) if transform else None
            sister_nodes = [nonin_mt.mt.get_sis(n) for n in h_nodes]
            new_state_id = self.tracker.spawn_child(search_state_id, f"{i}.{j}", nonin_idx, save=False)

            self.ctx.history[(i, j)][search_state_id][new_state_id] = {
                'mt_idx': nonin_idx,
                'mt_tree': nonin_mt.mt.to_str(internals=True),
                'h_name': nonin_mt.h1_node.name,
                'h_locs': [n.name if n is not None else 'None' for n in sister_nodes],
                'h_leaves': nonin_mt.h1_node.get_leaf_names(),
                'score': nonin_score,
                'passed': passed,
            }

            if passed:
                passed_events.append((nonin_idx, nonin_mt, new_state_id, transform_result, nonin_score))

        self.tracker.save()
        self.ctx.history.save()
        return passed_events
        
    # --- Handlers for the Full mode ---

    def _relabel_species_tree(self, best_mt: MulTree, i: int, j: int) -> Dict[str, Set[str]]:
        """
        Renames the best MulTree's hybrid lineages for the next iteration.
        Format: |{i}.{j~copy_idx} (e.g., Species|1.0, <Internal|1.1>)
        best_mt is modified in place!
        
        Returns: 
            suffix_name_map: A mapping from suffix to the set of original names that were suffixed.
        """
        step = "Relabeling top non-input species tree"
        self.logger.report_step(step, "In progress...")

        mt_wrapper = best_mt.mt

        suffix_name_map = best_mt.rename_marked_nodes(i, j)
        
        self._debug_tree("Renamed MT:", mt_wrapper.ete_tree, other_attr=['H', 'pure'])

        self.logger.report_step(step, "Success")
        return suffix_name_map # suffix -> set of original names (for syncing GTs)

    def _relabel_gene_trees(self, res: TaskResult, best_mt_idx: int, suffix_name_map: Dict[str, Set[str]], copy_gts: bool) -> Dict[int, SmrtTree]:
        """
        Renames Gene Trees to match the Species Tree renaming logic.
        Uses the mapping generated by _rename_best_mt.
        Returns gt dict, but - GTs are modified in place!
        """
        step = "Relabeling gene trees"
        self.logger.report_step(step, "In progress...")

        if copy_gts: gts = {k: v.copy() for k, v in res.gene_trees.items()}
        else: gts = res.gene_trees

        min_maps = res.kept_mul_maps[best_mt_idx]
        
        debug_sample = self.sample(list(min_maps.keys()))

        for g_idx, map_obj in min_maps.items():
            gt_ete = gts[g_idx].ete_tree

            if g_idx in debug_sample:
                self._debug_tree(f"Original GT {g_idx}:", gt_ete)

            gts[g_idx].rename_leaves_from_mapping(map_obj, suffix_name_map)

            if g_idx in debug_sample:
                self._debug_tree(f"Renamed GT {g_idx}:", gt_ete, other_attr=['H', 'pure'])
        
        self.logger.report_step(step, "Success")
        return gts

    def find_missing_targets(self, multree: MulTree) -> Set[str]:
        """
        Rectify / strict_rectify: the copies of H1 that a single-target event leaves
        missing, returned as the names of the nodes they must be grafted above.

        The reference is nesting 'model', which builds the same event as ONE MUL-tree:
        H1 grafted above EVERY copy of the target lineage, i.e. every node sharing the
        target's pure name (MulTreeManager._compile_h2_targets -> SmrtTree.get_targets).
        A rectify event grafts H1 above one of those copies, t (the sister of the new H1
        copy), so the missing targets are exactly the other copies of t's lineage:

            { v : pure(v) == pure(t), v != t, and v's sister is not already an H1 copy }

        (a copy whose sister already carries H1's pure name has H1 beside it; grafting
        there again is the redundant MT the builder filters out). Nothing else is implied
        by this event: other copies of H1's species, and the copies of H1's ORIGINAL
        sister, belong to other lineages (earlier, independent events).

        strict_rectify additionally requires t's lineage to be internal to a duplicated
        clade (its parent lineage has as many copies as it does). When t is the root of a
        duplicated lineage, its MUL-tree branch is that lineage's parental edge, and strict
        mode reads the event as attaching to that one parent only: no fixes.
        """
        if self.ctx.nesting not in {"rectify", "strict_rectify"} or not multree.hx_nodes:
            return set()

        mt = multree.mt
        get_sis = mt.get_sis
        h1_pure = multree.h1_node.pure
        t = get_sis(multree.hx_nodes[0])            # the copy of the target lineage the event used
        if t is None:
            return set()
        copies = mt.get_targets(t)

        missing = []
        for v in copies:
            if v is t:
                continue
            sis = get_sis(v)
            if sis is not None and sis.pure == h1_pure:
                continue                             # already has H1 beside it
            missing.append(v)

        if missing and self.ctx.nesting == "strict_rectify":
            # t's own parent is the new <P> node, so test the lineage on another copy
            up = missing[0].up
            parental_count = len(mt.get_targets(up)) if up is not None else 0
            if parental_count != len(copies):
                self.logger.log(f"Nested Fix: target lineage '{t.pure}' is the root of a duplicated lineage "
                                f"(external); strict_rectify places no extra copies.", 'd')
                missing = []

        self.logger.log(f"Nested Fix: event target '{t.name}' has {len(copies)} copies; missing H1 copies at "
                        f"{[v.name for v in missing]}.", 'd')
        return {v.name for v in missing}

    ### Old logic:
    # Works, but I found an easier way to check this, and earlier - during target search.
    # Thus it is currently unused.
    def _check_internality(self, t: Tree, node: TreeNode) -> bool:
        """
        Loads all the events from history that contain this node in their H1.
        Out of these events, finds the smallest one (most recent) and checks if the node is the root of the H1 subtree in that event.
        [A single species lineage is root by default]
        """
        containing_events = []
        # FIX 1: We must include the node itself in the check set.
        # If 'node' IS the H1 root, it must match 'h_node'. 
        # iter_ancestors() only gives strict parents.
        lineage_names = {p.name for p in node.iter_ancestors()}
        lineage_names.add(node.name)

        for event_data in self.ctx.history.values():
            locs = event_data.get('h_locs', [])
            for loc in locs:
                # FIX 2: Safety check. History might contain old names not in 't'
                loc_node = t.get_node(loc)
                if not loc_node: 
                    continue
                
                sisters = loc_node.get_sisters()
                if not sisters: 
                    continue

                h_node = sisters[0] # The H1 root is the sister of the graft location
                
                # Check if this H1 root is the node itself or one of its ancestors
                if h_node and h_node.name in lineage_names:
                    # Found a containing event
                    containing_events.append((h_node, len(h_node)))
                    # Optimization: No need to check other locs for the same event
                    break 

        if not containing_events:
            return False

        # FIX 3: Logic Confirmation
        # We find the "smallest" H1 (fewest leaves). In nested scenarios, 
        # the smaller H1 is the more recent nested event inside a larger older H1.
        smallest_event_root, _ = min(containing_events, key=lambda x: x[1])
        
        # Return True only if this node IS the root of that most recent event
        return smallest_event_root.name == node.name

    def relabel_problem(
            self, i: int, res: TaskResult, event: Any,
            iter_out: Path,
            iter_logger: GranLogger,
            j: int = 0,
            targets: Optional[List[str]] = None,
            copy_gts: bool = False
        ) -> Tuple[MulTree, Dict[int, SmrtTree], List[str]]:
        """
        Ends one serial event (j = 0) or nested fix (j > 0) by renaming the event's MT and
        the gene trees, which locks the event's allele map for the next depth.
        Returns (relabelled MulTree, relabelled gene trees, missing-copy targets).

        Targets (rectify / strict_rectify) are detected only after the event itself
        (j == 0). A fix renames nothing but the copy it grafts and that copy's new <P>
        node, so the names of the remaining targets - existing nodes - stay valid across
        the whole chain of fixes and are returned unchanged for j > 0.
        """
        backup_logger = self.logger
        self.logger = iter_logger
        try:
            mt_idx, select_mt, _, _, _ = event

            suffix_name_map = self._relabel_species_tree(select_mt, i, j)

            # Rename Trees for Next Iteration
            next_gts = self._relabel_gene_trees(res, mt_idx, suffix_name_map, copy_gts)

            # Recovery grafts (a MUL-tree input) place exactly the input's copies: no fixes.
            if self.ctx.nesting in {"rectify", "strict_rectify"} and not res.guided:
                step = "Checking for nested events"
                if j == 0:
                    self.logger.report_step(step, "In progress...")
                    # Sorted for a deterministic order (testing/debugging)
                    targets = sorted(self.find_missing_targets(select_mt))
                    self.logger.report_step(step, f"Success: found {len(targets)} targets to fix"
                                            if targets else "Success: no targets detected")
                else:
                    targets = list(targets or [])
            else:
                targets = []

            step = "Writing handoff files"
            self.logger.report_step(step, "In progress...")

            # Write handoff files for resume support
            CommonOps.export_tree_files(iter_out.parent, select_mt.mt.ete_tree, [gt.ete_tree for gt in next_gts.values()])

            if self.ctx.nesting in {"rectify", "strict_rectify"} and j < len(targets):
                success_msg = f"ready for task {i}.{j+1}"
            else:
                success_msg = f"ready for task {i+1}"
            self.logger.report_step(step, f"Success: {success_msg}")
        finally:
            self.logger = backup_logger

        return select_mt, next_gts, targets

    def relabel_blocked(self, i: int, event: Any, guided: bool = False) -> None:
        """
        A passed event whose state the beam filters blocked is never expanded, but its
        universe still competes in the final selection, so it needs a final tree. Renaming
        the species tree costs nothing (no gene-tree copy). Under rectify the nested fixes
        such an event would need are not placed: the state is marked incomplete.
        """
        mt_idx, select_mt, state_id, _, _ = event
        if self.ctx.nesting in {"rectify", "strict_rectify"} and not guided and self.find_missing_targets(select_mt):
            self.incomplete_states.add(state_id)
        with self.logger.silenced(True):
            self._relabel_species_tree(select_mt, i, 0)
        self.serial_trees[state_id] = select_mt.mt

    # --- Shared batch assimilation (serial and split regimes) ---

    def is_blocked(self, state_id: str) -> bool:
        return self.tracker.is_node_blocked(state_id, self.ctx.history)

    # Scores are stored rounded to 3 decimals (reconcile): fractional weights (harmonic
    # quota) differ from the exact sum of map costs by up to 5e-4.
    _SCORE_TOL = 1e-3

    @staticmethod
    def gt_costs(res: TaskResult, mt_idx: int, tcf: TaskConfig) -> Dict[int, float]:
        """Weighted cost of each gene tree under the locked map of MUL-tree mt_idx."""
        dup_cost, loss_cost = tcf.weights
        harmonic = tcf.quota_gts == 'harmonic'
        return {g: (dup_cost * m.n_dups + loss_cost * m.n_losses) * (res.gene_trees[g].Q if harmonic else 1.0)
                for g, m in res.kept_mul_maps[mt_idx].items()}

    def _check_map_scores(self, task_id, res: TaskResult, tcf: TaskConfig) -> Dict[int, Dict[int, float]]:
        """Each selected MT's score must equal the sum of its locked maps' costs."""
        costs = {}
        scores = dict(res.sorted_scores)
        for idx in res.passed_events:
            if idx not in res.kept_mul_maps or idx not in scores:
                continue
            c = costs[idx] = self.gt_costs(res, idx, tcf)
            total = sum(c.values())
            if set(c) != set(res.gene_trees) or abs(total - scores[idx]) > self._SCORE_TOL * max(1.0, abs(total)):
                self.logger.log(f"Task {task_id[0]}.{task_id[1]}: MT {idx} scores {scores[idx]}, but its locked maps "
                                f"cost {total} over {len(c)} of {len(res.gene_trees)} gene trees.", 'w')
        return costs

    def chain_improves(self, res: TaskResult, final_score: float, final_gts: Set[int],
                       tcf: TaskConfig) -> bool:
        """
        Rectify: does an event together with all its nested fixes still improve on the
        input of the depth it was found at? `res` is that depth's task result, and
        (final_score, final_gts) the score of the last fix and the gene trees it scored.

        The comparison is like for like: the input's cost is summed, from its locked
        maps, over exactly the gene trees the last fix kept (a fix task can drop trees
        through the cap). The cutoff's offset applies as usual ('abs' or 'rel'); with a
        valley reference the depth's input still serves as the reference, and 'none'
        accepts every chain. Accepting only improving chains makes the inputs strictly
        decrease along every universe, which is what guarantees termination.
        """
        ref_type, diff_func, offset = tcf.cutoff
        if ref_type == 'none':
            return True
        base = float(res.input_score)
        if 0 in res.kept_mul_maps:
            in_costs = self.gt_costs(res, 0, tcf)
            if final_gts <= set(in_costs):
                base = round(sum(in_costs[g] for g in final_gts), 3)
        threshold = offset * base if diff_func == 'rel' else offset
        ok = threshold < base - final_score
        self.logger.log(f"Rectify chain check: event and fixes score {final_score} on {len(final_gts)} gene "
                        f"trees; this depth's input scores {base} on them -> "
                        f"{'accepted' if ok else 'rejected'}.", 'd' if ok else 'i')
        return ok

    def reject_chain(self, event_state: str, end_state: str) -> None:
        """
        Marks a Rectify event and every fix chained after it as not passed. The universe
        DP then counts the step as no change (delta 0), the universe ends with this
        depth's input tree, and no task is queued under the chain.
        """
        nodes = self.tracker.state['nodes']
        chain, sid = [], end_state
        while True:
            chain.append(sid)
            if sid == event_state or not nodes[sid].get('parent'):
                break
            sid = nodes[sid]['parent']
        for sid in chain:
            node = nodes[sid]
            task = self.navigator._parse_task(node['task'])
            entry = self.ctx.history[task][node['parent']][sid]
            # A deliberate, recorded reversal of the 'passed' flag. History entries are
            # ProtectedDicts, which refuse ACCIDENTAL overwrites, hence the explicit call.
            dict.__setitem__(entry, 'passed', False)
            entry['rejected'] = "rectify chain does not improve on its depth's input"
        self.ctx.history.save()
        self.logger.log(f"Rectify: event {event_state} with {len(chain) - 1} nested fix(es) does not improve "
                        f"on its depth's input; the chain is rejected and this universe stops here.", 'i')

    def check_serial_invariant(self, rec: BatchRecord) -> None:
        """
        Prop. 5.1, checked on every serial task. Relabelling is score-preserving gene tree
        by gene tree: each relabelled gene tree costs, on the relabelled species tree, exactly
        what it cost under the event's locked map. So a task's input score must equal the
        producing event's per-gene-tree costs summed over the gene trees THIS task kept.
        Any gap between the event's score and this input is then fully attributed to the
        gene trees filtered out in between (the unit cap re-applied on more specific labels).
        """
        state_id, res = rec.state_id, rec.res
        if res is None or state_id == "S0":
            return
        costs = self.event_costs.pop(state_id, None)
        if costs is None:
            return
        tid = f"{rec.task_id[0]}.{rec.task_id[1]}"
        kept = set(res.gene_trees)
        unknown = kept - set(costs)
        if unknown:
            self.logger.log(f"Relabelling check for task {tid} under {state_id}: {len(unknown)} gene trees "
                            f"have no cost under the producing event (ids changed?).", 'w')
            return
        expected = sum(costs[g] for g in kept)
        dropped = set(costs) - kept
        tol = self._SCORE_TOL * max(1.0, abs(expected))
        if abs(expected - float(res.input_score)) > tol:
            self.logger.log(f"Relabelling was not score-preserving: task {tid} under {state_id} scores its "
                            f"input {res.input_score}, but the producing event costs {expected} on the "
                            f"same {len(kept)} gene trees.", 'w')
        elif dropped:
            self.logger.log(f"Input of task {tid} under {state_id}: {res.input_score} = event score "
                            f"{sum(costs.values()):g} - {sum(costs[g] for g in dropped):g} from {len(dropped)} "
                            f"gene tree(s) no longer kept; relabelling check passed.", 'i')
        else:
            self.logger.log(f"Relabelling check passed for task {tid} under {state_id} "
                            f"(input score {res.input_score}).", 'd')

    def assimilate_batch(self, batch_results: list, depth: int, max_select: int,
                         force_pass: bool = False, apply_filters: bool = True,
                         check_serial: Optional[TaskConfig] = None) -> List[BatchRecord]:
        """
        Assimilates a complete batch of worker results: saves every task's events, applies
        the Lookahead and Breadth filters ONCE over the whole batch, and brings each task's
        log into the main log. Returns one BatchRecord per task, in a deterministic order
        (search state, then task id). Events are returned whether or not they were blocked;
        callers test is_blocked().
        check_serial: the run config (serial regime only). Checks every selected MT's score
        against its locked maps, records each passed event's per-gene-tree costs, and checks
        each task's input against the costs of the event that produced it.
        """
        def sort_key(item):
            task_id, _, _, _, search_state_id = item
            # Primary: parse "S42" to 42 so S2 sorts before S10; secondary: the task id
            return (int(search_state_id.replace('S', '')), task_id)

        batch_results = sorted(batch_results, key=sort_key)
        saved = []
        current_active_states = []
        created: Dict[str, Dict[int, float]] = {}

        # Save Events
        for task_id, res, _, log_inheritance, state_id in batch_results:
            iter_out = self.ctx.get_task_dir(task_id, state_id, is_beam=max_select != 1)
            if not res:
                saved.append((task_id, state_id, None, iter_out, log_inheritance, [], None))
                continue
            if state_id == "S0" and 0 in res.mul_trees:
                self.serial_trees.setdefault("S0", res.mul_trees[0].mt)
            min_mt_repr = res.repr_min_mt          # before any relabelling touches the MTs
            passed_events = self.save_events(task_id[0], task_id[1], res, state_id, force_pass=force_pass)
            current_active_states.extend(ev[2] for ev in passed_events)
            if check_serial is not None:
                costs = self._check_map_scores(task_id, res, check_serial)
                created.update({ev[2]: costs[ev[0]] for ev in passed_events if ev[0] in costs})
            saved.append((task_id, state_id, res, iter_out, log_inheritance, passed_events, min_mt_repr))

        # Global Filtration (Lookahead & Breadth)
        if apply_filters:
            self.apply_universe_filters(depth, current_active_states)

        records = []
        for task_id, state_id, res, iter_out, log_inheritance, events, min_mt_repr in saved:
            # Assimilate the worker's log into the main logger
            self.logger.assimilate(log_inheritance.log_file, warnings=log_inheritance.warnings)
            iter_logger = GranLogger(None, self.ctx.verbosity, self.ctx.debug, parent_logger=self.logger,
                                     inheritance=log_inheritance)
            rec = BatchRecord(task_id, state_id, res, iter_out, iter_logger, events, min_mt_repr)
            if check_serial is not None:
                self.check_serial_invariant(rec)
            records.append(rec)
        if check_serial is not None:
            # A main batch consumes every cost recorded at the previous depth (fixes included);
            # what it did not consume belongs to states that never got a task (blocked).
            self.event_costs = created if apply_filters else {**self.event_costs, **created}
        return records

    # --- Handlers for the Split mode ---
    
    def _partition_gene_trees(self,
                              res: TaskResult, best_mt_idx: int,
                              select_mt: MulTree, copy_gts: bool) -> Tuple[Dict[int, SmrtTree], Dict[int, SmrtTree], Dict[int, List[int]]]:
        """Splits GTs into backbone (Outer) and hybrid clades (Inner)."""
        step = "Partitioning gene trees"
        self.logger.report_step(step, "In progress...")

        if copy_gts: gts = {k: v.copy() for k, v in res.gene_trees.items()}
        else: gts = res.gene_trees

        min_maps = res.kept_mul_maps[best_mt_idx]
        h_copy_map = select_mt.build_h_copy_map() # mt_node -> copy_idx (0 for H1, 1 for H2, etc.)

        outer_gts, inner_gts = {}, {}
        gt_split_dict = defaultdict(list)
        outie_below, innie_below, innie_counter = 0, 0, 0 # Below min leaf count

        debug_sample = self.sample(list(gts.keys()))

        for g_idx, gt_wrapper in gts.items():
            maps = min_maps.get(g_idx)
            if not maps: continue
            source_gt = gt_wrapper.ete_tree

            if g_idx in debug_sample:
                self._debug_tree(f"Pre-split GT {g_idx}:", source_gt)
                self.logger.log(f"Map for GT {g_idx}: {maps.cor}", 'd')

            # --- Map inner/outer leaves by homoeologous copy ---
            gt_leaf_to_copy_idx = {} # Inner leaves: gt_leaf -> copy_idx (0 for H1, 1 for H2, etc.)

            for mt_node, gt_nodes in maps.rev.items():
                if mt_node in h_copy_map:
                    copy_idx = h_copy_map[mt_node]
                    # Flatten the mapping so every GT leaf knows its exact state
                    for gt_n in gt_nodes:
                        gt_leaf_to_copy_idx[gt_n] = copy_idx
            
            # --- Bottom-up purity caching ---
            node_copy_state = {}
            for node in source_gt.traverse("postorder"):
                if node.is_leaf():
                    node_copy_state[node] = gt_leaf_to_copy_idx.get(node.name)
                else:
                    child_states = [node_copy_state[c] for c in node.children]
                    # Internal node is pure ONLY if ALL children map to the EXACT SAME copy
                    if child_states and all(s is not None for s in child_states) and len(set(child_states)) == 1:
                        node_copy_state[node] = child_states[0]
                    else:
                        node_copy_state[node] = None

            # --- Top-down extraction: manual stack allows 'skipping' subtrees ---
            stack = [source_gt]
            h_lineages = []
            while stack:
                node = stack.pop()
                # If copy_idx is an integer (0, 1, 2...), this node is pure for that specific copy
                if node_copy_state.get(node) is not None:
                    if len(node) < self.ctx.min_gt_lvs:
                        innie_below += 1
                    # SUCCESS: We found the largest pure clade for this homoeolog
                    # Nodes are guaranteed to have at least one leaf, and no overlaps
                    # Do NOT add children to the stack; this skips the entire subtree
                    # No need to copy() - pure nodes' children aren't added to stack, so no unsafe nested detach()s
                    h_lineages.append(node.name)
                else:
                    # Node is mixed (e.g., contains H1 and H2, or outer leaves), so we must check its children
                    stack.extend(node.children)

            is_outer, _, extracts = gt_wrapper.trim_lineages(h_lineages, retain=True)

            # --- Outer GTs ---
            if is_outer:
                if len(gt_wrapper) < self.ctx.min_gt_lvs:
                    outie_below += 1
                outer_gts[g_idx] = gt_wrapper
                if g_idx in debug_sample:
                    self._debug_tree(f"Pruned Outer GT {g_idx}:", gt_wrapper.ete_tree)
            else:
                outie_below += 1 # No leaves retained in outer GT since it's empty
                if g_idx in debug_sample:
                    self.logger.log(f"Outer GT {g_idx} is empty after trimming ", 'd')

            # --- Inner GTs ---
            for extracted_gt in extracts:
                inner_gts[innie_counter] = extracted_gt

                if g_idx in debug_sample:
                    self._debug_tree(f"Extracted Inner as Lineage {innie_counter}:", extracted_gt.ete_tree)

                gt_split_dict[g_idx].append(innie_counter)
                innie_counter += 1

        # Apply global cutoff
        # If all GTs of a given subproblem are below the minimum leaf cutoff, we discard them.
        # Previously, we discarded individual GTs based on this, but it biases the reconciliation score because changes to signal balance.
        if innie_below >= len(inner_gts): inner_gts = {}
        if outie_below >= len(outer_gts): outer_gts = {}

        self.logger.report_step(step, f"Success: got {len(outer_gts)} out. & {len(inner_gts)} in. gts")
        return inner_gts, outer_gts, gt_split_dict

    def _partition_species_tree(self, select_mt: MulTree) -> Tuple[SmrtTree, Optional[SmrtTree]]:
        """Safely creates the Inner and Outer Species Trees."""
        step = "Partitioning species tree"
        self.logger.report_step(step, "In progress...")
            
        names_to_trim = [select_mt.h1_node.name] + [n.name for n in select_mt.hx_nodes]
        outer_wrapper, inner_wrapper, _ = select_mt.partition('h1')

        self._debug_tree("Inner Species Tree (Hybrid Clade):", inner_wrapper.ete_tree)

        if outer_wrapper is None:
            self.logger.log(f"Trimming hybrid clades {names_to_trim} from Species Tree resulted in no outer tree.", 'd')
        else:
            self._debug_tree(f"Outer Species Tree (Backbone) after hybrid clades {names_to_trim} trimming:", outer_wrapper.ete_tree)

        self.logger.report_step(step, f"Success: got {len(outer_wrapper) if outer_wrapper else 0} out. & {len(inner_wrapper)} in. st sizes")
        return inner_wrapper, outer_wrapper

    def extract_subproblems(
            self, bin_id: Tuple[int, int], res: TaskResult, events: list,
            iter_out: Path, iter_logger: GranLogger
        ) -> Optional[List[ConcurrTask]]:
        """
        Processes a split worker result using ETE3-safe surgery and O(N) GT extraction.
        1. Inner: Extracts independent 'pure' subtrees for each hybrid lineage.
        2. Outer: Backbone with H1 clade collapsed to a placeholder leaf.
        Returns: List of new sub-tasks or None.
        """
        backup_logger = self.logger
        self.logger = iter_logger

        depth, idx = bin_id
        next_tasks = []
        gt_split_dict_all = {}
        last_mt_idx = events[-1][0]

        # Tracker for Execution Deduplication
        task_signatures = {}

        for mt_idx, branch_mt, new_state_id, _, _ in events:

            copy_gts = (mt_idx != last_mt_idx) # Only deepcopy if this is a new MT to avoid unnecessary copying

            # Partition the Gene Trees into Inner and Outer sets
            inner_gts, outer_gts, gt_split_dict_all[new_state_id] = self._partition_gene_trees(res, mt_idx, branch_mt, copy_gts)

            # Perform topological surgery on the Species Tree
            inner_wrapper, outer_wrapper = self._partition_species_tree(branch_mt)

            step_extract = f"Extracting inferred event subproblems ({new_state_id})"
            self.logger.report_step(step_extract, "In progress...")

            # Define subproblems cleanly: (Label, Wrapper, GTs, Task_Offset)
            subproblems = [
                ("Outer", outer_wrapper, outer_gts, 0),
                ("Inner", inner_wrapper, inner_gts, 1)
            ]

            # Process both Outer and Inner subproblems without redundant code
            for label, wrapper, gts, offset in subproblems:
                if wrapper and len(wrapper) >= self.ctx.min_st_lvs and len(gts) > 0:
                    
                    # Signature: the whole subproblem input - the task (Outer/Inner: a symlink is resolved
                    # within its own task), the species tree with its node names, and the multiset of gene
                    # trees. Taxa + GT count is not enough: two events with the same hybrid clade but
                    # different maps give the same outer taxa and GT count, but different outer gene trees.
                    sig = (offset, wrapper.canon_str(internals=True), tuple(sorted(gt.canon_str() for gt in gts.values())))
                    self.logger.log(f"{label} subproblem signature for {new_state_id}: {hash(sig)}", 'd')

                    task_id = (depth + 1, idx * 2 + offset)
                    
                    if sig in task_signatures:
                        source_state_id = task_signatures[sig]
                        
                        # Create the Virtual Clone in History
                        self.ctx.history[task_id][new_state_id] = {"__symlink__": source_state_id}
                        self.logger.log(f"Optimization: {label} task for {new_state_id} symlinked to identical subproblem {source_state_id}", 'i')
                    else:
                        task_signatures[sig] = new_state_id
                        next_tasks.append((wrapper, gts, task_id, new_state_id))

            self.logger.report_step(step_extract, f"Success: extracted {len(next_tasks)} valid subproblems")

        step_write = "Writing handoff files"
        self.logger.report_step(step_write, "In progress...")

        # Write combined splits
        with open(iter_out.parent / f"gt_splits.json", 'w') as f:
            json.dump(gt_split_dict_all, f, indent=4)

        # Write handoff files for resume support
        task_strs = []
        # Unpack the 4-tuple, ensuring we write to the isolated new_state_id
        for task_st, task_gts, task_id, new_state_id in next_tasks:
            task_str = f"{task_id[0]}.{task_id[1]}"
            task_str_ = f"{new_state_id}->{task_str}"
            task_strs.append(task_str_)
            
            # Isolated directory pathing
            task_out = iter_out.parent / task_str / new_state_id
            task_out.mkdir(parents=True, exist_ok=True)
            CommonOps.export_tree_files(task_out, task_st.ete_tree, [gt.ete_tree for gt in task_gts.values()])

        if task_strs:
            self.logger.report_step(step_write, f"Success: ready for {len(task_strs)} tasks")
            self.logger.log(f"INFO: Tasks generated: {', '.join(task_strs)}", 'i')
        else:
            self.logger.report_step(step_write, "Success")
            self.logger.log("INFO: No tasks generated.", 'i')
            
        self.logger = backup_logger
        return next_tasks

    def process_depth_batch(self, batch_results: list, depth: int, max_select: int) -> List[ConcurrTask]:
        """
        Split regime: assimilates a complete batch (events, Lookahead and Breadth filters,
        logs), then extracts the outer/inner subproblems of every unblocked passed event.
        """
        next_tasks = []
        for rec in self.assimilate_batch(batch_results, depth, max_select):
            if rec.res is None:
                continue
            unblocked_events = [ev for ev in rec.events if not self.is_blocked(ev[2])]
            if unblocked_events:
                extracts = self.extract_subproblems(rec.task_id, rec.res, unblocked_events, rec.iter_out, rec.iter_logger)
                if extracts:
                    next_tasks.extend(extracts)
            rec.iter_logger.end_report(*rec.min_repr)
        return next_tasks

    def apply_universe_filters(self, depth: int, current_active_states: List[str]) -> None:

        if not current_active_states: return

        l_val = self.ctx.lookahead
        b_val = self.ctx.breadth_max

        if l_val <= 0 and b_val <= 0: return

        graph_mutated = False
        blocked_str = lambda lst: f"branches {', '.join(lst)}" if len(lst) <= 5 else f"branch {len(lst)} states"

        # Lookahead Filtration (exact O(|V|+|E|) symlink-aware DP; zero max_combs truncation)
        if l_val > 0 and depth >= l_val:
            best_down, _, _, _, _ = self.navigator.compute_exact_dp(start_node="S0")
            target_prune_depth = depth - l_val if best_down.get("S0", float('inf')) != float('inf') else None

            if target_prune_depth is not None and target_prune_depth >= 0:
                nodes = self.tracker.state['nodes']
                _, rev_sym = self.tracker._index_symlinks(self.ctx.history)
                prune_candidates = defaultdict(list)
                blocked = []

                # Group live, real sibling OR-choices at target_prune_depth by (parent, task)
                for nid, ndata in nodes.items():
                    if ndata.get('is_copy') or ndata.get('blocked'):
                        continue
                    p_id = ndata['parent']
                    if not p_id or self.tracker.is_node_blocked(p_id, self.ctx.history, _rev_sym=rev_sym):
                        continue
                    task = self.navigator._parse_task(ndata['task'])
                    if task[0] == target_prune_depth:
                        prune_candidates[(p_id, ndata['task'])].append(nid)

                for _, children in prune_candidates.items():
                    if len(children) <= 1:
                        continue  # No sibling choices to prune
                    best_child = min(children, key=lambda c: best_down.get(c, float('inf')))
                    if best_down.get(best_child, float('inf')) != float('inf'):
                        for child_id in children:
                            if child_id != best_child:
                                self.tracker.block_branch(child_id, history=self.ctx.history, save=False)
                                blocked.append(child_id)

                if blocked:
                    self.tracker.save()
                    graph_mutated = True
                    self.logger.log(f"Lookahead ({l_val}): Blocked sub-optimal {blocked_str(blocked)} originating from depth {target_prune_depth}", 'i')

        # Max Breadth Filtration (ranks active universes only so finished/blocked branches cannot starve active ones)
        if b_val > 0:
            active_set = {s for s in current_active_states if not self.is_blocked(s)}
            if not active_set:
                return
            all_universes, _ = self.navigator.compute_all_universes(
                start_node="S0", max_combs=max(self.navigator.max_combs, b_val)
            )
            active_universes = [u for u in all_universes if u[0] != float('inf') and (u[1] & active_set)]

            if len(active_universes) > b_val:
                top_universes = active_universes[:b_val]
                allowed_active_nodes: Set[str] = set()
                for _score, nodes_set, _ in top_universes:
                    allowed_active_nodes.update(nodes_set)
                blocked = []

                for state_id in current_active_states:
                    if state_id in active_set and state_id not in allowed_active_nodes:
                        self.tracker.block_branch(state_id, history=self.ctx.history, save=False)
                        blocked.append(state_id)

                if blocked:
                    self.tracker.save()
                    graph_mutated = True
                    self.logger.log(f"Breadth ({b_val}): Blocked {blocked_str(blocked)} from depth {depth+1} (capping at {b_val} top branches)", 'i')

    # -- Recombination Logic for the Split mode ---

    def _serial_leaf(self, states: Set[str]) -> str:
        """
        The state that ends the serial part of a universe. Serial states form a chain
        (event, then its nested fixes, then the next depth's event...), so the leaf is the
        deepest of the universe's states that has a serial tree; "S0" when there is none.
        States without a tree are events that did not pass (they change nothing).
        """
        nodes = self.tracker.state['nodes']

        def chain_depth(sid: str) -> int:
            d = 0
            while sid in nodes and nodes[sid].get('parent'):
                sid = nodes[sid]['parent']
                d += 1
            return d

        candidates = [sid for sid in states if sid in self.serial_trees]
        if not candidates:
            return "S0"
        return max(candidates, key=lambda sid: (chain_depth(sid), int(sid.replace('S', ''))))

    def universe_tree(self, states: Set[str], flat_hist: Dict, split_root: Optional[Tuple[int, int]]) -> Optional[SmrtTree]:
        """
        The final tree of ONE universe, given its states and flat history:
          * if its split root event passed, the glue of its split results - which already
            contains the universe's serial part, because the split root's input was the
            serial tree;
          * otherwise the serial tree at the end of its serial chain (the input species
            tree for a universe without any accepted event).
        Returns None only when that tree is not in memory (e.g. a resumed split run).
        """
        if split_root is not None:
            root_ev = flat_hist.get(split_root)
            if root_ev is not None and root_ev.get('passed', False):
                return self._iterative_glue(split_root, flat_hist)
        leaf = self._serial_leaf(states)
        if leaf in self.incomplete_states:
            self.logger.log(f"The selected universe ends in state {leaf}, which the beam blocked before its "
                            f"nested (rectify) copies were placed: its tree lacks those copies.", 'w')
        return self.serial_trees.get(leaf)

    def get_bulk_state_caches(self, root_task_id: Tuple[int, int], unique_states: Set[str]) -> Dict[str, SmrtTree]:
        """Silently builds the current global tree of each state's best universe, in bulk
        (one DP pass), for the ploidy constraints of the next depth."""
        histories = self.navigator.get_bulk_histories(unique_states)
        trees = {}
        
        # Suspend logger output for the entire batch to keep the console clean
        with self.logger.silenced(True):
            for s_id, (univ_hist, _desc, states) in histories.items():
                tree = self.universe_tree(states, univ_hist, root_task_id)
                if tree is not None:
                    trees[s_id] = tree
                
        return trees

    def select_final_tree(self, split_root: Optional[Tuple[int, int]] = None) -> Optional[SmrtTree]:
        """
        Selects the best universe over everything searched (Δ-sum DP; exact in the serial
        regime by Prop. 5.3, a heuristic once split events are involved) and returns its
        final tree. split_root is (0, 0) for split mode, (switch, 0) for mixed mode, and
        None for serial mode.
        """
        if split_root is not None:
            self.logger.title_banner("Recombining Split Results")
            self.logger.log("Merging subproblem trees...", 'i')

        self.best_history, _ = self.navigator.get_multiverse_history()
        tree = self.universe_tree(self.navigator.best_states, self.best_history, split_root)

        if split_root is not None:
            self.logger.log("Success: All subproblems merged successfully.", 's')
        return tree

    def glue_split_results(self, root_id: Tuple[int, int] = (0, 0), is_silent: bool = False) -> Optional[SmrtTree]:
        """Backwards-compatible wrapper: the final tree of the best universe."""
        with self.logger.silenced(is_silent):
            return self.select_final_tree(root_id)

    def _iterative_glue(self, root_task_id: Tuple[int, int], history: Dict = None) -> SmrtTree:
        """
        Recombines split results using history 'trackers' to identify graft targets.
        Returns:
            the final merged tree for the given root task ID, or;
            the original input tree if the root task was rejected.
        """
        # Stack stores tuples: (task_id, children_visited_flag)
        stack = [(root_task_id, False)]
        results = {}

        history = self.best_history if history is None else history

        while stack:
            task_id, visited = stack.pop()
            
            # Base Case: If this task was never run or didn't pass, 
            # we return None or the input tree.
            if task_id not in history:
                self.logger.log(f"Glue {task_id}: Task {task_id} not found in history.", 'd')
                results[task_id] = None
                continue

            event = history[task_id]

            # Check Pass/Fail
            if not event['passed']:
                self.logger.log(f"Glue {task_id}: Task {task_id} did not pass cutoff.", 'd')
                results[task_id] = None
                continue

            # --- Dive to children (Post-order traversal) ---
            depth, idx = task_id
            outer_id = (depth + 1, idx * 2)
            inner_id = (depth + 1, idx * 2 + 1)
            uid = 2**depth + idx - 1
            first_uid_of_depth = 2**depth - 1

            if not visited:
                # Push back current node marked as visited
                # Push children. Inner pushed first so Outer is processed first (LIFO order matches original)
                stack.extend([(task_id, True), (inner_id, False), (outer_id, False)])
                continue

            self.logger.log(f"--- Processing Task {task_id} ---", 'd')

            # --- Load Current Tree and Graft Locations for Terminal Subproblem ---

            # Uses the 'best_mt' with format=1
            current_mt = MulTree.from_history_event(event)
            locs = event['h_locs']

            # --- Initialize Graft Records ---
            all_h_nodes = [current_mt.h1_node] + current_mt.hx_nodes
            records: List[GraftRecord] = []
            for i, h_node in enumerate(all_h_nodes):
                up = h_node.up
                up_up = up.up if up else None
                sisters = up.get_sisters() if up else []
                records.append(GraftRecord(
                    copy_id=i,
                    original=locs[i],
                    corrected=locs[i],
                    parent=up.name if up else '<root>',
                    grandp=up_up.name if up_up else '<root>',
                    aunt=sisters[0].name if sisters else '<none>'
                ))
            self.logger.log(f"Glue {task_id} Initial Records: {[str(r) for r in records]}", 'd')

            # --- Retrieve the results of the children or infer them if missing ---

            # Post-traversal evaluation for current node & cleanup memory for children
            outer_wrapper = results.pop(outer_id, None)
            inner_wrapper = results.pop(inner_id, None)

            if not outer_wrapper and not inner_wrapper:
                self.logger.log(f"Glue {task_id}: No Outer and Inner results from {outer_id} and {inner_id}. Returning Current tree.", 'd')
                current_mt.rename_marked_nodes(uid, skip_p_tag=False)
                results[task_id] = current_mt.mt
                continue

            # Partition, get actual trimmed names, and consume (invalidate) the MulTree obj
            outer_wrapper_curr, inner_wrapper_curr, trimmed_names = current_mt.partition('h1')
            self.logger.log(f"Glue {task_id}: Partitioned current tree. Trimmed names: {trimmed_names}", 'd')

            if not inner_wrapper:
                # Infer inner tree from current tree (best_mt) if missing, since we know the hybrid clade is there
                inner_tree = inner_wrapper_curr.ete_tree
                self.logger.log(f"Glue {task_id}: No Inner results from {inner_id}. Retrieved from Current tree by partitioning H1_node.", 'd')
            else:
                inner_tree = inner_wrapper.ete_tree

            self._debug_tree(f"Inner Result Tree for Task {task_id}:", inner_tree, other_attr=['H', 'pure'])

            if not outer_wrapper:
                outer_wrapper = outer_wrapper_curr
                self.logger.log(f"Glue {task_id}: No Outer results from {outer_id}. Retrieved from Current tree by removing all H clades.", 'd')
            else:
                outer_wrapper_curr.destroy()
            self._debug_tree(f"Outer Result Tree for Task {task_id}:", outer_wrapper.ete_tree, other_attr=['H', 'pure'])

            self.logger.log(f"Glue {task_id}: Subproblems retrieved.", 'd')

            # --- Location Expansion and Grafting Logic using Records ---
            # Mixed mode (the split regime started at depth > 0, on the serial tree): expand by origin
            by_origin = root_task_id[0] > 0
            records = self._prepare_graft_records(task_id, outer_wrapper, records, first_uid_of_depth, by_origin)

            # --- Execute Grafts ---
            outer_wrapper.graft_records(inner_tree, records, uid, by_origin)
            self._debug_tree(f"Post-Graft Tree for Task {task_id}:", outer_wrapper.ete_tree, other_attr=['H', 'pure'])
            results[task_id] = outer_wrapper

        if results.get(root_task_id) is None:
            # Fallback to original ST
            self.logger.log("No valid recombination found. Returning the original ST.", 'i')
            # Not finding root in history SHOULD raise an error!
            return SmrtTree(tree_obj=Tree(history[root_task_id]['in_tree'], format=1))
        return results[root_task_id]

    def _prepare_graft_records(self, task_id: Tuple[int, int], outer_wrapper: SmrtTree, records: List[GraftRecord],
                               first_uid_of_depth: int, by_origin: bool = False) -> List[GraftRecord]:
        """
        Targets need to be corrected for some special cases (e.g., source_wgd, target_wgd, source_ils, target_ils), and also expended to previously split events.
        We can't account for WGD in the source ahead of fetching the subtrees, because of modes like 'split+model from mt' or 'mixed+model',
        where the event may contain some WGD and some "appearant" allopolyploidy, due the the full mode logic.
        """
        
        # --- Case: source_wgd ---

        # if p_i == p_j -> loc_i = p_i.sis, p_i = p_i.up (i.e., autopolyploidy - we graft h1 to the sister of the orignal parent,
        # and then, h2 to h1, which is now in the tree as well)
        p_groups = defaultdict(list)
        for rec in records:
            p_groups[rec.parent].append(rec)
            
        for p_name, group in p_groups.items():
            if len(group) > 1:
                # Find the primary locus safely
                self.logger.log(f"Glue {task_id}: Found duplicate parent '{p_name}', indicating source WGD", 'd')
                assert len(group) == 2, f"Expected exactly 2 records for parent '{p_name}' in source WGD case, found {len(group)}"
                # H1 (clean_rec) has loc marked with *
                clean_rec = next((r for r in group if '*' in r.original), None)
                clean_rec.parent = clean_rec.grandp
                clean_rec.original = clean_rec.aunt
                clean_rec.corrected = clean_rec.aunt

        # --- Case: source_ils ---

        # if p_i == loc_j -> loc_j = loc_i (i.e., we graft both p_i and p_j to the same location loc - the original one)
        # Must be done after source_wgd correction, because WGD correction can create new parent matches that indicate ILS
        for rec in records:
            ils_matches = [r for r in records if r.parent == rec.corrected]
            if ils_matches:
                self.logger.log(f"Glue {task_id}: Found parent match for loc '{rec.corrected}', indicating source ILS", 'd')
                rec.corrected = ils_matches[0].original
            # Invalidate grandp and aunt just in case
            rec.grandp = '<invalid>'
            rec.aunt = '<invalid>'

        # --- Case: target_wgd & target_ils Crawling ---
        def _crawl_up(loc_node: TreeNode, query_name: str) -> TreeNode:
            """
            Crawls up the tree from a specific node to handle target WGD and ILS.
            Returns the highest valid parent TreeNode.
            """
            # E.g., if y is a loc in (y.1, y.2); or ((a, y.1), y.2);
            # In both cases, we want to graft only above all y's, because if more than one y is in the tree, it's either:
            # [a.] an event in parallel [split mode], so it happened **after** the current event (in which case, we crawl up)
            # [b.] an event from the original input or full mode [in mixed] (here, we mustn't crawl: in mixed mode, the
            #      serial copies are separate lineages of the split's input tree, see 'Expand Locations' below)
            # Thus, [a.] has to be done before expansion, because then we won't get redundant locations!
            # Because, we only crawl in [a.], we can distinguish it from [b.] by checking the p depth of y.2, hence these 2 main conditions:
            # [1.] loc.up is an old p (depth < first_uid_of_depth) [distinguish]
            # [2.] loc.up's other child is either == loc [case t_wgd] or == one of loc's children [case t_ils], by .pure
            # Then, we crawl up. This needs to be done until conditions are not met!
            # We check against first_uid_of_depth, because depths have the form, e.g.: [full] 0, 1, 2, [switch to split] 3-6, 7-14...
            # and we break the crawl if the depth is below current
            current_node = loc_node
            current_name = query_name
            
            while True:
                parent = current_node.up
                if not parent: break # Nowhere to crawl up to - root reached
                
                parent_name = parent.name
                left_side = parent_name.split('>', 1)[0].split('|', 1)[0]
                try: left_side = left_side.split('<P')[1]
                except IndexError: break # Not a parent tag
                
                if int(left_side) < first_uid_of_depth:
                    break # Reached historical depth, stop crawling
                
                opts = [current_node.pure] # target_wgd case
                opts += [c.pure for c in current_node.children if not current_node.is_leaf()] # target_ils case
                loc_sis = outer_wrapper.get_sis(current_node).pure
                
                if loc_sis in opts:
                    self.logger.log(f"Glue {task_id}: Target WGD/ILS found for '{current_name}' by parent's sister '{loc_sis}'. Crawling to '{parent_name}'.", 'd')
                    current_node = parent
                    current_name = parent_name
                else:
                    break # Correction complete
                    
            return current_node

        # --- Expand Locations ---
        for rec in records:
            # Important: we look for the node name, not node.pure!
            # If a lookup of node.pure is needed, it means there's some bug in SmrtTree.graft_records() or downstream from it
            loc_node = outer_wrapper.get_node(rec.corrected)
            if loc_node:
                pure_loc = loc_node.pure
                corrected = set()
                potential = outer_wrapper.match(pure_loc)
                if by_origin:
                    # Mixed mode: the split's input is the serial MUL-tree, in which the serial copies of a
                    # lineage (c, c|0.1, ...) are distinct species. A split task scores its event on the
                    # copy it names only, and the other copies are left to their own split tasks (e.g. c->d
                    # at (1,0), then c|0.1->d|0.1 at (2,0)). So a location expands only to itself and to
                    # its copies made by deeper split events - never across serial copies, which either
                    # adds an unscored copy or doubles one found by another task.
                    own = SmrtTree.glue_origin(loc_node)
                    potential = [n for n in potential if SmrtTree.glue_origin(n) == own]
                for exp in potential:
                    corrected.add( _crawl_up(exp, exp.name) )
                rec.expanded_targets = list(corrected)
                rec.corrected = pure_loc
                self.logger.log(f"Glue {task_id}: Expanded corrected location '{rec.corrected}' to {[n.name for n in rec.expanded_targets]}.", 'd')
            else:
                # Mark as delayed WGD if missing from outer tree
                rec.expanded_targets = []
                self.logger.log(f"Glue {task_id}: Corrected location '{rec.corrected}' not found in Outer tree & marked as delayed WGD expansion.", 'd')

        self.logger.log(f"Glue {task_id}: Resolved graft locations with corrections: {[str(r) for r in records]}", 'd')

        return records

    # --- Checkpoints: resuming a run (see config, "Resuming a run") ---

    def export_state(self) -> Dict[str, Any]:
        """Everything of the search the next depths read or extend: the beam tracker, the
        navigator's sets, the serial trees and event costs, and the root's gene ids."""
        tr, nav = self.tracker, self.navigator
        return {'tracker_state': tr.state, 'fake_to_real': tr.fake_to_real,
                'symlink_anchors': tr.symlink_anchors, 'best_states': nav.best_states,
                'dead_states': nav.dead_states, 'best_history': self.best_history,
                'serial_trees': self.serial_trees, 'incomplete_states': self.incomplete_states,
                'event_costs': self.event_costs, 'switch_override': self.switch_override,
                'root_gene_ids': self.root_gene_ids}

    def import_state(self, state: Dict[str, Any]) -> None:
        tr, nav = self.tracker, self.navigator
        tr.state, tr.fake_to_real, tr.symlink_anchors = (state['tracker_state'], state['fake_to_real'],
                                                         state['symlink_anchors'])
        nav.best_states, nav.dead_states = state['best_states'], state['dead_states']
        self.best_history = state['best_history']
        self.serial_trees = state['serial_trees']
        self.incomplete_states = state['incomplete_states']
        self.event_costs = state['event_costs']
        self.switch_override = state['switch_override']
        nav.switch = self._infer_switch()
        self.root_gene_ids = state['root_gene_ids']

    def save_checkpoint(self, depth: int, regime: str, frontier: List[ConcurrTask], perm_tcf: TaskConfig) -> None:
        """
        Save the frontier of `depth` - the tasks it will run, the run config, the history and
        the search state - once the previous depth is complete. Resuming from it continues
        exactly as this run would (the same tasks, state ids and history). Written to a
        temporary file and renamed, so a crash leaves either the old file or the new one.
        """
        import pickle
        from . import __version__
        folder = self.ctx.root_dir / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        payload = {'version': __version__, 'depth': depth, 'regime': regime, 'mode': self.mode,
                   'frontier': frontier, 'perm_tcf': perm_tcf, 'history': dict(self.ctx.history),
                   'flow': self.export_state()}
        path = folder / f"frontier_{depth}.pkl"
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, 'wb') as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
        self.logger.log(f"Saved the frontier of depth {depth} ({len(frontier)} task(s)) to {path.name}.", 'd')

    def load_checkpoint(self, path: Path) -> Dict[str, Any]:
        """Restore the history and the search state saved with a frontier; returns the payload
        (frontier, perm_tcf, depth, regime). The history and tracker files are rewritten to
        match it, so they no longer show the depths that are about to be redone."""
        import pickle
        from . import __version__
        with open(path, 'rb') as f:
            payload = pickle.load(f)
        if payload.get('version') != __version__:
            self.logger.log(f"The frontier in {path.name} was saved by GRANDMA {payload.get('version')}, this is "
                            f"{__version__}: the resumed run may differ from an uninterrupted one.", 'w')
        if payload.get('mode') != self.mode:
            self.logger.log(f"The frontier in {path.name} belongs to a '{payload.get('mode')}' run, not "
                            f"'{self.mode}'.", 'e')
        if len(self.ctx.history):
            self.logger.log("Internal error: the history must be empty before a frontier is restored.", 'e')
        for key, value in payload['history'].items():
            self.ctx.history[key] = value
        self.import_state(payload['flow'])
        self.ctx.history.save()
        self.tracker.save()
        return payload

    # --- Output methods ---

    def _infer_switch(self):
        if getattr(self, 'switch_override', None) is not None:
            return self.switch_override
        mixed_switch = self.ctx.mixed_switch
        if mixed_switch == 0:
            if self.mode == 'split':
                mixed_switch = 0
            # Other iterative modes shouldn't have mixed_switch == 0
            elif self.mode == 'full':
                mixed_switch = float('inf')
            elif self.mode == 'mixed':
                self.logger.log(f'Unexpected mixed_switch value of 0 for mode {self.mode}.', 'e')
        return mixed_switch

    def create_problem_tree_ascii(self) -> str:
        """
        Reconstructs the execution history into a visual ETE3 ASCII tree.
        Shows pass/fail status and correctly roots orphaned tasks.
        """
        if not self.ctx.history:
            return "No tasks recorded."
        
        if self.best_history is None:
            self.best_history, _ = self.navigator.get_multiverse_history()

        # Create a virtual super-root to hold the (0,0) start
        super_root = TreeNode(name="<RUN_START>")
        nodes = {}
        last_task_at_depth = {}

        mixed_switch = self._infer_switch()

        sorted_tasks = sorted(self.best_history.keys(), key=lambda x: (x[0], x[1]))

        for task_id in sorted_tasks:
            depth, idx = task_id

            passed = self.best_history[task_id].get('passed', False)
            status = "PASS" if passed else "FAIL"
            
            node = TreeNode(name=f"({depth},{idx})[{status}]")
            nodes[task_id] = node

            if depth == 0 and idx == 0:
                super_root.add_child(node)
            else:
                # --- Regime Transition Logic ---
                if depth < mixed_switch:
                    # Full Mode Regime (Including Nested Fixes)
                    if idx > 0:
                        # Nested fix: Attach to the immediately preceding task at the SAME depth
                        p_id = last_task_at_depth.get(depth)
                    else:
                        # First task at depth: Attach to the final task of the PREVIOUS depth
                        # (the last depth with a task: a universe that recovered its input
                        # MUL-tree early skips depths, see Engine.run_recovered)
                        p_id = last_task_at_depth.get(max((d for d in last_task_at_depth if d < depth), default=-1))
                        
                elif depth == mixed_switch:
                    # Regime Transition: The Split binary fan-out originates from the final Full mode task
                    p_id = last_task_at_depth.get(max((d for d in last_task_at_depth if d < depth), default=-1))
                    
                else:
                    # Pure Split Mode Regime (Binary Branching)
                    p_id = (depth - 1, idx // 2)
                    
                # Safely attach to parent
                if p_id in nodes:
                    nodes[p_id].add_child(node)
                else:
                    super_root.add_child(node) # Fallback for malformed history

            # Update the tracker so the next task knows exactly what just finished!
            last_task_at_depth[depth] = task_id

        # Apply stylistic formatting to internal nodes
        for node in super_root.iter_descendants():
            if not node.is_leaf():
                if len(node.children) == 1:
                    node.name = f"-{node.name}-"
                else:
                    node.name = f"-{node.name}- "
        node_zero = super_root.children[0]
        if not node_zero.is_leaf():
            node_zero.name = node_zero.name[1:]

        # Return string without the first '\n' padding character
        return super_root.get_ascii(show_internal=True)[1:]

    def plot_metrics(self):
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator, FixedLocator
        from matplotlib.lines import Line2D
        import numpy as np

        # --- 1. Data Parsing & Grouping ---
        def get_taxa_count(tree_str):
            try:
                t_str = CommonOps._fix_semicolon(tree_str)
                return len(Tree(t_str, format=1))
            except:
                return 0

        # Data container: grouped_history[i] = list of (j, data_dict)
        # Split Mode: i=depth, j=index
        # Full Mode: i=iteration, j=nested_id
        grouped_history = defaultdict(list)

        if not self.best_history:
            self.best_history, _ = self.navigator.get_multiverse_history()
        
        for key, val in self.best_history.items():
            i, j = key
            
            # --- Metrics Calculation ---
            out_score = val['score']
            if out_score == 'N/A': continue # Skip if no non-input tree existed
            in_score = val['in_score']

            h_lvs = len(val['h_leaves'])
            h_copies = len(val['h_locs'])
            out_taxa = get_taxa_count(val['mt_tree'])
            in_taxa = max(0, out_taxa - h_lvs*(h_copies-1 if h_copies > 0 else 0)) # Adjust for hybrid leaves that don't add taxa
            assert in_taxa == get_taxa_count(val['in_tree']), f"Taxa count mismatch for input tree at {key}"
            
            out_norm = out_score / out_taxa if out_taxa > 0 else 0
            in_norm = in_score / in_taxa if in_taxa > 0 else 0

            entry = {
                'key': key,
                'in':  {'score': in_score,  'taxa': in_taxa,  'norm': in_norm},
                'out': {'score': out_score, 'taxa': out_taxa, 'norm': out_norm}
            }
            grouped_history[i].append((j, entry))

        if not grouped_history:
            self.logger.log("No history data available to plot.", 'w')
            return

        sorted_iters = sorted(grouped_history.keys())

        # --- 2. Setup Plot ---
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        metrics = [
            ('score', 'MP Score', 'MP Score (Input vs Inferred)'), 
            ('taxa', 'Taxa Count', 'Taxa Count'), 
            ('norm', 'MP Score / Taxa', 'Normalized Score')
        ]

        mixed_switch = self._infer_switch()

        # --- 3. Drawing Logic ---
        for ax, (m_key, y_label, title) in zip(axes, metrics):
            
            # Coordinate Cache for connections: Key -> {'in': (x,y), 'out': (x,y)}
            # Key is (depth, idx) for split, or (iter, sub) for full
            coord_map = {}
            last_coord_at_depth = {}
            
            # Track previous bin's last output for Full mode sequential connections
            last_bin_coords = None 

            for i in sorted_iters:
                events = sorted(grouped_history[i], key=lambda x: x[0])
                n_events = len(events)
                is_split_depth = (i >= mixed_switch)
                
                # Intra-bin connection tracker
                prev_sub_x, prev_sub_y = None, None
                
                # Bin Logic
                bin_width = 0.8

                for k, (j, data) in enumerate(events):
                    # X Coordinates
                    if is_split_depth:
                        # Split Regime: No spreading. All events at this depth share the same center.
                        # The "2 points" (slope) width is fixed.
                        slot_center = i
                        slot_width = bin_width
                    else:
                        # Full Regime: Spread events across the bin width to show nesting order
                        slot_width = bin_width / n_events
                        slot_center = (i - bin_width/2) + (slot_width * (k + 0.5))
                    
                    half_line = (slot_width * 0.8) / 2
                    x_in = slot_center - half_line
                    x_out = slot_center + half_line
                    
                    y_in = data['in'][m_key]
                    y_out = data['out'][m_key]
                    
                    # Store exact coords for later connection logic
                    coord_map[(i, j)] = {'in': (x_in, y_in), 'out': (x_out, y_out)}

                    # Marker Style
                    is_nested = (not is_split_depth and j > 0)
                    marker_shape = 'D' if is_nested else 'o'
                    marker_size = 40 if not is_nested else 30

                    # Plot Slope & Points
                    ax.plot([x_in, x_out], [y_in, y_out], color='black', linewidth=1, zorder=3)
                    ax.scatter(x_in, y_in, facecolors='white', edgecolors='black', marker=marker_shape, s=marker_size, zorder=4)
                    ax.scatter(x_out, y_out, color='black', marker=marker_shape, s=marker_size, zorder=4)

                    # --- Connections (Immediate) ---
                    if not is_split_depth:
                        # Full Regime Intra-bin: Connect Nested to previous in same bin
                        if prev_sub_x is not None:
                            ax.plot([prev_sub_x, x_in], [prev_sub_y, y_in], color='black', linestyle=':', linewidth=1, zorder=2)
                        # Full Regime Inter-bin: Connect 1st event to last event of prev bin
                        elif last_bin_coords is not None:
                            ax.plot([last_bin_coords[0], x_in], [last_bin_coords[1], y_in], color='black', linestyle=':', linewidth=1, zorder=1)

                    prev_sub_x, prev_sub_y = x_out, y_out

                # End of Bin Loop
                last_bin_coords = (prev_sub_x, prev_sub_y)
                if prev_sub_x is not None:
                    last_coord_at_depth[i] = (prev_sub_x, prev_sub_y)

            # --- Connections (Post-Plotting for Split Regime) ---
            for (depth, idx), curr in coord_map.items():
                if depth >= mixed_switch and depth > 0:
                    if depth == mixed_switch:
                        prev_d = max((d for d in last_coord_at_depth if d < depth), default=None)
                        prev_out = last_coord_at_depth.get(prev_d) if prev_d is not None else None
                    else:
                        parent = coord_map.get((depth - 1, idx // 2))
                        prev_out = parent['out'] if parent is not None else None
                    if prev_out is not None:
                        ax.plot([prev_out[0], curr['in'][0]],
                                [prev_out[1], curr['in'][1]],
                                color='black', linestyle=':', linewidth=1, zorder=2)

            # --- 4. Styling & Grid ---
            ax.set_title(title)
            ax.set_ylabel(y_label)
            if self.mode == 'split': ax.set_xlabel('Recursion Depth')
            else: ax.set_xlabel('Iteration Number')

            x_min, x_max = ax.get_xlim()
            x_integers = np.arange(np.floor(x_min), np.ceil(x_max) + 1, 1)
            ax.xaxis.set_major_locator(FixedLocator(x_integers))
            ax.xaxis.set_minor_locator(FixedLocator(x_integers + 0.5))
            
            ax.grid(visible=True, which='minor', axis='x', linestyle='-', alpha=0.5)
            ax.grid(visible=True, which='major', axis='y', linestyle='-', alpha=0.3)
            ax.grid(visible=False, which='major', axis='x')
            
            # --- 5. Legend ---
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', label='Input', markerfacecolor='w', markeredgecolor='black', markersize=6),
                Line2D([0], [0], marker='o', color='w', label='Inferred', markerfacecolor='black', markeredgecolor='black', markersize=6),
            ]
            if self.mode != 'split':
                legend_elements.append(
                    Line2D([0], [0], marker='D', color='w', label='Nested fix', markerfacecolor='grey', markeredgecolor='grey', markersize=4)
                )
            
            if m_key == 'score': 
                ax.legend(handles=legend_elements, loc='best', fontsize='small')

        plt.tight_layout()
        output_file = self.ctx.root_dir / 'metrics_plot.png'
        plt.savefig(output_file, dpi=600)
        #self.logger.log(f'Plot saved to {output_file}', 'i')
        plt.close()

    def _debug_tree(self, title: str, ete_tree: Tree, key='d', other_attr=[]) -> None:
        self.logger.log(f"{title}", key)
        self.logger.log(ete_tree.get_ascii(show_internal=True, attributes=['name'] + other_attr), key)
