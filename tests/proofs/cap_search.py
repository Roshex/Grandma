"""
Usage: python tests/cap_search.py <seed> <n_trials>

Search for gene trees whose cap metric (GRAMPA-rule ambiguous units after pinning, maximised
over every candidate MUL-tree) INCREASES from depth i to depth i+1 of a serial run.
Uses the production MulTreeManager, compute_groups, PairwiseRecon and relabelling code.
"""
import random, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import tempfile
from ete3 import Tree
from grandma.config import TaskConfig
from grandma.logger import GranLogger
from grandma.models import SmrtTree, MulTree, NameRegistry
from grandma.ops import MulTreeManager
from grandma.core import compute_groups, PairwiseRecon, ENGINE_RULE

LOG = GranLogger.dummy()

def rand_tree(labels, rng):
    nodes = [Tree(name=l) for l in labels]
    while len(nodes) > 1:
        a, b = rng.sample(range(len(nodes)), 2)
        p = Tree(); p.add_child(nodes[a]); p.add_child(nodes[b])
        nodes = [n for k, n in enumerate(nodes) if k not in (a, b)] + [p]
    return nodes[0]

def candidates(st: SmrtTree):
    tcf = TaskConfig(st=st, gts=None, output_dir=Path(tempfile.gettempdir()) / "cap_search", mode="single")
    mgr = MulTreeManager(tcf, st, LOG)
    mts, *_ = mgr.index(nesting="model", strict_constraint=False, allow_redundant_mts=False)
    return {k: v for k, v in mts.items() if k != 0}

def cap_metric(gt: SmrtTree, mts, reg):
    best = (-1, None)
    for k, md in mts.items():
        h1s, hxs = md.get_sister_clades()
        gd = compute_groups(gt, md, reg, h1s, hxs, rule=ENGINE_RULE)
        n = len(gd.ambiguous_groups)
        if n > best[0]:
            best = (n, k)
    return best

def optimal_map(gt: SmrtTree, md: MulTree, reg):
    pr = PairwiseRecon(1, 1, True)
    md.mt.make_lca(reg); gt.make_flat(reg)
    h1s, hxs = md.get_sister_clades()
    gd = compute_groups(gt, md, reg, h1s, hxs, rule=ENGINE_RULE)
    tmap = pr.build_target_map(md.mt.flat_tree, reg)
    s, maps = pr.reconcile_permutation(gt.flat_tree, md.mt.flat_tree, reg, gd, tmap, retmap=True,
                                       use_gray=True, use_exact=False)
    maps.sort(key=lambda m: tuple(sorted((g, v[0]) for g, v in m.cor.items())))  # canonical, as reconcile._finalise
    return s, maps[0]

def trial(rng, n_sp, n_genes):
    sp = [chr(97 + k) for k in range(n_sp)]
    st = SmrtTree(tree_obj=rand_tree(sp, rng))
    mts_i = candidates(st)
    if not mts_i: return None
    ev_idx = rng.choice(sorted(mts_i))
    gt_tree = rand_tree([f"g{k}_{rng.choice(sp)}" for k in range(n_genes)], rng)
    gt = SmrtTree(tree_obj=gt_tree)
    reg = NameRegistry()
    m_i, k_i = cap_metric(gt, mts_i, reg)
    # accept the event: optimal allele map, then the production relabelling (depth 0)
    ev = mts_i[ev_idx]
    _s, amap = optimal_map(gt, ev, reg)
    suffix_map = ev.rename_marked_nodes(0, 0)
    gt2 = gt.copy(); gt2.rename_leaves_from_mapping(amap, suffix_map)
    st2 = ev.mt
    mts_j = candidates(st2)
    reg2 = NameRegistry()
    m_j, k_j = cap_metric(gt2, mts_j, reg2)
    return dict(m_i=m_i, m_j=m_j, st=st.ete_tree.write(format=9), event=ev_idx,
                mt_i=mts_i[k_i].mt.ete_tree.write(format=9) if k_i else None,
                st2=st2.ete_tree.write(format=9), mt_j=mts_j[k_j].mt.ete_tree.write(format=9) if k_j else None,
                gt=gt.ete_tree.write(format=9), gt2=gt2.ete_tree.write(format=9))

if __name__ == "__main__":
    rng = random.Random(int(sys.argv[1])); N = int(sys.argv[2])
    hits, up, down, same = [], 0, 0, 0
    for t in range(N):
        r = trial(rng, rng.choice([4, 5]), rng.choice([4, 5, 6, 7]))
        if r is None: continue
        if r['m_j'] > r['m_i']: up += 1; hits.append(r)
        elif r['m_j'] < r['m_i']: down += 1
        else: same += 1
    print(json.dumps(dict(trials=N, increased=up, decreased=down, equal=same)))
    hits.sort(key=lambda r: (len(r['gt']), len(r['st'])))
    for r in hits[:3]: print(json.dumps(r))
