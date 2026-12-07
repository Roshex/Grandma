"""
Per (candidate MUL-tree, gene tree): the GRAMPA cap metric of the pairwise path (compute_groups +
get_sister_clades) vs the sweep path (compute_units + pin_states), split by one-species and larger
donor clades (proofs, Remark 2.9).

Usage: python cap_agree.py <seed> <n_species_trees>
"""
import random, sys, tempfile, os
sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from pathlib import Path
from ete3 import Tree
from grandma.config import TaskConfig
from grandma.logger import GranLogger
from grandma.models import SmrtTree, NameRegistry
from grandma.ops import MulTreeManager
from grandma.core import compute_groups, compute_units, sweep_engine, ENGINE_RULE

LOG = GranLogger.dummy()

def rand_tree(labels, rng):
    nodes = [Tree(name=l) for l in labels]
    while len(nodes) > 1:
        a, b = rng.sample(range(len(nodes)), 2)
        p = Tree(); p.add_child(nodes[a]); p.add_child(nodes[b])
        nodes = [n for k, n in enumerate(nodes) if k not in (a, b)] + [p]
    return nodes[0]

def trial(rng, stats):
    n_sp = rng.randint(3, 7)
    sp = [chr(97 + k) for k in range(n_sp)]
    st = SmrtTree(tree_obj=rand_tree(sp, rng))
    tcf = TaskConfig(st=st, gts=None, output_dir=Path(tempfile.gettempdir()) / "cap_agree", mode="single")
    mts, *_ = MulTreeManager(tcf, st, LOG).index(nesting="model", strict_constraint=False, allow_redundant_mts=False)
    reg = NameRegistry()
    st.make_lca(reg)
    st_flat = st.flat_tree
    n2id = st_flat.name_id_to_node_id
    sw = sweep_engine(st_flat, 1, 1)
    gts = []
    for _ in range(3):
        labels = [f"{i}_{rng.choice(sp)}" for i in range(rng.randint(3, 9))]
        g = SmrtTree(tree_obj=rand_tree(labels, rng)); g.make_flat(reg); gts.append(g)
    for k, md in mts.items():
        if k == 0 or len(md.hx_nodes) != 1:
            continue
        h1s, hxs = md.get_sister_clades()
        h_name = st.pure_str(md.h1_node.name)
        h = n2id.get(reg.find_id(h_name))
        sis = md.mt.get_sis(md.hx_nodes[0])
        t = n2id.get(reg.find_id(st.pure_str(sis.name)))
        if h is None or t is None:
            stats['unmapped'] += 1
            continue
        clade = {st_flat.node_to_name_id[v] for v in sw._clade_leaves(st_flat, h)}
        single = len(clade) == 1
        for g in gts:
            gd = compute_groups(g, md, reg, h1s, hxs, rule=ENGINE_RULE)
            n_pw = len(gd.ambiguous_groups)
            units = compute_units(g.flat_tree, clade, rule=ENGINE_RULE)
            if not units:
                n_sw = 0
            else:
                _st, free = sw.pin_states(g.flat_tree, h, units, st_flat, [t])
                n_sw = free[t]
            key = 'single' if single else 'multi'
            stats[key + '_n'] += 1
            if n_pw != n_sw:
                stats[key + '_diff'] += 1
                if stats['shown'] < 3:
                    stats['shown'] += 1
                    print("DIFF", key, "pairwise", n_pw, "sweep", n_sw, "| ST", st.ete_tree.write(format=9),
                          "| MT", md.mt.ete_tree.write(format=9), "| GT", g.ete_tree.write(format=9))

seed, n = int(sys.argv[1]), int(sys.argv[2])
rng = random.Random(seed)
from collections import Counter
stats = Counter()
for _ in range(n):
    trial(rng, stats)
print(dict(stats))
