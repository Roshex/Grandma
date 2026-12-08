"""
Usage: python tests/rectify_vs_model.py <seed> <n_trees>

Structural check of nested-copy placement. For random species trees that already carry
nested copies (1-3 random events applied with nesting 'model' and relabelled), and for every
single-target candidate event (H1 -> t), compare:
    model   : the one MUL-tree MulTreeManager builds with nesting 'model' (H1 above every
              copy of t's lineage), relabelled;
    rectify : the single-target event, relabelled, then one fix per target returned by
              FlowManager.find_missing_targets, each built through MulTreeManager exactly
              as the fix task does (h1/h2 given as leaf lists, nesting 'rectify').
Trees are compared as pure-labelled MUL-trees (canonical form). Also reports, on the same
cases, what the previous target rule would have done.

Where model builds no MUL-tree (some copy of t's lineage already has H1 as its sister, which
MulTreeManager._is_redundant_graft rejects for the whole group), the rectify result is checked
directly: H1 beside every copy of t's lineage, with exactly one new H1 copy per copy lacking one.
strict_rectify must equal model when t's lineage is internal, and place nothing when external.
"""
import random, sys, json, tempfile
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ete3 import Tree
from grandma.config import TaskConfig
from grandma.logger import GranLogger
from grandma.models import SmrtTree
from grandma.ops import MulTreeManager
from grandma.flow import FlowManager

LOG = GranLogger.dummy()
TMP = Path(tempfile.gettempdir()) / "rectify_vs_model"

def rand_tree(labels, rng):
    nodes = [Tree(name=l) for l in labels]
    while len(nodes) > 1:
        a, b = rng.sample(range(len(nodes)), 2)
        p = Tree(); p.add_child(nodes[a]); p.add_child(nodes[b])
        nodes = [n for k, n in enumerate(nodes) if k not in (a, b)] + [p]
    return nodes[0]

def candidates(st, nesting, h1=None, h2=None):
    tcf = TaskConfig(st=st, gts=None, output_dir=TMP, mode="single", h1_nodes=h1, h2_nodes=h2)
    mts, *_ = MulTreeManager(tcf, st, LOG).index(nesting=nesting, strict_constraint=False,
                                                 allow_redundant_mts=False)
    return [v for k, v in sorted(mts.items()) if k != 0]

def canon(st: SmrtTree) -> str:
    def rec(n):
        return n.pure if n.is_leaf() else "(" + ",".join(sorted(rec(c) for c in n.children)) + ")"
    return rec(st.ete_tree)

def leaves(node):
    return ",".join(node.iter_leaf_names())

def fm_for(nesting):
    fm = SimpleNamespace(ctx=SimpleNamespace(nesting=nesting), logger=LOG)
    return fm

def old_rule(multree, nesting):
    """The previous FlowManager.find_missing_targets, verbatim in logic."""
    h1_node = multree.h1_node
    matches = multree.mt.match(h1_node.pure)
    get_sis = multree.mt.get_sis
    all_names, populated = set(), set()
    for h_node in matches:
        h_sis = get_sis(h_node)
        h2_locs = multree.mt.get_targets(h_sis)
        skip = False
        if nesting == "strict_rectify":
            other = next((x for x in h2_locs if get_sis(x).pure != h_node.pure), None)
            if other and len(multree.mt.match(other.up.pure)) != len(h2_locs):
                skip = True
        if not skip:
            all_names.update(n.name for n in h2_locs)
        populated.add(h_sis.name)
    return all_names - populated

def rectify_final(st, ev_h1, ev_t, depth, nesting, rule):
    """Event (single target) + fixes, through the production builder. Returns (tree, n_fixes, ok)."""
    evs = candidates(st, "rectify", h1=leaves(st.get_node(ev_h1)), h2=leaves(st.get_node(ev_t)))
    evs = [m for m in evs if m.h1_node.name == ev_h1 and m.mt.get_sis(m.hx_nodes[0]).name == ev_t]
    if len(evs) != 1:
        return None, 0, False
    md = evs[0]
    md.rename_marked_nodes(depth, 0)
    targets = sorted(FlowManager.find_missing_targets(fm_for(nesting), md) if rule == "new" else old_rule(md, nesting))
    curr = md
    for j, tgt in enumerate(targets, 1):
        node = curr.mt.get_node(tgt)
        if node is None:
            return None, j - 1, False
        fixes = candidates(curr.mt, "rectify", h1=leaves(curr.h1_node), h2=leaves(node))
        if len(fixes) != 1:
            return curr.mt, j - 1, False           # a needed copy could not be placed
        curr = fixes[0]
        curr.rename_marked_nodes(depth, j)
    return curr.mt, len(targets), True

def model_final(st, ev_h1, ev_t, depth):
    ms = candidates(st, "model", h1=leaves(st.get_node(ev_h1)), h2=leaves(st.get_node(ev_t)))
    ms = [m for m in ms if m.h1_node.name == ev_h1]
    if len(ms) != 1:
        return None
    ms[0].rename_marked_nodes(depth, 0)
    return ms[0].mt

def one_tree(rng):
    n = rng.choice([5, 6, 7, 8])
    st = SmrtTree(tree_obj=rand_tree([chr(97 + k) for k in range(n)], rng))
    depth = 0
    for _ in range(rng.choice([1, 2, 3])):          # build nested history with 'model'
        cs = candidates(st, "model")
        if not cs: break
        md = rng.choice(cs)
        md.rename_marked_nodes(depth, 0)
        st = md.mt
        depth += 1
    return st, depth

if __name__ == "__main__":
    rng = random.Random(int(sys.argv[1])); N = int(sys.argv[2])
    stats = dict(trees=0, events=0, events_with_copies=0, model_absent=0,
                 new_match=0, new_mismatch=0, new_unplaced=0,
                 old_match=0, old_mismatch=0, old_unplaced=0,
                 strict_internal_match=0, strict_internal_mismatch=0, strict_external_nofix=0,
                 strict_external_fixed=0, strict_order_dependent=0, strict_order_independent=0)
    absent_ex = []
    bad_ex = []
    examples = []
    for _ in range(N):
        st, depth = one_tree(rng)
        stats['trees'] += 1
        for ev in candidates(st, "rectify"):
            h1, t = ev.h1_node.name, ev.mt.get_sis(ev.hx_nodes[0]).name
            stats['events'] += 1
            n_copies = len(st.get_targets(st.get_node(t)))
            if n_copies > 1: stats['events_with_copies'] += 1
            ref = model_final(st, h1, t, depth)
            if ref is None:
                stats['model_absent'] += 1
                tree, nfix, ok = rectify_final(st, h1, t, depth, "rectify", "new")
                key = 'absent_rect_' + ('unplaced' if not ok else f'fixes{min(nfix, 2)}')
                # model defines no reference here (some copy of t's lineage already has H1 as its
                # sister): check directly that H1 ends up beside EVERY copy of t's lineage, using
                # exactly one new H1 copy per copy that lacked one.
                h1n, tn = st.get_node(h1), st.get_node(t)
                h1p, tp = h1n.pure, tn.pure
                t_group = st.get_targets(tn)
                lacking = [v for v in t_group if not (st.get_sis(v) is not None and st.get_sis(v).pure == h1p)]
                n_h1 = lambda tr: sum(1 for x in tr.ete_tree.traverse() if x.pure == h1p)
                t_group_names = {v.name for v in t_group}
                fin_copies = [x for x in tree.ete_tree.traverse() if x.name in t_group_names] if ok else []
                complete = ok and all(any(sx.pure == h1p for sx in x.get_sisters()) for x in fin_copies)
                # when H1 is itself a copy of t's lineage, each new H1 copy is also a new copy of it
                exact = ok and n_h1(tree) - n_h1(st) == len(lacking) and len(fin_copies) == len(t_group)
                if not (complete and exact) and len(bad_ex) < 6:
                    bad_ex.append(dict(st=st.ete_tree.write(format=9), h1=h1, t=t, nfix=nfix, ok=ok,
                                       complete=complete, lacking=[v.name for v in lacking],
                                       added=(n_h1(tree) - n_h1(st)) if ok else None,
                                       copies_in=len(t_group), copies_out=len(fin_copies),
                                       rect=canon(tree) if tree else None))
                stats['absent_direct_ok' if (complete and exact) else 'absent_direct_bad'] = \
                    stats.get('absent_direct_ok' if (complete and exact) else 'absent_direct_bad', 0) + 1
                stats[key] = stats.get(key, 0) + 1
                if len(absent_ex) < 3:
                    absent_ex.append(dict(st=st.ete_tree.write(format=9), h1=h1, t=t, nfix=nfix,
                                          rect=canon(tree) if tree else None))
                continue
            # strict decision must not depend on which missing copy is tested
            md = [m for m in candidates(st, "rectify", h1=leaves(st.get_node(h1)), h2=leaves(st.get_node(t)))
                  if m.h1_node.name == h1 and m.mt.get_sis(m.hx_nodes[0]).name == t][0]
            mt_ = md.mt; tt = mt_.get_sis(md.hx_nodes[0]); cps = mt_.get_targets(tt)
            miss = [v for v in cps if v is not tt and (mt_.get_sis(v) is None or mt_.get_sis(v).pure != md.h1_node.pure)]
            internal = True                    # nothing missing: strict and rectify coincide
            if miss:
                verdicts = {len(mt_.get_targets(v.up)) == len(cps) for v in miss}
                stats['strict_order_dependent' if len(verdicts) > 1 else 'strict_order_independent'] += 1
                internal = all(verdicts)
            ref_c = canon(ref)
            for rule in ("new", "old"):
                tree, nfix, ok = rectify_final(st, h1, t, depth, "rectify", rule)
                if not ok: stats[f'{rule}_unplaced'] += 1
                elif canon(tree) == ref_c: stats[f'{rule}_match'] += 1
                else:
                    stats[f'{rule}_mismatch'] += 1
                    if rule == "new" or len(examples) < 2:
                        examples.append(dict(rule=rule, st=st.ete_tree.write(format=9), h1=h1, t=t,
                                             model=ref_c, rectify=canon(tree) if tree else None))
            # strict: equals model when t's lineage is internal, places nothing when external
            tree, nfix, ok = rectify_final(st, h1, t, depth, "strict_rectify", "new")
            if internal:
                stats['strict_internal_match' if ok and canon(tree) == ref_c else 'strict_internal_mismatch'] += 1
            else:
                stats['strict_external_nofix' if ok and nfix == 0 else 'strict_external_fixed'] += 1
    print(json.dumps(stats))
    for e in absent_ex: print('ABSENT', json.dumps(e))
    for e in bad_ex: print('BAD', json.dumps(e))
    for e in [x for x in examples if x['rule'] == 'new'][:3] + [x for x in examples if x['rule'] == 'old'][:2]:
        print(json.dumps(e))
