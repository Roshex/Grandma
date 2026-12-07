"""
Independent checks of the reconciliation claims in the proofs document.

An independent brute-force D/L reconciler (enumerating every allele map) is compared with
the production engine (compute_groups + PairwiseRecon.reconcile_permutation) on:
  A  single-event MUL-trees built from singly labelled species trees (c = 2);
  B  multi-target MUL-trees (nesting 'model') built on relabelled nested species trees (c >= 3);
  C  compound MUL-trees (several events; the case of an exact universe re-score).
Reports, per family: exact engine with/without pinning vs brute force, GRAMPA's constant
states (one-sided), the 2c-1 state bound, and the closed form of the cost.

Usage: python verify_engine.py <seed> <n_trees>
"""
import sys, random, itertools, json, tempfile
from pathlib import Path
from collections import Counter
import os; sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from ete3 import Tree
from grandma.config import TaskConfig
from grandma.logger import GranLogger
from grandma.models import SmrtTree, MulTree, NameRegistry
from grandma.ops import MulTreeManager
from grandma.core import compute_groups, PairwiseRecon, unit_states, ENGINE_RULE, MAXIMAL_RULE

LOG = GranLogger.dummy()
TMP = Path(tempfile.gettempdir()) / "verify_engine"
CD, CL = 1, 1
MAX_BRUTE = 40000

# ---------------------------------------------------------------- independent reconciler
class Recon:
    """D/L cost of a gene tree on a (MUL-)tree for a given allele map, from first principles."""
    def __init__(self, S: Tree, label):
        self.S = S
        self.depth = {}
        for n in S.traverse("preorder"):
            self.depth[n] = 0 if n.is_root() else self.depth[n.up] + 1
        self.anc = {n: [n] + n.get_ancestors() for n in S.traverse()}
        self.by_label = {}
        for l in S.iter_leaves():
            self.by_label.setdefault(label(l), []).append(l)

    def lca(self, a, b):
        sa = set(self.anc[a])
        for x in self.anc[b]:
            if x in sa:
                return x

    def cost(self, G: Tree, alpha, cd=None, cl=None, parts=False):
        cd = CD if cd is None else cd; cl = CL if cl is None else cl
        M, c, D, L = {}, 0, 0, 0
        for u in G.traverse("postorder"):
            if u.is_leaf():
                M[u] = alpha[u]; continue
            m1, m2 = M[u.children[0]], M[u.children[1]]
            m = self.lca(m1, m2); M[u] = m
            dup = m is m1 or m is m2
            l1 = self.depth[m1] - self.depth[m] - (0 if dup else 1)
            l2 = self.depth[m2] - self.depth[m] - (0 if dup else 1)
            D += dup; L += l1 + l2
        L += self.depth[M[G]]
        if parts:
            return M, D, L
        return cd * D + cl * L

    def brute(self, G: Tree, sp):
        leaves = list(G.iter_leaves())
        opts = [self.by_label[sp(l)] for l in leaves]
        n = 1
        for o in opts: n *= len(o)
        if n > MAX_BRUTE:
            return None
        best = None
        for combo in itertools.product(*opts):
            v = self.cost(G, dict(zip(leaves, combo)))
            best = v if best is None or v < best else best
        return best

def closed_form(R: Recon, G: Tree, alpha, cd=None, cl=None):
    cd = CD if cd is None else cd; cl = CL if cl is None else cl
    M, D, _ = R.cost(G, alpha, parts=True)
    n = len(G)
    leaf_d = sum(R.depth[alpha[l]] for l in G.iter_leaves())
    int_d = sum(R.depth[M[u]] for u in G.traverse() if not u.is_leaf())
    return (cd + 2 * cl) * D + cl * (leaf_d - int_d - 2 * (n - 1))

# ---------------------------------------------------------------- builders
def rand_tree(labels, rng):
    nodes = [Tree(name=l) for l in labels]
    while len(nodes) > 1:
        a, b = rng.sample(range(len(nodes)), 2)
        p = Tree(); p.add_child(nodes[a]); p.add_child(nodes[b])
        nodes = [x for k, x in enumerate(nodes) if k not in (a, b)] + [p]
    return nodes[0]

def candidates(st, nesting="model"):
    tcf = TaskConfig(st=st, gts=None, output_dir=TMP, mode="single")
    mts, *_ = MulTreeManager(tcf, st, LOG).index(nesting=nesting, strict_constraint=False,
                                                 allow_redundant_mts=False)
    return [v for k, v in sorted(mts.items()) if k != 0]

def nested_st(rng, n_events):
    st = SmrtTree(tree_obj=rand_tree([chr(97 + k) for k in range(rng.choice([4, 5]))], rng))
    for d in range(n_events):
        cs = candidates(st)
        if not cs: break
        md = rng.choice(cs); md.rename_marked_nodes(d, 0); st = md.mt
    return st

def rand_gt(labels, rng, n):
    return rand_tree([f"g{k}_{rng.choice(labels)}" for k in range(n)], rng)

# ---------------------------------------------------------------- production engine
_REG = {}
def engine(gt_tree, md: MulTree, _unused, rule, exact, pin, gray=True):
    reg = _REG.setdefault(id(md), (md, NameRegistry()))[1]   # one registry per MUL-tree (make_lca caches)
    gt = SmrtTree(tree_obj=gt_tree.copy())
    md.mt.make_lca(reg); gt.make_flat(reg)
    if pin:
        h1s, hxs = md.get_sister_clades()
    else:
        h1s, hxs = set(), []
    gd = compute_groups(gt, md, reg, h1s, hxs, rule=rule)
    pr = PairwiseRecon(CD, CL, True)
    tmap = pr.build_target_map(md.mt.flat_tree, reg)
    s, _ = pr.reconcile_permutation(gt.flat_tree, md.mt.flat_tree, reg, gd, tmap,
                                    retmap=False, use_gray=gray, use_exact=exact)
    # state counts per ambiguous unit (exact)
    amb, _fixed = PairwiseRecon.translate_groups_to_ids(gt.flat_tree, gd)
    names = gt.flat_tree.node_to_name_id
    counts = []
    for grp in amb:
        lt = {nid: tmap[names[nid]] for nid in grp}
        st = unit_states(gt.flat_tree, grp, lt, md.mt.flat_tree, CD, CL, exact=True)
        c = max(len(set(v)) for v in lt.values())
        counts.append((len(st), c, len(grp)))
    return s, counts, len(gd.fixed_groups) if hasattr(gd, 'fixed_groups') else len(_fixed)

def mt_label(l):        # recon label of a MUL-tree leaf: copies carry '*'
    return l.name.replace("*", "")

def gene_sp(l):
    return l.name.rsplit("_", 1)[-1]

# ---------------------------------------------------------------- families
def family_single(rng, stats, ex):
    st = SmrtTree(tree_obj=rand_tree([chr(97 + k) for k in range(rng.choice([4, 5, 6]))], rng))
    labels = [l.name for l in st.ete_tree.iter_leaves()]
    run_family("A", st, labels, rng, stats, ex, n_gene=rng.choice([4, 5, 6, 7]))

def family_multi(rng, stats, ex):
    st = nested_st(rng, rng.choice([1, 2]))
    labels = [l.name for l in st.ete_tree.iter_leaves()]
    run_family("B", st, labels, rng, stats, ex, n_gene=rng.choice([4, 5, 6]), multi_only=True)

def run_family(fam, st, labels, rng, stats, ex, n_gene, multi_only=False):
    cands = candidates(st)
    if multi_only:
        cands = [m for m in cands if len(m.hx_nodes) > 1] or cands
    for md in rng.sample(cands, min(6, len(cands))):
        R = Recon(md.mt.ete_tree, mt_label)
        c = 1 + len(md.hx_nodes)
        for _ in range(3):
            G = rand_gt(labels, rng, n_gene)
            b = R.brute(G, gene_sp)
            if b is None: continue
            stats[fam + "_cases"] += 1
            stats[fam + f"_c{c}"] += 1
            # closed form on one random allele map
            alpha = {l: rng.choice(R.by_label[gene_sp(l)]) for l in G.iter_leaves()}
            if closed_form(R, G, alpha) != R.cost(G, alpha): stats[fam + "_closedform_bad"] += 1
            for rule in (ENGINE_RULE, MAXIMAL_RULE):
                rn = "eng" if rule == ENGINE_RULE else "max"
                for pin in (True, False):
                    reg = NameRegistry()
                    s, counts, _ = engine(G, md, reg, rule, exact=True, pin=pin)
                    key = f"{fam}_exact_{rn}_{'pin' if pin else 'nopin'}"
                    stats[key + ("_ok" if s == b else "_BAD")] += 1
                    if s != b and len(ex) < 6:
                        ex.append(dict(fam=fam, key=key, mt=md.mt.ete_tree.write(format=9), G=G.write(format=9), engine=s, brute=b))
                    if rule == ENGINE_RULE and pin:
                        for n_states, cc, size in counts:
                            if n_states > 2 * cc - 1: stats[fam + "_states_over_2c-1"] += 1
                            stats[fam + "_units"] += 1
                    if rule == ENGINE_RULE and not pin:
                        s2, _, _ = engine(G, md, NameRegistry(), rule, exact=True, pin=False, gray=False)
                        if s2 != s: stats[fam + "_gray_vs_scan_BAD"] += 1
                # GRAMPA constant states: never below the optimum
                s_ne, _, _ = engine(G, md, NameRegistry(), rule, exact=False, pin=True)
                k = f"{fam}_grampa_{rn}"
                stats[k + ("_eq" if s_ne == b else ("_above" if s_ne > b else "_BELOW"))] += 1

def family_compound(rng, stats, ex):
    """Several events, pure-labelled: the glued-universe case. Copies get star tags."""
    st = nested_st(rng, rng.choice([2, 3]))
    T = st.ete_tree.copy()
    seen = Counter()
    for l in T.iter_leaves():                 # pure name + one '*' per earlier copy
        p = l.pure if hasattr(l, 'pure') and l.pure else l.name.split("|")[0]
        l.name = p + "*" * seen[p]; seen[p] += 1
    pure_labels = sorted(seen)
    dup = [p for p, k in seen.items() if k > 1]
    if not dup: return
    glued = SmrtTree(tree_obj=T)
    md = MulTree(mt=glued, h_clade=dup)
    R = Recon(T, mt_label)
    for _ in range(4):
        G = rand_gt(pure_labels, rng, rng.choice([4, 5, 6]))
        b = R.brute(G, gene_sp)
        if b is None: continue
        stats["C_cases"] += 1
        for rule in (ENGINE_RULE, MAXIMAL_RULE):
            rn = "eng" if rule == ENGINE_RULE else "max"
            s, _, _ = engine(G, md, NameRegistry(), rule, exact=True, pin=False)
            stats[f"C_exact_{rn}" + ("_ok" if s == b else "_BAD")] += 1
            if s != b and len(ex) < 8:
                ex.append(dict(fam="C", rule=rn, mt=T.write(format=9), G=G.write(format=9), engine=s, brute=b))
        # rescore.py as written: the glued tree keeps its '|' names, so each copy is its own label
        Tg = st.ete_tree.copy()
        Rg = Recon(Tg, lambda l: l.name)      # what build_target_map sees
        alpha = {}
        ok = True
        for l in G.iter_leaves():
            sp = gene_sp(l)
            if sp not in Rg.by_label: ok = False; break
            alpha[l] = Rg.by_label[sp][0]
        if ok:
            v = Rg.cost(G, alpha)
            stats["C_glued_names_" + ("eq" if v == b else ("above" if v > b else "BELOW"))] += 1

if __name__ == "__main__":
    rng = random.Random(int(sys.argv[1])); N = int(sys.argv[2])
    stats, ex = Counter(), []
    for i in range(N):
        family_single(rng, stats, ex)
        family_multi(rng, stats, ex)
        family_compound(rng, stats, ex)
    print(json.dumps(dict(sorted(stats.items()))))
    for e in ex: print("EX", json.dumps(e))
