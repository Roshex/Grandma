"""
Orthology of gene copies against the final MUL-tree (--orthologies), a post-processing step.

Every gene tree is reconciled with the final MUL-tree over ALL its allele maps (each gene
leaf may map to any copy of its species), by the exact dynamic programme of the proofs
(Prop. 3.3, here with every leaf free): inside tables give the most parsimonious cost, and
outside tables tell which events and which copies occur in SOME optimal map. A pair of
gene copies of the same species is then classified by the event at their most recent
common ancestor in the gene tree (Glover et al. 2016, as in GRAMPA):

  PARALOG    the ancestor is a duplication
  HOMEOLOG   the ancestor is a speciation at a MUL-tree node whose two subtrees hold
             different species sets: the split of the parental lineages of an
             allopolyploid
  OHNOLOG    the ancestor is a speciation at a MUL-tree node whose two subtrees hold the
             same species set: an autopolyploid whole-genome duplication
  SINGLE     the only gene of a species with several copies in the MUL-tree

Two gene copies of one species whose ancestor is a speciation always sit on different
copies, so these are all the cases. When the optimal maps disagree, the pair is
AMBIGUOUS(<the labels that occur>), and a leaf lists every copy it takes in some optimal map.

Outputs, in the run's output folder:
  <prefix>-orthologies.txt     one line per gene tree: number, MP score, number of optimal
                               maps, then 'gene1-gene2-LABEL' / 'gene-SINGLE' fields
  <prefix>-labeled-trees.txt   one line per gene tree: number, the tree with every leaf
                               renamed 'gene@copy' (copies as in final_single_label_form.tre)
"""
from pathlib import Path
from typing import Dict, List, Set, Tuple

from ete3 import TreeNode

from .models import SmrtTree, splitSpec

INF = float('inf')


class MulIndex:
    """The MUL-tree's nodes in preorder, with parents, depths, the leaves of each species and,
    for every internal node, whether its two subtrees hold the same species set."""

    def __init__(self, mul: SmrtTree):
        nodes = list(mul.ete_tree.traverse("preorder"))
        self.nodes = nodes
        idx = {n: i for i, n in enumerate(nodes)}
        self.parent = [idx[n.up] if n.up is not None else -1 for n in nodes]
        self.depth = [0] * len(nodes)
        for i, n in enumerate(nodes):
            if self.parent[i] >= 0:
                self.depth[i] = self.depth[self.parent[i]] + 1
        self.copies: Dict[str, List[int]] = {}
        species: List[Set[str]] = [set() for _ in nodes]
        for n in reversed(nodes):                       # children before parents
            i = idx[n]
            if n.is_leaf():
                sp = self.pure(n)
                self.copies.setdefault(sp, []).append(i)
                species[i] = {sp}
            else:
                for c in n.children:
                    species[i] |= species[idx[c]]
        self.auto = [len(n.children) == 2 and species[idx[n.children[0]]] == species[idx[n.children[1]]]
                     for n in nodes]

    @staticmethod
    def pure(leaf: TreeNode) -> str:
        p = getattr(leaf, 'pure', None)
        return p if p else SmrtTree.pure_str(leaf.name)

    def lca(self, a: int, b: int) -> int:
        dep, par = self.depth, self.parent
        while dep[a] > dep[b]:
            a = par[a]
        while dep[b] > dep[a]:
            b = par[b]
        while a != b:
            a, b = par[a], par[b]
        return a


def _event_cost(mi: MulIndex, x: int, y: int, dup_cost: float, loss_cost: float) -> Tuple[int, float]:
    """(image, cost) of a gene node whose children map to x and y - the engine's cost (core._scan)."""
    m = mi.lca(x, y)
    d = mi.depth[m]
    if m == x or m == y:
        c, l1, l2 = dup_cost, mi.depth[x] - d, mi.depth[y] - d
    else:
        c, l1, l2 = 0, mi.depth[x] - d - 1, mi.depth[y] - d - 1
    if l1 > 0:
        c += loss_cost * l1
    if l2 > 0:
        c += loss_cost * l2
    return m, c


class GeneOrthology:
    """Inside-outside reconciliation of one binary gene tree with the MUL-tree over every allele map."""

    def __init__(self, gt: TreeNode, mi: MulIndex, dup_cost: float, loss_cost: float):
        self.gt, self.mi = gt, mi
        post = list(gt.traverse("postorder"))
        inside: Dict[TreeNode, Dict[int, float]] = {}
        count: Dict[TreeNode, Dict[int, int]] = {}
        for u in post:
            if u.is_leaf():
                targets = mi.copies.get(splitSpec(u.name))
                if not targets:
                    raise ValueError(f"gene '{u.name}': species '{splitSpec(u.name)}' is not in the MUL-tree")
                inside[u] = {t: 0 for t in targets}
                count[u] = {t: 1 for t in targets}
                continue
            if len(u.children) != 2:
                raise ValueError("the gene tree is not binary")
            a, b = u.children
            tab: Dict[int, float] = {}
            cnt: Dict[int, int] = {}
            for x, kx in inside[a].items():
                for y, ky in inside[b].items():
                    m, c = _event_cost(mi, x, y, dup_cost, loss_cost)
                    tot = kx + ky + c
                    n = count[a][x] * count[b][y]
                    if tot < tab.get(m, INF):
                        tab[m], cnt[m] = tot, n
                    elif tot == tab[m]:
                        cnt[m] += n
            inside[u], count[u] = tab, cnt

        root = post[-1]
        pen = {m: (loss_cost * mi.depth[m] if loss_cost * mi.depth[m] > 0 else 0) for m in inside[root]}
        self.score = min(k + pen[m] for m, k in inside[root].items())
        self.n_maps = sum(count[root][m] for m, k in inside[root].items() if k + pen[m] == self.score)

        # outside[u][m]: least cost of everything outside u's subtree, given u maps to m
        outside: Dict[TreeNode, Dict[int, float]] = {root: pen}
        events: Dict[TreeNode, Set[Tuple[str, int]]] = {}
        for u in reversed(post):
            if u.is_leaf():
                continue
            a, b = u.children
            oa: Dict[int, float] = {}
            ob: Dict[int, float] = {}
            ev: Set[Tuple[str, int]] = set()
            for x, kx in inside[a].items():
                for y, ky in inside[b].items():
                    m, c = _event_cost(mi, x, y, dup_cost, loss_cost)
                    out_u = outside[u].get(m, INF)
                    if out_u + ky + c < oa.get(x, INF):
                        oa[x] = out_u + ky + c
                    if out_u + kx + c < ob.get(y, INF):
                        ob[y] = out_u + kx + c
                    if kx + ky + c + out_u == self.score:
                        ev.add(('dup' if m in (x, y) else 'spec', m))
            outside[a], outside[b], events[u] = oa, ob, ev
        self.events = events
        # the copies each leaf takes in some optimal map
        self.copies = {v: sorted(t for t in inside[v] if outside[v].get(t, INF) == self.score)
                       for v in post if v.is_leaf()}

    def label(self, u: TreeNode) -> str:
        names = set()
        for kind, m in self.events[u]:
            if kind == 'dup':
                names.add('PARALOG')
            else:
                names.add('OHNOLOG' if self.mi.auto[m] else 'HOMEOLOG')
        names = sorted(names)
        return names[0] if len(names) == 1 else f"AMBIGUOUS({'/'.join(names)})"

    def pair_fields(self) -> List[str]:
        """'g1-g2-LABEL' for every pair of genes of one species, 'g-SINGLE' for the only gene of
        a species with several copies in the MUL-tree; species in gene-tree leaf order."""
        by_sp: Dict[str, List[TreeNode]] = {}
        for leaf in self.gt.iter_leaves():
            by_sp.setdefault(splitSpec(leaf.name), []).append(leaf)
        out = []
        for sp, genes in by_sp.items():
            if len(genes) == 1:
                if len(self.mi.copies.get(sp, ())) > 1:
                    out.append(f"{genes[0].name}-SINGLE")
                continue
            for i in range(len(genes)):
                for j in range(i + 1, len(genes)):
                    u = self.gt.get_common_ancestor(genes[i], genes[j])
                    out.append(f"{genes[i].name}-{genes[j].name}-{self.label(u)}")
        return out

    def labeled_newick(self) -> str:
        t = self.gt.copy()
        for leaf, orig in zip(t.iter_leaves(), self.gt.iter_leaves()):
            leaf.name = orig.name + "@" + "/".join(self.mi.nodes[c].name for c in self.copies[orig])
        return t.write(format=9)


class OrthologyLabeler:
    @staticmethod
    def run(gene_trees: Dict[int, SmrtTree], final_tree: SmrtTree, weights: Tuple[float, float],
            out_dir: Path, prefix: str, logger=None) -> Tuple[Path, Path]:
        """Writes the two orthology files for `gene_trees` against `final_tree`; returns their paths."""
        dup_cost, loss_cost = weights
        mi = MulIndex(final_tree)
        orth_path = Path(out_dir) / f"{prefix}-orthologies.txt"
        lbl_path = Path(out_dir) / f"{prefix}-labeled-trees.txt"
        skipped = 0
        with open(orth_path, "w") as f_orth, open(lbl_path, "w") as f_lbl:
            f_orth.write(f"# Orthology of gene copies against the final MUL-tree, over every optimal allele map "
                         f"(duplication weight {dup_cost}, loss weight {loss_cost}).\n")
            f_orth.write(f"# MUL-tree (copies as named below): {final_tree.ete_tree.write(format=8)}\n")
            f_orth.write("# Columns: gene tree, MP score, number of optimal maps, then one field per pair of "
                         "genes of a species: gene1-gene2-PARALOG|HOMEOLOG|OHNOLOG|AMBIGUOUS(...), "
                         "or gene-SINGLE.\n")
            f_lbl.write("# Gene trees with every leaf renamed gene@copy (every copy it takes in some optimal map).\n")
            for g_num, gt in gene_trees.items():
                try:
                    go = GeneOrthology(gt.ete_tree, mi, dup_cost, loss_cost)
                except ValueError as e:
                    skipped += 1
                    f_orth.write(f"{g_num}\tSKIPPED: {e}\n")
                    continue
                f_orth.write("\t".join([str(g_num), f"{go.score:g}", str(go.n_maps)] + go.pair_fields()) + "\n")
                f_lbl.write(f"{g_num}\t{go.labeled_newick()}\n")
        if logger is not None and skipped:
            logger.log(f"Orthology: {skipped} gene tree(s) skipped (see {orth_path.name}).", 'w')
        return orth_path, lbl_path
