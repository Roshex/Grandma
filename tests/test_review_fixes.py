"""Regression tests for the fixes and features of the 2.6.5 review."""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from ete3 import Tree

from conftest import EXAMPLE, canon_file, env, grandma, run

from grandma.config import TaskConfig
from grandma.core import (ENGINE_RULE, MAXIMAL_RULE, compute_groups, compute_units, group_units,
                          sweep_engine)
from grandma.logger import GranLogger
from grandma.models import MulTree, NameRegistry, SmrtTree
from grandma.ops import MulTreeManager

LOG = GranLogger.dummy()


def _rand_tree(labels, rng):
    nodes = [Tree(name=l) for l in labels]
    while len(nodes) > 1:
        a, b = rng.sample(range(len(nodes)), 2)
        p = Tree()
        p.add_child(nodes[a])
        p.add_child(nodes[b])
        nodes = [n for k, n in enumerate(nodes) if k not in (a, b)] + [p]
    return nodes[0]


def _gene_tree(labels, rng, reg):
    t = _rand_tree(labels, rng)
    for k, nd in enumerate(n for n in t.traverse("postorder") if not n.is_leaf()):
        nd.name = f"<{k + 1}>"
    g = SmrtTree(tree_obj=t)
    g.make_flat(reg)
    return g


def _candidates(st):
    tcf = TaskConfig(st=st, gts=None, output_dir=Path(tempfile.gettempdir()) / "review_fixes", mode="single")
    mts, *_ = MulTreeManager(tcf, st, LOG).index(nesting="model", strict_constraint=False,
                                                 allow_redundant_mts=False)
    return {k: v for k, v in mts.items() if k != 0}


def test_ploidy_file_with_blank_lines(tmp_path):
    """A blank line in the ploidy file raised IndexError (parts[0] tested before emptiness)."""
    from grandma.ops import MulTreeManager as M
    st = SmrtTree(newick="((a,b),(c,d));", frmt=1)
    f = tmp_path / "ploidies.txt"
    f.write_text("# comment\n\na 2\n\n   \nc 4\n")
    assert M._parse_ploidy_file(str(f), st, LOG) == {"a": 2, "c": 4}


def test_one_leaf_donor_clade_is_found():
    """ete3 returns the root as the common ancestor of ONE node, so a one-species donor
    clade had no sisters and was never pinned (GRAMPA pins it)."""
    mul = MulTree(mt=SmrtTree(newick="((a,(b,y*)),(c,(d,y)));", frmt=1), h_clade=["y"])
    node = MulTree._find_node_by_clade(mul.mt, {"y"})
    assert node is not None and node.name == "y"
    assert MulTree._find_node_by_clade(mul.mt, {"y*"}).name == "y*"


def test_cap_metric_pairwise_equals_sweep():
    """Per candidate MUL-tree and gene tree, the pairwise cap metric (compute_groups + sisters)
    equals the sweep's (compute_units + pin_states), one-leaf donors included."""
    rng = random.Random(3)
    checked = singles = 0
    for _ in range(25):
        sp = [chr(97 + k) for k in range(rng.randint(3, 6))]
        st = SmrtTree(tree_obj=_rand_tree(sp, rng))
        mts = _candidates(st)
        reg = NameRegistry()
        st.make_lca(reg)
        st_flat = st.flat_tree
        n2id = st_flat.name_id_to_node_id
        sw = sweep_engine(st_flat, 1, 1)
        gts = [_gene_tree([f"{i}_{rng.choice(sp)}" for i in range(rng.randint(3, 9))], rng, reg)
               for _ in range(3)]
        for md in mts.values():
            if len(md.hx_nodes) != 1:
                continue
            h = n2id.get(reg.find_id(st.pure_str(md.h1_node.name)))
            t = n2id.get(reg.find_id(st.pure_str(md.mt.get_sis(md.hx_nodes[0]).name)))
            assert h is not None and t is not None
            clade = {st_flat.node_to_name_id[v] for v in sw._clade_leaves(st_flat, h)}
            h1s, hxs = md.get_sister_clades()
            for g in gts:
                n_pw = len(compute_groups(g, md, reg, h1s, hxs, rule=ENGINE_RULE).ambiguous_groups)
                units = compute_units(g.flat_tree, clade, rule=ENGINE_RULE)
                n_sw = sw.pin_states(g.flat_tree, h, units, st_flat, [t])[1][t] if units else 0
                assert n_pw == n_sw, (st.ete_tree.write(format=9), md.mt.ete_tree.write(format=9),
                                      g.ete_tree.write(format=9))
                checked += 1
                singles += len(clade) == 1
    assert checked > 1000 and singles > 100


def test_group_units_reuse_is_exact():
    """The collapse reuses group_units across the targets of one donor clade: identical GroupData."""
    rng = random.Random(5)
    n = 0
    for _ in range(15):
        sp = [chr(97 + k) for k in range(rng.randint(3, 6))]
        st = SmrtTree(tree_obj=_rand_tree(sp, rng))
        mts = _candidates(st)
        reg = NameRegistry()
        st.make_lca(reg)
        gts = [_gene_tree([f"{i}_{rng.choice(sp)}" for i in range(rng.randint(3, 9))], rng, reg)
               for _ in range(3)]
        cache = {}
        for md in mts.values():
            h1s, hxs = md.get_sister_clades()
            for gi, g in enumerate(gts):
                for rule in (ENGINE_RULE, MAXIMAL_RULE):
                    key = (frozenset(md.h_clade), gi, rule)
                    if key not in cache:
                        cache[key] = group_units(g, md.h_clade, reg, rule)
                    a = compute_groups(g, md, reg, h1s, hxs, rule=rule)
                    b = compute_groups(g, md, reg, h1s, hxs, rule=rule, units=cache[key])
                    assert (a.ambiguous_groups, a.fixed_groups) == (b.ambiguous_groups, b.fixed_groups)
                    n += 1
    assert n > 1000


def test_sweep_workload_guard_counts_unpinned_units(monkeypatch):
    """With dup > loss the sweep enumerates pinned units too (pinning is not exact), so its
    workload guard must count them, as the pairwise guard does."""
    import grandma.ops as ops
    from grandma.models import splitSpec
    monkeypatch.setattr(ops, "MAX_LG_COMB", 2)
    st = SmrtTree(newick="((a,b),(c,(d,y)));", frmt=1)
    reg = NameRegistry()
    st.make_lca(reg)
    st_flat = st.flat_tree
    n2id = st_flat.name_id_to_node_id
    # three y units: one beside b (pinned to the graft on b), two beside d (pinned to y)
    g = SmrtTree(newick="((1_a,(1_b,1_y)),(1_c,((1_d,2_y),(2_d,3_y))));", frmt=1)
    g.make_flat(reg)
    h, t = n2id[reg.find_id("y")], n2id[reg.find_id("b")]
    sig = b"g"
    state = {'st_flat': st_flat, 'flats_by_sig': {sig: g.flat_tree},
             'clade_ids': {"y": {reg.find_id("y")}}, 'valid_t': {"y": [t]}, 'group_cap': 99,
             'rule': ENGINE_RULE, 'cap_by_work': False, 'use_exact': False}
    assert ops._sweep_filter_task(dict(state, weights=(1, 1)), ("y", h)) == []   # pinned: 2^0
    with pytest.raises(RuntimeError, match="MAX_LG_COMB"):
        ops._sweep_filter_task(dict(state, weights=(2, 1)), ("y", h))           # unpinned: 2^3


def test_orthologies_output(tmp_path):
    """--orthologies classifies the gene copies of every input gene tree against the final MUL-tree."""
    d = EXAMPLE / "semi"
    out = tmp_path / "o"
    grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", out, "-m", "serial", "-i", "3",
            "--optim", "15", "-v", "0", "--orthologies")
    lines = [l for l in (out / "grandma-orthologies.txt").read_text().splitlines() if not l.startswith("#")]
    assert len(lines) == len([l for l in (d / "gene_trees.tre").read_text().split() if l.strip()])
    # gene tree 0: the y and z copies sit under the y-z graft (an allopolyploid split)
    assert "1_y-2_y-HOMEOLOG" in lines[0].split("\t") and "1_z-2_z-HOMEOLOG" in lines[0].split("\t")
    assert (out / "grandma-labeled-trees.txt").read_text().count("@") > 0


def test_orthology_dp_equals_brute_force():
    """The orthology DP (every leaf free) against every allele map: score, number of optimal maps,
    the events of every gene node and the copies of every leaf over the optimal maps."""
    import itertools
    import verify_engine as V
    from grandma.models import splitSpec
    from grandma.orthology import MulIndex, GeneOrthology, _event_cost
    rng = random.Random(1)
    checked = 0
    for _ in range(6):
        st = V.nested_st(rng, rng.choice([0, 1]))
        labels = sorted({l.name.replace('*', '').split('|')[0] for l in st.ete_tree.iter_leaves()})
        for md in V.candidates(st):
            mi = MulIndex(md.mt)
            g = V.rand_gt(labels, rng, rng.randint(2, 7))
            leaves, post = list(g.iter_leaves()), list(g.traverse("postorder"))
            opts = [mi.copies[splitSpec(l.name)] for l in leaves]
            best, maps = float('inf'), []
            for combo in itertools.product(*opts):
                img, cost, ev = dict(zip(leaves, combo)), 0, {}
                for u in post:
                    if not u.is_leaf():
                        a, b = u.children
                        m, c = _event_cost(mi, img[a], img[b], 1, 1)
                        img[u], cost, ev[u] = m, cost + c, ('dup' if m in (img[a], img[b]) else 'spec', m)
                cost += mi.depth[img[post[-1]]]
                if cost < best:
                    best, maps = cost, [(img, ev)]
                elif cost == best:
                    maps.append((img, ev))
            go = GeneOrthology(g, mi, 1, 1)
            assert (go.score, go.n_maps) == (best, len(maps))
            for u in post:
                if u.is_leaf():
                    assert go.copies[u] == sorted({im[u] for im, _ in maps})
                else:
                    assert go.events[u] == {e[u] for _, e in maps}
            checked += 1
    assert checked > 50


def test_dp_scores_equal_the_enumeration():
    """reconcile_dp (--optim bit 16) gives the enumeration's score: both state modes, both rules,
    pinned and unpinned units, several weights."""
    import verify_engine as V
    from grandma.core import PairwiseRecon, unpinned_groups
    rng = random.Random(2)
    n = 0
    for _ in range(5):
        st = V.nested_st(rng, rng.choice([0, 1]))
        labels = sorted({l.name.replace('*', '').split('|')[0] for l in st.ete_tree.iter_leaves()})
        for md in V.candidates(st):
            reg = NameRegistry()
            md.mt.make_lca(reg)
            h1s, hxs = md.get_sister_clades()
            gt = SmrtTree(tree_obj=V.rand_gt(labels, rng, rng.randint(2, 12)))
            gt.make_flat(reg)
            for cd, cl in ((1, 1), (3, 1), (1, 2)):
                pr = PairwiseRecon(cd, cl, True)
                tmap = pr.build_target_map(md.mt.flat_tree, reg)
                for exact, rule in ((False, ENGINE_RULE), (True, ENGINE_RULE), (True, MAXIMAL_RULE)):
                    gd = compute_groups(gt, md, reg, h1s, hxs, rule=rule)
                    for g2 in (gd, unpinned_groups(gd)):
                        e = pr.reconcile_permutation(gt.flat_tree, md.mt.flat_tree, None, g2, tmap, use_exact=exact)[0]
                        assert pr.reconcile_dp(gt.flat_tree, md.mt.flat_tree, g2, tmap, use_exact=exact) == e
                        n += 1
    assert n > 1000


def test_dp_bit_gives_the_same_run(tmp_path):
    """--optim 3 + 16 and 11 + 16 write the exact scores of --optim 3 and 11, and --optim 27
    (bit 16 ON) writes the same canonical DP detailed maps as -e dp."""
    d = EXAMPLE / "full"
    for base in (3, 11):
        for o in (base, base + 16):
            grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", tmp_path / f"o{o}",
                    "-m", "single", "--optim", str(o), "-v", "0")
        assert (tmp_path / f"o{base}" / "grandma-scores.txt").read_text() == (
            tmp_path / f"o{base + 16}" / "grandma-scores.txt").read_text()
    grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", tmp_path / "dp",
            "-m", "single", "-e", "dp", "-v", "0")
    for f in ("grandma-scores.txt", "grandma-detailed.txt"):
        assert (tmp_path / "o27" / f).read_text() == (tmp_path / "dp" / f).read_text()


def test_dp_maps_equal_the_enumeration():
    """reconcile_dp_map gives the enumeration's score, its canonical map alpha* (the least under
    map_order_key, with the same events) and the number of tied maps: both state modes, both
    rules, pinned and unpinned units, several weights."""
    import verify_engine as V
    from grandma.core import PairwiseRecon, map_order_key, unpinned_groups
    rng = random.Random(5)
    n = 0
    for _ in range(4):
        st = V.nested_st(rng, rng.choice([0, 1]))
        labels = sorted({l.name.replace('*', '').split('|')[0] for l in st.ete_tree.iter_leaves()})
        for md in V.candidates(st):
            reg = NameRegistry()
            md.mt.make_lca(reg)
            h1s, hxs = md.get_sister_clades()
            g = V.rand_gt(labels, rng, rng.randint(2, 10))
            for k, nd in enumerate(x for x in g.traverse("postorder") if not x.is_leaf()):
                nd.name = f"<{k + 1}>"
            gt = SmrtTree(tree_obj=g)
            gt.make_flat(reg)
            for cd, cl in ((1, 1), (3, 1), (1, 2)):
                pr = PairwiseRecon(cd, cl, True)
                tmap = pr.build_target_map(md.mt.flat_tree, reg)
                for exact, rule in ((False, ENGINE_RULE), (True, MAXIMAL_RULE)):
                    gd = compute_groups(gt, md, reg, h1s, hxs, rule=rule)
                    for g2 in (gd, unpinned_groups(gd)):
                        e, maps = pr.reconcile_permutation(gt.flat_tree, md.mt.flat_tree, reg, g2, tmap,
                                                           retmap=True, use_exact=exact)
                        d, alpha, n_opt = pr.reconcile_dp_map(gt.flat_tree, md.mt.flat_tree, reg, g2, tmap,
                                                              use_exact=exact)
                        first = min(maps, key=map_order_key)
                        assert d == e and n_opt == len(maps)
                        assert map_order_key(alpha) == map_order_key(first)
                        assert (alpha.dups, alpha.losses) == (first.dups, first.losses)
                        n += 1
    assert n > 300


def _scores(path):
    """(candidate, score) pairs of a scores file, in a fixed order."""
    rows = [l.split("\t") for l in (Path(path) / "grandma-scores.txt").read_text().splitlines()]
    return sorted((r[0], r[3]) for r in rows if r[0].strip().isdigit())


def test_engines_agree(tmp_path):
    """default (=mswdp), routed, dp, sw-dp, sw-pw and pw give the same scores; default/mswdp, routed,
    dp and sw-dp give the same maps (alpha* and the count), and grampa is --optim 3, GRAMPA's pathway."""
    d = EXAMPLE / "full"
    for name, opts in (("default", []), ("mswdp", ["-e", "mswdp"]), ("routed", ["-e", "routed"]),
                       ("dp", ["-e", "dp"]), ("sw-dp", ["-e", "sw-dp"]), ("sw-pw", ["-e", "sw-pw"]),
                       ("pw", ["-e", "pw"]), ("grampa", ["-e", "grampa"]), ("o3", ["--optim", "3"])):
        grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", tmp_path / name,
                "-m", "single", "-v", "0", *opts)
    for name in ("mswdp", "routed", "dp", "sw-dp", "sw-pw", "pw"):
        assert _scores(tmp_path / name) == _scores(tmp_path / "default"), name
    det = lambda n: (tmp_path / n / "grandma-detailed.txt").read_text()
    assert det("default") == det("mswdp") == det("routed") == det("dp") == det("sw-dp")
    for f in ("grandma-scores.txt", "grandma-detailed.txt"):
        assert (tmp_path / "grampa" / f).read_text() == (tmp_path / "o3" / f).read_text()


_PATCHED_RUN = """
import sys, grandma.ops as ops, grandma.reconcile as rec
route, enum = sys.argv[1], float(sys.argv[2])
original = ops.GeneTreeManager.route_by_sweep_work
def forced(self, gts, *a, **k):          # the real routing runs (and flattens), its answer is replaced
    original(self, gts, *a, **k)
    return {g for g in gts if g % 2} if route == "odd" else set(gts)
ops.GeneTreeManager.route_by_sweep_work = forced
rec.AUTO_ENUM_WORK = enum
from grandma.main import main
main(sys.argv[3:])
"""


@pytest.mark.parametrize("route, enum", [("odd", 5.0), ("all", -1.0), ("all", 1e9)])
def test_auto_routing_is_exact(tmp_path, route, enum):
    """Engine routed writes the same scores and maps however its gene trees are split between the
    sweep and the DP, and however its pairs are split between enumeration and the DP."""
    d = "semi"
    args = ["-s", EXAMPLE / d / "species_tree.tre", "-g", EXAMPLE / d / "gene_trees.tre",
            "-m", "single", "-e", "routed", "-v", "0"]
    grandma(*args, "-o", tmp_path / "ref")
    run([sys.executable, "-c", _PATCHED_RUN, route, enum, *args, "-o", tmp_path / "patched"])
    log = (tmp_path / "patched" / "grandma.log").read_text()
    assert "heavy MUL-trees built" in log          # the DP part ran
    for f in ("grandma-scores.txt", "grandma-detailed.txt"):
        assert (tmp_path / "patched" / f).read_text() == (tmp_path / "ref" / f).read_text(), f


def test_text_inputs_and_their_resume(tmp_path):
    """-s as Newick text and -x as ploidy text give the run of the same inputs as files, and the
    run resumes from its log with both kept as text (2.6.5 read them back as paths)."""
    import shutil
    d = EXAMPLE / "notw"
    (tmp_path / "ploidy.txt").write_text("a 1\nb 1\n# comment\nc 1\n")
    common = ["-g", d / "gene_trees.tre", "-m", "serial", "-i", "2", "-v", "0"]
    grandma("-s", d / "species_tree.tre", "-x", tmp_path / "ploidy.txt", "-o", tmp_path / "files", *common)
    grandma("-s", (d / "species_tree.tre").read_text().strip(), "-x", "a 1\nb 1\n# comment\nc 1",
            "-o", tmp_path / "text", *common)
    for f in RESUMED_FILES:
        assert (tmp_path / "text" / f).read_text() == (tmp_path / "files" / f).read_text(), f
    shutil.copytree(tmp_path / "text", tmp_path / "again")
    assert _run("-o", tmp_path / "again", "--start", 1, "-v", "0").returncode == 0
    for f in RESUMED_FILES:
        assert (tmp_path / "again" / f).read_text() == (tmp_path / "text" / f).read_text(), f


def test_logged_command_reads_back():
    """logger.command_line keeps the command on one line, and split_command_line inverts it."""
    from grandma.logger import command_line, split_command_line
    rng = random.Random(3)
    cases = [["grandma", "-x", "a 1\nb 2", "-s", "((a,b),c);", "-o", "x y"]]
    cases += [["p"] + ["".join(rng.choice("ab '\"\\$\n\t;()") for _ in range(rng.randint(0, 6)))
                       for _ in range(rng.randint(1, 4))] for _ in range(2000)]
    for c in cases:
        line = command_line(c)
        assert "\n" not in line and split_command_line(line) == c, c


def test_generator_is_reproducible(tmp_path):
    """Generated datasets depend on --seed and the dataset's name only."""
    plan = {"task": "g", "n": 6, "rates": {"h_err": 0.2, "dup_err": 0.05, "loss_err": 0.05},
            "datasets": {"one": [["<2>", "b"]], "two": [["<2>", "b"]]}}
    cfg = tmp_path / "gen.json"
    cfg.write_text(__import__("json").dumps(plan))
    st = EXAMPLE / "none" / "species_tree.tre"
    for out, seed in (("a", "42"), ("b", "42"), ("c", "7")):
        grandma("-s", st, "--generate", cfg, "-o", tmp_path / out, "--seed", seed, "-v", "0")
    gt = lambda out, ds: (tmp_path / out / ds / "gene_trees.tre").read_text()
    assert gt("a", "one") == gt("b", "one") and gt("a", "two") == gt("b", "two")
    assert gt("a", "one") != gt("c", "one")


# --- Resuming ------------------------------------------------------------------------------

RESUMED_FILES = ("final_multree.tre", "final_single_label_form.tre", "final_enriched_newick.tre", "history.json")
BEAM_FILES = ("best_history.json", "beam_tracker.json")


def _run(*args):
    return subprocess.run([sys.executable, "-m", "grandma", *map(str, args)], env=env(),
                          capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("ds, mode", [("semi", ["-m", "serial", "-i", "4"]),
                                      ("inpd", ["-m", "split", "-i", "4", "-n", "2"]),
                                      ("semi", ["-m", "mixed-1", "-i", "4", "-n", "2"])])
def test_resume_reproduces_the_uninterrupted_run(tmp_path, ds, mode):
    """--start N from every saved frontier, and --start auto after the run lost its later depths,
    give the files of the uninterrupted run."""
    import shutil
    d = EXAMPLE / ds
    full = tmp_path / "full"
    grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", full, *mode, "--optim", "15", "-v", "0")
    is_beam = "-n" in mode
    expected_files = RESUMED_FILES + (BEAM_FILES if is_beam else ())
    if not is_beam:
        for bf in BEAM_FILES:
            assert not (full / bf).exists(), f"beam file {bf} should not be written when beam is off"
    saved = sorted(int(p.stem.split("_")[1]) for p in (full / "checkpoints").glob("frontier_*.pkl"))
    assert saved and saved[0] == 1
    for n in saved:
        again = tmp_path / f"s{n}"
        shutil.copytree(full, again)
        assert _run("-o", again, "--start", n, "-v", "0").returncode == 0
        for f in expected_files:
            assert (again / f).read_text() == (full / f).read_text(), (n, f)
    # an interrupted run: the depths after frontier 1 never finished
    cut = tmp_path / "cut"
    shutil.copytree(full, cut)
    for p in (cut / "checkpoints").glob("frontier_*.pkl"):
        if p.name != "frontier_1.pkl":
            p.unlink()
    for f in ("final_multree.tre", "final_single_label_form.tre", "final_enriched_newick.tre"):
        (cut / f).unlink()
    assert _run("-o", cut, "--start", "auto", "-v", "0").returncode == 0
    for f in expected_files:
        assert (cut / f).read_text() == (full / f).read_text(), f


def test_previous_run_needs_start(tmp_path):
    """Without --start a previous run stops the program (a warning, not an error, in its log);
    --start auto on a finished run does nothing; --overwrite starts over."""
    d = EXAMPLE / "notw"
    out = tmp_path / "o"
    args = ["-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", out, "-m", "serial", "-i", "2",
            "--optim", "15", "-v", "0"]
    grandma(*args)
    final = (out / "final_multree.tre").read_text()
    res = _run(*args)
    assert res.returncode == 2 and "holds a previous run" in res.stderr
    log = (out / "grandma.log").read_text()
    assert "FATAL" not in log and "holds a previous run" in log
    assert _run(*args, "--start", "auto").returncode == 0
    assert "complete: nothing to resume" in (out / "grandma.log").read_text()
    assert _run(*args, "--overwrite").returncode == 0
    assert (out / "final_multree.tre").read_text() == final
    assert (out / "grandma.log").read_text().count("Welcome to GRANDMA") == 1     # started over


def test_resume_uses_the_original_settings(tmp_path):
    """A resumed run reads its settings from the log; a differing option is reported, not used."""
    import shutil
    d = EXAMPLE / "full"
    full = tmp_path / "full"
    grandma("-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-o", full, "-m", "serial", "-i", "3",
            "-n", "2", "--optim", "15", "-v", "0")
    again = tmp_path / "again"
    shutil.copytree(full, again)
    assert _run("-o", again, "--start", "1", "-n", "5", "-v", "0").returncode == 0
    assert "--n-best 5 differs from the original run (2)" in (again / "grandma.log").read_text()
    assert (again / "final_multree.tre").read_text() == (full / "final_multree.tre").read_text()


def test_split_starts_over_with_start_0(tmp_path):
    """--start 0 over a shallower split run is a fresh run (2.6.4 silently kept the old frontier)."""
    d = EXAMPLE / "semi"
    common = ["-s", d / "species_tree.tre", "-g", d / "gene_trees.tre", "-m", "split", "--optim", "15", "-v", "0"]
    grandma(*common, "-o", tmp_path / "fresh", "-i", "3")
    grandma(*common, "-o", tmp_path / "again", "-i", "1")
    grandma(*common, "-o", tmp_path / "again", "-i", "3", "--start", "0")
    assert (canon_file(tmp_path / "again" / "final_multree.tre")
            == canon_file(tmp_path / "fresh" / "final_multree.tre"))
