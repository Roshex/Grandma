"""G1-G3 on every final tree produced in this session: unique names; pure names form a MUL-tree over the
original taxa; deleting suffixed copies and suppressing unary nodes returns the input species tree."""
import os, sys, glob, json, re
from pathlib import Path
from collections import Counter
from ete3 import Tree
import os; sys.path.insert(0, os.environ.get("GRANDMA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

def canon(t):
    def rec(n):
        return n.name if n.is_leaf() else "(" + ",".join(sorted(rec(c) for c in n.children)) + ")"
    return rec(t)

def mode_of(log):
    m = re.search(r"called as:.*?-m (\S+)", log)
    return m.group(1) if m else "single"

stats, bad = Counter(), []
for f in sorted(glob.glob(os.path.join(sys.argv[1] if len(sys.argv) > 1 else ".", "**/final_single_label_form.tre"), recursive=True)):
    d = Path(f).parent
    st_file = d.parent / "st.tre"
    if not st_file.exists():
        continue
    log = (d / "grandma.log").read_text() if (d / "grandma.log").exists() else ""
    mode = mode_of(log).split("-")[0]
    S0 = Tree(st_file.read_text().strip(), format=1)
    T = Tree(Path(f).read_text().strip(), format=1)
    names = [n.name for n in T.traverse() if n.name]
    g1 = len(names) == len(set(names)) and all(n.name for n in T.iter_leaves())
    pures = {n.name.split("|")[0] for n in T.iter_leaves()}
    g2 = pures == set(S0.get_leaf_names())
    R = T.copy()
    keep = [l for l in R.get_leaves() if "|" not in l.name]
    R.prune(keep)                                       # induced topology on the bare names, unary suppressed
    g3 = canon(R) == canon(S0)
    stats[mode + "_runs"] += 1
    for k, ok in (("G1", g1), ("G2", g2), ("G3", g3)):
        stats[f"{mode}_{k}_" + ("ok" if ok else "BAD")] += 1
        if not ok and len(bad) < 6:
            bad.append((k, str(d)))
print(json.dumps(dict(sorted(stats.items()))))
for b in bad: print("BAD", b)
