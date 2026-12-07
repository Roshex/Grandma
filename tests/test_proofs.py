"""Short runs of the standalone proof-check scripts in `tests/proofs/`.

The scripts themselves accept larger sizes for full verification, e.g.:
    python tests/proofs/verify_engine.py 1 300
"""
from __future__ import annotations

import json
import re
import sys

import pytest

from conftest import PROOFS, run

pytestmark = pytest.mark.slow


def script(name, *args):
    return run([sys.executable, PROOFS / name, *args], cwd=PROOFS).stdout


def stats_of(out: str) -> dict:
    """Extract the JSON line of counters printed by a proof script."""
    for line in out.splitlines():
        if line.startswith("{"):
            return json.loads(line)
    raise AssertionError(f"no counters in the output:\n{out[-2000:]}")


def weights_of(key: str):
    """'w51_max_pair_DIFF' -> (5, 1)."""
    m = re.search(r"w(\d)(\d)", key)
    return (int(m.group(1)), int(m.group(2))) if m else None


def test_engine_exact_vs_brute_force():
    """Lemma 0.4, Props. 2.1, 2.5, 3.1, Thm. 2.3, Cor. 2.6, Thm. 6.3 (verify_engine.py)."""
    stats = stats_of(script("verify_engine.py", "1", "15"))
    assert stats, "no cases"
    assert not [k for k in stats if k.endswith(("BAD", "bad", "BELOW"))], stats


def test_builder_counts():
    """Props. 1.2, 1.3: MUL-tree counts, soundness and completeness of the redundancy filter."""
    stats = stats_of(script("verify_builder.py", "1", "20"))
    assert stats.get("sound_ok") == 20 and not [k for k in stats if k.endswith("_BAD")], stats


def test_two_copy_pinning():
    """Thm. 2.7: pinning with two copies is exact whenever dup cost <= loss cost."""
    stats = stats_of(script("pin_stress_c2.py", "1", "2"))
    assert not [k for k in stats if "UNPINNED_DIFF" in k], stats
    for k in stats:
        if k.endswith("_DIFF"):
            dup, loss = weights_of(k)
            assert dup > loss, f"{k}: pinning lost at dup <= loss"


def test_pinning_through_the_production_path():
    """Prop. 2.8 through cull + pairwise reconciler and the sweep worker: equal to brute force."""
    out = script("pin_pipeline.py")
    for line in out.splitlines():
        nums = [float(x) for x in re.findall(r"(?:pipeline|sweep|pairwise|brute force) ([\d.]+)", line)]
        if nums:
            assert len(nums) > 1 and len(set(nums)) == 1, line
    stats = stats_of(script("pin_pipeline.py", "1", "40"))
    assert not [k for k in stats if k.endswith("_DIFF")], stats


def test_pin_search_and_counterexamples_run():
    """Exploratory: the unrestricted rule's counterexamples (Prop. 2.8) are expected here."""
    stats_of(script("pin_search.py", "1", "10"))
    assert "brute force" in script("counterexamples.py")


def test_nested_copy_placement():
    """Thm. 5.5: rectify places nested copies as the model nesting does (rectify_vs_model.py)."""
    stats = stats_of(script("rectify_vs_model.py", "1", "4"))
    assert stats["events"] > 0
    assert stats["new_mismatch"] == 0 and stats["new_unplaced"] == 0, stats
    assert stats["strict_internal_mismatch"] == 0, stats
    assert stats.get("absent_direct_bad", 0) == 0, stats


def test_misc_statements():
    """Lemma 0.6, Props. 6.1, 7.1, 8.1 (verify_misc.py)."""
    out = script("verify_misc.py")
    assert "0 violations" in out and "0 mismatches" in out and "0 triangle violations" in out, out


def test_cap_search_runs():
    """Exploratory search for gene trees whose cap metric grows with depth."""
    stats = stats_of(script("cap_search.py", "1", "10"))
    assert stats["trials"] == 10


def test_polytomy_solver_vs_brute_force():
    """Prop. 9.1: joint rooting and polytomy resolution reach the brute-force optimum over every
    rooted binary refinement (verify_polsolver.py)."""
    stats = stats_of(script("verify_polsolver.py", "1", "40"))
    assert stats["trials"] == 40 and stats["mismatch_BAD"] == 0, stats


def test_recovery_astar_vs_bfs():
    """Prop. 5.8: the prime-block A* reports exactly the minimum-graft backbones, and their graft
    count, of a plain breadth-first search over maximal peels (verify_recovery_astar.py)."""
    stats = stats_of(script("verify_recovery_astar.py", "1", "60"))
    assert stats["trees"] > 0 and stats["mismatch_BAD"] == 0, stats
