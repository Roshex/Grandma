# Tests

`pytest` (from the repository root) runs the domain-organized test suite (and `pytest -m "not slow"` skips the standalone proof-script wrappers):

| File | Block Covered |
|---|---|
| `conftest.py` | Shared fixtures (`example_runs`), fast in-process `grandma()` runner, subprocess `grandma_cli()` smoke helper, and canonical tree/score utilities |
| `test_engines.py` | Reconciliation engines & scoring math: `mswdp` (Thms. 4.6-4.8, Prop. 4.9), `routed` / `dp` / `sw-dp` / `sw-pw` / `pw` / `grampa` agreement, DP scoring & canonical map parity (Props. 3.3, 3.4, 4.5), two-phase routing, adaptive high-demand fallback, cap metrics, workload & Windows spawn guards, `rescore` exactness (Thm. 6.3), and `compound_additivity` |
| `test_search_and_modes.py` | CLI & Python API (`--version`, unknown mode, `repair`, `single`/`serial`/`split`/`mixed`), glue properties (Prop. 6.2), beam search & lookahead pruning, checkpointing & `--start` resume (Prop. 7.4), text/ploidy/quota input parsing, pickle archiving, logger formatting, and `WorkPool` worker import hygiene |
| `test_tree_ops.py` | Polytomy resolution & joint rooting (`polsolver.py`, Prop. 9.1), MUL-tree recovery (`recover.py`, prime-block A*, beam fallback, `--recover-peels min/all`, Prop. 5.8), eNewick `#H` serialization & round-trip, `--assess-backbone`, and orthology labeling (`orthology.py`, Prop. 8.2) |
| `test_tools_and_reports.py` | Dataset generator (`--generate`, reproducibility, batch continuation, `run_finished`), flow plotting, `scripts/runner.py` (local runs, report, SLURM dry-run, TOML groups, post-run report scripts, Windows liveness/RSS), and `scripts/engine_*_report.py` |
| `test_proofs.py` | Short `@pytest.mark.slow` wrappers around the standalone proof-check scripts in `tests/proofs/` |

# Proof checks (`tests/proofs/`)

Each script in `tests/proofs/` checks statements of "GRANDMA: formal statements and proofs" against an independent brute-force reconciler and/or the production engine. They use the repository's `grandma` package (two levels up), or the checkout that `GRANDMA_ROOT` points to.

| Script | Statements | Example |
|---|---|---|
| `proofs/verify_engine.py` | Lemma 0.4, Prop. 2.1, Thm. 2.3, Prop. 2.5, Cor. 2.6, Prop. 3.1, Thm. 6.3 | `python tests/proofs/verify_engine.py 1 300` |
| `proofs/pin_search.py` | Thm. 2.7, Prop. 2.8, Thm. 4.2 (sweep vs pairwise) | `python tests/proofs/pin_search.py 1 400` |
| `proofs/pin_stress_c2.py` | Thm. 2.7 (two copies, weighted) | `python tests/proofs/pin_stress_c2.py 1 8` |
| `proofs/counterexamples.py`, `proofs/find_c3.py` | Prop. 2.8 examples | `python tests/proofs/counterexamples.py` |
| `proofs/pin_pipeline.py` | Prop. 2.8 through the production path (cull + pairwise reconciler, sweep worker) | `python tests/proofs/pin_pipeline.py 1 200` |
| `proofs/verify_builder.py` | Props. 1.2, 1.3 | `python tests/proofs/verify_builder.py 1 300` |
| `proofs/rectify_vs_model.py` | Thm. 5.5 | `python tests/proofs/rectify_vs_model.py 1 50` |
| `proofs/verify_rescore.py` | Thm. 6.3 (exact re-scoring) | `python tests/proofs/verify_rescore.py 1 150` |
| `proofs/verify_glue.py` | Prop. 6.2 (pass a folder of GRANDMA outputs whose parent holds `st.tre`) | `python tests/proofs/verify_glue.py runs/` |
| `proofs/count_check.py` | Prop. 6.2, Mixed mode: final leaf counts vs the copies added by the best universe's events | `python tests/proofs/count_check.py runs/mix1 runs/mix2` |
| `proofs/verify_misc.py` | Lemma 0.6, Prop. 6.1, Prop. 7.1, Prop. 8.1 | `python tests/proofs/verify_misc.py` |
| `proofs/cap_search.py` | Search for gene trees whose cap metric grows with depth | `python tests/proofs/cap_search.py 1 200` |
| `proofs/cap_agree.py` | Remark 2.9: the pairwise and sweep cap metrics agree, one-species donors included | `python tests/proofs/cap_agree.py 1 300` |
| `proofs/verify_polsolver.py` | Prop. 9.1: joint rooting and polytomy resolution against every rooted binary refinement | `python tests/proofs/verify_polsolver.py 1 300` |
| `proofs/verify_recovery_astar.py` | Prop. 5.8: the prime-block A* against a breadth-first search over maximal peels | `python tests/proofs/verify_recovery_astar.py 1 400` |
