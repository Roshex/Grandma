# Tests

`pytest` (from the repository root) runs:

| File | What |
|---|---|
| test_cli.py | the command line and Python API on `data/example`: every search mode finds the true tree of `notw`, glue properties of the final trees, repair mode, MUL-tree input, the generator |
| test_runner.py | `scripts/runner.py`: a small experiment, its report, a SLURM script (not submitted) |
| test_rescore.py | exact re-scoring against brute force (Thm. 6.3), by enumeration and by the DP |
| test_review_fixes.py | the fixes and features since 2.6.4: engines and their agreement, DP scores, maps and routing (Props. 3.3, 3.4, 4.5), resume (Prop. 7.4), orthology (Prop. 8.2), text inputs, the generator's reproducibility |
| test_audit_fixes.py | regression tests for v2.6.6 audit fixes and upgrades: sweep/multi-MT `cull()` sync, lookahead depth-0 & descendant blocking, raw Newick `-g` & empty dir files, harmonic quota species counting, pickle archive unpack & store cleanup, logger `start_info`, `_equal_spacing`, generator unknown `h2`, mixed-mode `plot_metrics`, Windows `runner.py` liveness/RSS, Windows spawn guard parity, unified `use_dp` bit 16, adaptive `high_demand`, and exact PolytomySolver (`polsolver.py`) polytomy resolution |
| test_proofs.py | short runs of the proof-check scripts below, with the outcome each statement requires (marked `slow`: `pytest -m "not slow"` skips them) |

# Proof checks for "GRANDMA: formal statements and proofs"

Each script checks statements of the proofs document against an independent brute-force
reconciler and/or the production engine. They use the repository's `grandma` package (one level
up), or the checkout that `GRANDMA_ROOT` points to.

| Script | Statements | Example |
|---|---|---|
| verify_engine.py | Lemma 0.4, Prop. 2.1, Thm. 2.3, Prop. 2.5, Cor. 2.6, Prop. 3.1, Thm. 6.3 | `python tests/verify_engine.py 1 300` |
| pin_search.py | Thm. 2.7, Prop. 2.8, Thm. 4.2 (sweep vs pairwise) | `python tests/pin_search.py 1 400` |
| pin_stress_c2.py | Thm. 2.7 (two copies, weighted) | `python tests/pin_stress_c2.py 1 8` |
| counterexamples.py, find_c3.py | Prop. 2.8 examples | `python tests/counterexamples.py` |
| pin_pipeline.py | Prop. 2.8 through the production path (cull + pairwise reconciler, sweep worker); point `GRANDMA_ROOT` at an older checkout to see the previous rule fail | `python tests/pin_pipeline.py`, `python tests/pin_pipeline.py 1 200` |
| verify_builder.py | Props. 1.2, 1.3 | `python tests/verify_builder.py 1 300` |
| rectify_vs_model.py | Thm. 5.5 | `python tests/rectify_vs_model.py 1 50` |
| test_rescore.py | Thm. 6.3 (exact re-scoring) | `python tests/test_rescore.py 1 150` |
| verify_glue.py | Prop. 6.2 (pass a folder of GRANDMA outputs whose parent holds st.tre) | `python tests/verify_glue.py runs/` |
| count_check.py | Prop. 6.2, Mixed mode: final leaf counts vs the copies added by the best universe's events | `python tests/count_check.py runs/mix1 runs/mix2` |
| verify_misc.py | Lemma 0.6, Prop. 6.1, Prop. 7.1, Prop. 8.1 | `python tests/verify_misc.py` |
| cap_search.py | search for gene trees whose cap metric grows with depth | `python tests/cap_search.py 1 200` |
| cap_agree.py | Remark 2.9: the pairwise and sweep cap metrics agree, one-species donors included | `python tests/cap_agree.py 1 300` |
