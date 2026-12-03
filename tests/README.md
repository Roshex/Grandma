# Proof checks for "GRANDMA: formal statements and proofs"

Each script checks statements of the proofs document against an independent brute-force
reconciler and/or the production engine. Put this folder inside the GRANDMA repository
(so that `grampack` is one level up) or set `GRANDMA_ROOT` to the repository path.

| Script | Statements | Example |
|---|---|---|
| verify_engine.py | Lemma 0.4, Prop. 2.1, Thm. 2.3, Prop. 2.5, Cor. 2.6, Prop. 3.1, Thm. 6.3 | `python verify_engine.py 1 300` |
| pin_search.py | Thm. 2.7, Prop. 2.8, Thm. 4.2 (sweep vs pairwise) | `python pin_search.py 1 400` |
| pin_stress_c2.py | Thm. 2.7 (two copies, weighted) | `python pin_stress_c2.py 1 8` |
| counterexamples.py, find_c3.py | Prop. 2.8 examples | `python counterexamples.py` |
| pin_pipeline.py | Prop. 2.8 through the production path (cull + pairwise reconciler, sweep worker); point `GRANDMA_ROOT` at an older checkout to see the previous rule fail | `python pin_pipeline.py`, `python pin_pipeline.py 1 200` |
| verify_builder.py | Props. 1.2, 1.3 | `python verify_builder.py 1 300` |
| verify_glue.py | Prop. 6.2 (pass a folder of GRANDMA outputs whose parent holds st.tre) | `python verify_glue.py runs/` |
| count_check.py | Prop. 6.2, Mixed mode: final leaf counts vs the copies added by the best universe's events | `python count_check.py runs/mix1 runs/mix2` |
| verify_misc.py | Lemma 0.6, Prop. 6.1, Prop. 7.1, Prop. 8.1 | `python verify_misc.py` |

Theorem 5.5 is checked by `scripts/rectify_vs_model.py` in the repository.
