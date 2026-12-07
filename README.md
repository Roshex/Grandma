# GRANDMA 👵

**G**ene-tree **R**econciliation **A**lgorithms for **N**ested **D**etection of **M**ultiple **A**llopolyploidizations

[![tests](https://github.com/Roshex/Grandma/actions/workflows/tests.yml/badge.svg)](https://github.com/Roshex/Grandma/actions/workflows/tests.yml)

GRANDMA is a highly optimized, modern Python reimplementation and iterative expansion of the classic GRAMPA algorithm (https://github.com/gwct/grampa). It reconciles large sets of gene trees against a species tree to infer polyploidization events (allopolyploid hybridizations and whole-genome duplications) under maximum parsimony, using multi-labelled trees (MUL-trees).

By using flattened array-based tree structures and O(1) lowest-common-ancestor lookups, GRANDMA reduces storage and runs much faster than the original implementation. This efficiency moves it from a single-event inference tool to an engine for iterative searches across complex histories with several, possibly nested, events.

## ✨ Key features

* **Fast reconciliation:** a re-engineered core using range-minimum queries, Euler tours and integer sparse tables avoids the overhead of regex, string parsing and naive tree traversals. ETE3 is used for topological operations, through dedicated wrappers that bypass its traversal bottlenecks.
* **Iterative discovery modes:** where GRAMPA infers a single event, GRANDMA iteratively discovers several nested or independent events with its serial, split or mixed search.
* **Branching search with lookahead:** optionally explore several MUL-trees at each depth instead of greedily keeping the best one (`-n`, `-l`, `-b`), with lookahead to keep the number of search branches bounded.
* **Advanced MUL-tree generation:** MUL-trees with several additional clade copies (not just one), built recursively from MUL-trees that already carry events. Redundant, topologically identical MUL-trees are not generated (by default), which reduces the search space.
* **Exact re-scoring:** split and mixed searches can re-rank their best universes by the exact parsimony score of the final MUL-tree (`--rescore K`).
* **Tunable parsimony scoring:** duplication and loss weights (`-w`), and options to weigh ('q'/'quota') the effect of each gene tree, or node in it, by its support values.
* **Biologically constrained:** a ploidy file (`-x`) bounds the number of genome copies per species, pruning the search space and preventing impossible reticulations.
* **Scalability:** GRANDMA handles large genomic datasets natively and needs little to no gene-tree culling ('cap' step).
* **MUL-tree and network I/O:** a species tree given as a MUL-tree, or as a network in extended Newick (e.g. `((A,(B)#H1),((C,#H1),D));`), is decomposed via exact prime-block A\* peeling over maximal repeated clades (`--recover-peels all`: every peel and every decomposition, as before 2.8); its events are recovered first, after which the search can continue in any mode or stop at `-m st-only` to score it. Every run also exports an ST-compliant extended Newick (`final_enriched_newick.tre`) whose backbone matches the input species tree and round-trips directly back into `-s`.
* **Input repair:** GRANDMA can repair inputs into a valid format (`-r`, or `-m repair` to only export the repaired trees): bifurcating trees, valid tip names, and exact joint rooting + $O(d^2)$ polytomy resolution via PolytomySolver (`grandma/polsolver.py`, following Lafond et al. 2012/2015, Zheng & Zhang 2014, and ProfileNJ / Noutahi et al. 2016).
* **Post-run diagnostics (`--orthologies`, `--assess-backbone`):** classify every pair of gene copies per gene tree as paralog, homeolog or ohnolog against the final MUL-tree (`--orthologies`), and test whether an alternative maximal-clade backbone explains the final MUL-tree in fewer reticulations or with a lower singly-labelled parsimony score than the input species tree (`--assess-backbone`).
* **Simulation:** `--generate` simulates datasets (species tree with events, gene trees with error rates) and runs GRANDMA configurations on them. To continue an interrupted batch, set `"task": "e"` and `"skip_finished": true` in its JSON and rerun the same command: finished executions are skipped. [TESTING ONLY - simulated "true_multree" is NOT guaranteed to fit the GT set exactly]
* **History tracking and resumption:** GRANDMA logs its iterative history and tree states, so analyses can be paused, resumed or branched from intermediate checkpoints.
* **HPC-friendly I/O:** intermediate state files (pickles) are compressed into a single `.tar.gz` archive by default and unpacked on the fly when resuming; runs can also be "clean", erasing intermediate files.
* **Command line and Python:** run from the command line, or import it into notebooks and pipelines.

## 📥 Installation

GRANDMA needs Python 3.10 or newer.

```bash
pip install "git+https://github.com/Roshex/Grandma.git"
```

or, from a clone (editable, with the test dependencies):

```bash
git clone https://github.com/Roshex/Grandma.git
cd Grandma
pip install -e ".[test]"
```

With conda, create an environment first: `conda create -n grandma python=3.12 && conda activate grandma`, then install as above. (A Bioconda package is planned.)

The package is distributed as **grandma-phylo** (`pip install grandma-phylo`, once released on PyPI); it is imported as `grandma` and installs the `grandma` command. `pip install grandma` installs an unrelated package of that name.

Optional: the mu-distance between networks in the experiment reports needs `phylonetwork` (`pip install ".[mu]"`; available for Python < 3.12 only).

## 🚀 Quick start

From a clone of the repository (the example data and `scripts/` are not part of the pip package):

```bash
grandma -s data/example/notw/species_tree.tre -g data/example/notw/gene_trees.tre -o runs/quick -m serial
```

`grandma --help` lists every option; `python -m grandma` and `python gran.py` (from a clone, without installing) are equivalent to `grandma`.

**Inputs**

* `-s` species tree: rooted, bifurcating Newick. A MUL-tree (a species labelling several leaves, species labels only - e.g. a previous run's `final_multree.tre`) or an extended-Newick network is recovered first (see above).
* `-g` gene trees: one rooted Newick tree per line, leaves named `geneID_speciesID` (split at the first underscore).

**Modes** (`-m`)

| Mode | What it does |
|---|---|
| `single` (default) | One event, as GRAMPA |
| `serial` (alias `full`) | Events one after another, nested events included; the most thorough and most expensive search |
| `split` | Splits each depth into outer and inner subproblems; cheap, and subproblems run in parallel |
| `mixed-<k>` | Serial for `k` depths, then split (`mixed` = `mixed-3`) |
| `st-only`, `no-st` | Only / skip the reconciliation to the input species tree |
| `repair` | Repair the inputs (`-r best`), export them and exit |
| `label-sp`, `count-mts`, `build-mts`, `check-nums` | Label the species tree, count or build the MUL-trees, count groups only |

**Common options**

| Option | Meaning |
|---|---|
| `-o DIR` | Output folder (default `grandma_out_<timestamp>`) |
| `-p N` | Processes (non-positive: all cores) |
| `-w DUP LOSS` | Duplication and loss weights (default `1 1`) |
| `-q {equal,harmonic}` | Gene-tree weighting by topology/support harmonic mean (default `equal`) |
| `-e ENGINE` | How MUL-trees are scored (default `mswdp`, see below) |
| `-c N` | Gene-tree group cap (default 15 for the `grampa`, `pw`, `sw-pw` and `sw-dp` engines; none for `mswdp`, `routed` and `dp`) |
| `-x FILE` | Ploidy constraints: one `species n` per line, n diploid subgenomes at most (`A 1`: A is at most diploid); the same text can be given directly, e.g. `-x 'A 1'` |
| `-h1`, `-h2` | Restrict the parental lineages searched |
| `--nesting {model,rectify,strict_rectify,ignore}` | Nested events in serial and mixed modes (default `model`) |
| `-i N` | Maximum number of iterations (depth) |
| `-n`, `-l`, `-b` | MUL-trees kept per depth, lookahead, maximum active paths |
| `--rescore K` | Re-rank the best K universes by exact score (split, mixed) |
| `--cutoff ...` | Which MUL-trees pass at each depth (default: better than the input) |
| `-r [fast,best]` | Repair the inputs (`best`: exact PolytomySolver rooting & polytomy resolution) |
| `--root NODE` | Root the species tree on the specified node/leaf or comma-separated clade |
| `--start {auto,N,0}` | A previous run in `-o`: `auto` resumes it from its last saved frontier, `N` redoes it from depth N, `0` (or `--overwrite`) starts over. Without `--start`, a previous run in `-o` stops the program. A resumed run uses the original settings, read from its log |
| `--recover-peels {min,all}` | MUL-tree or network input: peel maximal repeated clades and keep the fewest-graft decompositions (`min`, default), or every peel and decomposition (`all`; slower, reaches backbones that split a repeated clade; falls back to `min` above 50,000 intermediate trees) |
| `--assess-backbone` | Post-run check of the final MUL-tree for alternative backbones with fewer events or lower SL parsimony score than the input ST |
| `--plot`, `--maps`, `--orthologies`, `--bench`, `--debug` | Extra outputs |

**Engines** (`-e`)

| Engine | Scores | Cap | Maps per gene tree in `grandma-detailed.txt` |
|---|---|---|---|
| `mswdp` (default) | Exact, polynomial multi-graft target-swept DP (`TS-DP`, v2.8) for BOTH single-target (`c = 2`) and multi-target (`c >= 3`) candidates with delayed MT construction; deviates to 1-pass pairwise DP only when maps are requested for >70% of all MTs | None (optional `-c`) | Canonical optimal map and the number of ties |
| `routed` | Exact, 2-step adaptive router: per gene tree target sweep or DP, per pair enumeration or DP; 1-pass pairwise when most MTs are mapped | None | As `mswdp` |
| `dp` | Exact, pairwise dynamic programming (polynomial in the gene-tree size) | None | As `mswdp` |
| `sw-dp` | Exact, target sweep for single-target candidates plus dynamic programming for multi-target (`c >= 3`) candidates and canonical maps | 15 | As `mswdp` |
| `sw-pw` | Exact, target sweep for single-target candidates plus pairwise Gray-code enumeration for multi-target candidates and all-tied maps | 15 | Every tied map |
| `pw` | Exact, pairwise enumeration | 15 | Every tied map |
| `grampa` | GRAMPA equivalent (constant unit states, overscore bias against autopolyploid) | 15 | Every tied map |

All engines but `grampa` give the same scores on the gene trees they keep, and `mswdp`, `routed`, `dp` and `sw-dp` report the same canonical map + tie-count format. De-duplication of identical gene trees and Gray-code enumeration are always on where they apply. `--optim BITS` (developer) replaces `-e` with an explicit combination of the algorithms: 1 de-duplication, 2 Gray code, 4 target sweep, 8 exact unit states, 16 dynamic programming for pairwise scores and canonical maps (the cap applies; without bit 16 every tied map is listed, with bit 16 the canonical map and tie count are reported).

**Outputs** (in `-o`)

* `final_multree.tre`: the inferred MUL-tree; `final_single_label_form.tre`: the same with each copy labelled (`y|0.1`; `y*` in single mode) and named internal nodes; `final_enriched_newick.tre`: ST-compliant extended Newick (`#H1`, `#H2`, ...) preserving the input species tree as backbone;
* `grandma.log`: options, every step, the scores and the final tree (plus a formatted `PREPARING INPUT MUL-TREE / NETWORK` step table and `<prefix>-prep-benchmarks.txt` under `--bench` when starting from a MUL-tree or eNewick input);
* iterative modes: `history.json` (the accepted events), one folder per depth or subproblem (`0.0`, `1.0`, `1.1`, ...), and `checkpoints/` (the frontier saved after each depth, for `--start`); when beam search is active (`-n != 1`, or multi-backbone MUL-tree recovery), also `beam_tracker.json`, `best_history.json`, and `multiverse_*.png`;
* single mode: `grandma-scores.txt`, `grandma-detailed.txt`, `grandma-dup-counts.txt`, `grandma-trees-filtered.txt`;
* `--orthologies`: `grandma-orthologies.txt` (every pair of gene copies of one species, per gene tree: paralog, homeolog or ohnolog against the final MUL-tree, over all optimal maps) and `grandma-labeled-trees.txt` (each gene leaf with the copy it maps to);
* `--assess-backbone`: `grandma-backbone-assessment.txt` (ranked table of maximal-clade backbones, SL parsimony scores, event count vs. inferred events, and verdict) and, when an alternative backbone improves on the input species tree, `grandma-alt-backbone.tre` ready to pass to `-s`.

To run as GRAMPA does: `-m single -e grampa -c 8 --pickles keep --allow-redundant-mts` (GRAMPA's scores, lower cap, pickle files kept as they are, redundant MUL-trees not filtered).

## 🐍 Python API

The same arguments as on the command line (as strings); with `return_results=True` the results are returned instead of exiting:

```python
from grandma import main

results = main(["-s", "species_tree.tre", "-g", "gene_trees.tre", "-o", "out", "-m", "serial",
                "-w", "1", "1"], return_results=True)

final_tree = results["final_tree"]                 # SmrtTree
print(final_tree.to_mult_str(internals=False))     # the MUL-tree, species labels only
print(final_tree.to_enewick())                     # ST-compliant extended Newick (#H)
print(final_tree.ete_tree.write(format=9))         # with copy labels (ETE3 tree)
network = final_tree.to_rt()                       # multree ReticulateTree
print(network.get_reticulation_count())
if results.get("backbone_assessment"):             # populated when --assess-backbone is set
    print(results["backbone_assessment"]["verdict"])
for task, record in results["history"].items():    # as history.json, by (depth, index)
    print(task, list(record))
```

## 🧪 Experiments: several configurations, many datasets

`scripts/runner.py` runs any number of GRANDMA configurations over any number of datasets, on this machine or as a SLURM array, and compares the results in one table: status, run time, peak memory, warnings, number of reticulations and, when the dataset has a true tree, the distance of the inferred MUL-tree to it ([multree](https://github.com/Roshex/multree)'s measures: mu, reticulation leaves, reticulation sisters, and their weighted mean).

An experiment is a small TOML (or JSON) file, e.g. [scripts/examples/demo.toml](https://github.com/Roshex/Grandma/blob/HEAD/scripts/examples/demo.toml):

```toml
name = "demo"
procs = 1

[[datasets]]
paths = ["data/example/*"]        # species_tree.tre, gene_trees.tre (+ true_mul_tree.tre) in each

[configs]
single = "-m single"
serial = "-m serial --nesting r"
split = "-m split"
mixed = "-m mixed-2 --nesting r"
```

```bash
python scripts/runner.py run scripts/examples/demo.toml -j 4          # 4 jobs at a time, then the report
python scripts/runner.py report runs/demo --pair serial split         # any time; also compares two configs
```

or without a file:

```bash
python scripts/runner.py run --name quick --data "data/example/*" --config serial="-m serial" --config split="-m split"
```

* Each job writes to `runs/<name>/<dataset>/<config>/` (GRANDMA's outputs, plus `runner.json` and `runner.out`); the report prints per-configuration summaries and per-dataset tables, and writes every row to `results/<name>.csv`.
* Pass `--report-script PATH` and `--report-args "..."` (or configure `[report]` `script` / `args` in the TOML) to run a custom benchmark report/plotting script automatically once the run finishes (placeholders: `{runs}`, `{toml}`, `{name}`, `{results}`, `{manifest}`; skipped with `--no-report`).
* Finished jobs are skipped on the next run unless their configuration changed (or with `--force`); failed or unfinished ones run again from scratch. `--only PATTERN` selects jobs, `--dry-run` prints the commands, `--timeout` limits each job.
* A `[grid]` table crosses configurations with every combination of option values, and `[tools]` compares commands, e.g. another checkout of GRANDMA. See the comments in `demo.toml`.
* Datasets can have other file names, and arguments can point at files beside them (`{dataset}`, `{basename}`); an `out` template writes the results into another layout, e.g. a benchmark's own tree. See [scripts/examples/slurm.toml](https://github.com/Roshex/Grandma/blob/HEAD/scripts/examples/slurm.toml).
* `report` also reads the output folder of a `--generate` batch.

**On SLURM**, the same experiment becomes one array job, one task per job not yet done:

```bash
python scripts/runner.py sbatch experiment.toml --partition P --account A --qos Q \
    --time 5-00:00:00 --mem 32G --cpus 8 --conda-env grandma --max-parallel 50
python scripts/runner.py report runs/<name>                           # progress and results
```

The resources can also live in the file's `[slurm]` table (`partition`, `account`, `qos`, `time`, `mem`, `cpus`, `gres`, `conda_env`, `setup` lines, `scratch`, `max_parallel`, `extra` `#SBATCH` lines). Temporary files go to node-local scratch (`/localscratch` when present) and are removed at the end. `--dry-run` writes the script to `runs/<name>/slurm/` without submitting it; resubmitting only sends the jobs that are neither done nor still queued.

## 🗂️ Repository

```
grandma/           the package (command line: grandma.main:main)
data/example/      five small simulated datasets (data/example/generate.json)
scripts/           runner.py (experiments, SLURM), engine_regression_report.py (parity checks, tables & scaling plots), engine_depth_report.py (-m full per-depth engine scaling & plots), engine_regime_report.py (Regimes 1-5b engine scaling & routing verification plots), exe_compare.py (diff two output folders), examples/ (demo.toml, slurm.toml, engine_regression_report.toml, engine_depth_report.toml, engine_regime_report.toml)
tests/             pytest suite and the proof-check scripts (tests/README.md)
runs/, results/    experiment outputs and tables (not tracked)
```

Tests: `pytest` (about two minutes; `pytest -m "not slow"` skips the proof checks).

## 📖 Citation

If you use GRANDMA in your research, please cite:

* *Shtein, R., Ulanovski, T., Huchon, D., Pupko, T., Mayrose, I. (202X). GRANDMA [Software]*
* *Thomas, G.W.C., Ather, S.H., & Hahn, M.W. (2017). Gene-tree reconciliation with MUL-trees to resolve polyploid events. Systematic Biology 66(6): 1007-1018. https://doi.org/10.1093/sysbio/syx044*

Reconciliation-guided polytomy resolution (`-r best`, `grandma/polsolver.py`) implements the exact compressed-species-tree dynamic programming algorithm of PolytomySolver / ProfileNJ:

* *Lafond, M., Swenson, K.M., & El-Mabrouk, N. (2012). An optimal reconciliation algorithm for gene trees with polytomies. WABI 2012, LNCS 7534: 106-122.*
* *Zheng, Y., & Zhang, L. (2017). Reconciliation with non-binary gene trees revisited. Journal of the ACM 64(4) (RECOMB 2014).*
* *Lafond, M., Noutahi, E., & El-Mabrouk, N. (2016). Efficient non-binary gene tree resolution with weighted reconciliation cost. CPM 2016, LIPIcs 54: 14:1-14:12.*
* *Noutahi, E., Semeria, M., Lafond, M., Seguin, J., Boussau, B., Guéguen, L., El-Mabrouk, N., & Tannier, E. (2016). Efficient Gene Tree Correction Guided by Genome Evolution (ProfileNJ). PLoS ONE 11(8): e0159559.*

## License

GNU General Public License v3 or later (see [LICENSE](https://github.com/Roshex/Grandma/blob/HEAD/LICENSE)).
