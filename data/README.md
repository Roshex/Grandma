# Data

Datasets are folders with the layout GRANDMA's generator writes, which `scripts/runner.py` reads
by default:

```
<dataset>/species_tree.tre     the species tree (-s)
<dataset>/gene_trees.tre       one gene tree per line (-g)
<dataset>/true_mul_tree.tre    the true MUL-tree, when known (for the distance columns of the report)
```

`example/` holds five small simulated datasets (10 species, 30 gene trees each): `none` (no event),
`notw` (one event), and `inpd`, `semi`, `full` (two events each; see the event lists in
`example/generate.json`, which made them). To simulate a new set of the same kind:

```bash
grandma -s data/example/none/species_tree.tre --generate data/example/generate.json -o data/my_simulation
```

Larger datasets can live here too, or anywhere else: experiment files take any path.
