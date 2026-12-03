"""
Scaling benchmark: builds the subsampled datasets (generate) and runs GRANDMA and the original
GRAMPA on them (dispatch). Plots: scripts/graph_scaling_grandma.py.

Usage: python scripts/test_scaling_grandma.py [scale_test_dir]      (default data/scale_test)
The original GRAMPA's grampa.py is taken from the GRAMPA_PY environment variable.
"""
import os
import sys
import random
from pathlib import Path
from ete3 import Tree
import subprocess

def subsample_gts(all_trees: list, combos: list):
    """
    Reads a gene tree file and produces multiple subsampled files.
    """
    total_trees = len(all_trees)
    all_samples = []

    for size in combos:
        # Cap the sample size to the maximum available to avoid ValueError
        sample_size = min(size, total_trees)
        
        # Sample without replacement
        all_samples.append(random.sample(all_trees, sample_size))

    return all_samples
        
def dispatch(scale_test_dir: Path):
    import shutil

    old_tool = os.environ.get("GRAMPA_PY", "grampa.py")      # the original GRAMPA
    new_tool = Path(__file__).resolve().parent.parent / "gran.py"

    run_str_new = f"python {new_tool} --debug --bench --plot -v 3 -p 10 -m single -c 8 --sample 0 -o"
    run_str_old = f"python {old_tool} --overwrite -p 10 -o"

    for folder in scale_test_dir.iterdir():
        if folder.is_dir() and '_' in folder.name:

            #if 'keon' not in folder.name:
            #    continue

            g = folder / "gene_trees.tre"
            s = folder / "species_tree.tre"

            for optim in range(16):

                if optim not in [8, 11, 12, 13, 14, 15]: # Maximal -> **exact only** -+ cap_by_work (+8, +16) (16-23, 24-31)
                    continue

                opt_folder = folder / f'optim_{optim+16}'

                extra_args = "--allow-redundant-mts" if not optim else '' # only for opt=0

                if opt_folder.exists():
                    #print(f"Skipping {opt_folder.name}: previous run already exists.")
                    #continue

                    # remove the folder and its contents
                    shutil.rmtree(opt_folder)

                command = f"{run_str_new} {opt_folder}/ -g {g} -s {s} --optim {optim} {extra_args} --cap-by-work" #-u engine
                #subprocess.run(command, shell=True)

            #exit()

    # old grampa loop
    for folder in scale_test_dir.iterdir():
        if folder.is_dir() and '_' in folder.name:# and all(ds not in folder.name for ds in ['gts_8', 'gts_6']):

            # if subfolder 'grampa' exists, skip this folder
            if (folder / 'grampa').exists():
                print(f"Skipping {folder.name}: previous runs already exist.")
                continue

            g = folder / "gene_trees.tre"
            s = folder / "species_tree.tre"

            command = f"{run_str_old} {folder / 'grampa'}/ -g {g} -s {s} --maps -v 3"
            #subprocess.run(command, shell=True)

def generate(scale_test_dir: Path):

    LEAF_SIZES = [10, 15, 20, 30, 40, 60]
    DATA_SIZES = [100, 250, 500, 750, 900, 1500, 2000, 2500, 3250, 4000]
   
    datasets = {}

    # iter folders in scale_test_dir
    for folder in scale_test_dir.iterdir():
        if folder.is_dir() and '_' not in folder.name:
            print(f"Processing folder: {folder.name}")

            # print line count in gene_trees.tre file
            gt_file = folder / "gene_trees.tre"
            with open(gt_file, 'r') as f:
                gt_content = [line.strip() for line in f if line.strip()]
                line_count = sum(1 for line in gt_content if line)
            print(f"\t{gt_file.name} contains {line_count} valid trees.")

            # load species_tree.tre and print number of leaves
            st_file = folder / "species_tree.tre"
            st_content = st_file.read_text().strip() + ';'
            species_tree = Tree(st_content)
            num_leaves = len(species_tree.get_leaves())
            print(f"\t{st_file.name} contains {num_leaves} leaves.")

            datasets[folder.name] = {
                "gene_trees": gt_content,
                "species_tree": st_content,
                "directory": folder,
                "num_leaves": num_leaves,
            }

    # --- Leaf scaling data preparation ---

    # Subsample all datasets to 250 trees
    datasets_A = {}

    for ds_name, ds_data in datasets.items():
        sampled = subsample_gts(ds_data["gene_trees"], [250])[0]
        if len(sampled) < 250:
            print(f"\tWarning: {ds_name} has only {len(ds_data['gene_trees'])} trees after subsampling to 250.")
        datasets_A[ds_name] = {
            "gene_trees": sampled,
            "species_tree": ds_data["species_tree"],
            "directory": ds_data["directory"],
            "num_leaves": ds_data["num_leaves"],
        }

    # For the two datasets with over 80 leaves, prepare reduced versions with 30, 60 leaves
    # and save them in the scale_test_dir with appropriate names
    for ds_name, ds_data in datasets_A.items():
        if ds_data["num_leaves"] > 80:
            print(f"Preparing reduced versions for {ds_name} with {ds_data['num_leaves']} leaves.")
            # For simplicity, we will just take the first 30 and 60 leaves from the species tree
            species_tree = Tree(ds_data["species_tree"])
            leaves = species_tree.get_leaf_names()
            
            for target_size in LEAF_SIZES:
                if len(leaves) >= target_size:
                    # Randomly select target_size leaves
                    selected_leaves = random.sample(leaves, target_size)
                    reduced_species_tree = species_tree.copy()
                    reduced_species_tree.prune(selected_leaves)
                    reduced_gt_trees = []
                    
                    print(f"Leaves in ST: {selected_leaves}")

                    for gt in ds_data["gene_trees"]:
                        gt_tree = Tree(gt)
                        gt_leaves = gt_tree.get_leaf_names()

                        # gt leaves end with the sp name, so we need to filter them based on the selected species leaves
                        reduced_gt_leaves = [leaf for leaf in gt_leaves if any(leaf.endswith(f"{sp}") for sp in selected_leaves)]
                        #print(f"Leaves in GT: {reduced_gt_leaves}")

                        gt_tree.prune(reduced_gt_leaves, preserve_branch_length=True)
                        reduced_gt_trees.append(gt_tree.write(format=1))
                    
                    # Save the reduced datasets
                    reduced_dir = scale_test_dir / f"{ds_name}_250_gts_{target_size}_lvs"
                    if not reduced_dir.exists():
                        reduced_dir.mkdir(exist_ok=True)
                        (reduced_dir / "gene_trees.tre").write_text("\n".join(reduced_gt_trees))
                        (reduced_dir / "species_tree.tre").write_text(reduced_species_tree.write(format=1))
                        print(f"\tReduced dataset with {target_size} leaves saved to {reduced_dir}.")

        # in the same way, also output the datasets
        reduced_dir = scale_test_dir / f"{ds_name}_250_gts_{ds_data['num_leaves']}_lvs"
        if not reduced_dir.exists():
            reduced_dir.mkdir(exist_ok=True)
            (reduced_dir / "gene_trees.tre").write_text("\n".join(ds_data["gene_trees"]))
            (reduced_dir / "species_tree.tre").write_text(ds_data["species_tree"])
            print(f"\tOriginal dataset with {ds_data['num_leaves']} leaves saved to {reduced_dir}.")

    # --- GTs scaling data preparation ---

    # Subsample all datasets with below 20 taxa to gts of a list
    for ds_name, ds_data in datasets.items():
        if ds_data["num_leaves"] < 20:
            print(f"Preparing subsampled versions for {ds_name} with {ds_data['num_leaves']} leaves.")
            subsampled_trees = subsample_gts(ds_data["gene_trees"], DATA_SIZES)
            
            for size, trees in zip(DATA_SIZES, subsampled_trees):
                # if actual size is less than requested, skip
                if len(trees) < size:
                    print(f"\tSkipping subsample of size {size} for {ds_name} as only {len(trees)} trees are available.")
                    continue
                reduced_dir = scale_test_dir / f"{ds_name}_{size}_gts_{ds_data['num_leaves']}_lvs"
                if not reduced_dir.exists():
                    reduced_dir.mkdir(exist_ok=True)
                    (reduced_dir / "gene_trees.tre").write_text("\n".join(trees))
                    (reduced_dir / "species_tree.tre").write_text(ds_data["species_tree"])
                    print(f"\tSubsampled dataset with {size} gene trees saved to {reduced_dir}.")

if __name__ == "__main__":

    scale_test_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(__file__).resolve().parent.parent / "data" / "scale_test"

    random.seed(42)

    #generate(scale_test_dir)
    dispatch(scale_test_dir)

