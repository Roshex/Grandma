import subprocess
import pytest
import shutil
from pathlib import Path

# Datasets: (dataset_dir, gene_file, species_file)
DATASETS = [
    ("ex_none", "manual_gene_trees_none.txt", "manual_species_tree_none.tre"),
#   ("ex_no_w", "manual_gene_trees_no_w.txt", "manual_species_tree_no_w.tre"),
#   ("ex_w", "manual_gene_trees_w.txt", "manual_species_tree_w.tre"),
#   ("ex_w_snested", "manual_gene_trees_w_sn.txt", "manual_species_tree_w_sn.tre"),
#   ("ex_k_back", "backbone.txt", "astral.tre"),
#   ("ex_bend", "grampa_trees.tre", "species.tre"),
#   ("ex_diaz", "grampa_trees.tre", "species.tre"),
#   ("ex_kall", "kall.nw", "kall.treefile"),

#   ("ding2023", "grampa_trees.tre", "grampa_species_tree.tre"),
#   ("dp2018", "genetrees.txt", "multree.tre"),
#   ("koe2020", "genetrees.txt", "multree.tre"),
#   ("ren2024", "genetrees.txt", "multree.tre"),
#   ("zhao2021", "grampa_trees.tre", "grampa_species_tree.tre"),
]

# Static Arguments (Always Applied)
STATIC_ARGS = "--plot -v 3 -p 10 --maps 6"

# Helper paths
TEST_DIR = Path(__file__).parent
CLI_TOOL = TEST_DIR.parent / "gran.py"
DATA_DIR = TEST_DIR / "test_data"
OLD_TOOL = Path("E:/Synced/Studies/Grampa_RT_etc/grandma/grampa.py")
TIMEOUT_SECONDS = 12 * 3600 # 12 hours

SAVED_DIR = TEST_DIR / "saved"
SAVED_DIR.mkdir(exist_ok=True)

# Parameterize the Test
@pytest.mark.parametrize("ds_dir, g_file, s_file", DATASETS)
@pytest.mark.parametrize("mode", ["split", "full", "single"])
@pytest.mark.parametrize("nestedness", ["ignore", "rectify", "model"])
@pytest.mark.parametrize("optim", [True, False])
# Static args that need processing (like the ploidies file) can be handled in the test function itself
@pytest.mark.parametrize("ploidies", ["ploidies.txt"]) # "_.txt"
# Tool
@pytest.mark.parametrize("tool", ["old", "new"])
def test_grandma_cli(ds_dir, g_file, s_file, mode, nestedness, optim, ploidies, tool, tmp_path):
    """
    Because of the stacked decorators, pytest will automatically run:
    Datasets * Modes (3) * Nestedness (3) * Optim (2) = 18 tests per dataset!
    """
    
    # Handle optional ploidies file
    ploidies_path = DATA_DIR / ds_dir / ploidies
    x_arg = f"-x {ploidies_path}" if ploidies_path.exists() else ""
    
    # Filter out invalid combinations ---
    # If a specific combination doesn't make sense for your tool, skip it dynamically:
    #if mode == "split" and nestedness == "model":
    #    pytest.skip("Nestedness model is not applicable to split mode.")

    # Rule: Old tool restrictions
    if tool == "old":
        # Old tool only applies to 'single' mode
        if mode == "split" or nestedness != "rectify" or optim:
            pytest.skip("Old tool restrictions.")

    g_path = DATA_DIR / ds_dir / g_file
    s_path = DATA_DIR / ds_dir / s_file

    optim_arg = "--optim" if optim else ""
    addtional_args = ""

    # Construct the final dynamic command
    if tool == "new":
        cmd = (
            f"python {CLI_TOOL} "
            f"-g {g_path} -s {s_path} -o {tmp_path} {x_arg} "
            f"-m {mode} --nestedness {nestedness} {optim_arg} {STATIC_ARGS} --debug"
        )
    elif tool == "old":
        if mode == "full":
            addtional_args = "-i 0"
        cmd = (
            f"python {OLD_TOOL} "
            f"-g {g_path} -s {s_path} -o {tmp_path} "
            f"-m {mode} {addtional_args} {STATIC_ARGS}"
        )
    
    # Clean up excess spaces
    cmd = " ".join(cmd.split())

    # Run the tool
    try:
        result = subprocess.run(
            cmd, 
            shell=True, 
            capture_output=True, 
            text=True, 
            timeout=TIMEOUT_SECONDS
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"Timeout: {tool.upper()} tool exceeded the 12-hour limit.\nCommand: {cmd}")
    
    # Assertions
    assert result.returncode == 0, f"Command failed: {cmd}\nError:\n{result.stderr}"
    
    if mode in ["split", "full", "mixed"]:
        expected_history = tmp_path / "history.json"
        expected_plot = tmp_path / "matrix-plot.png"
        assert expected_history.exists(), f"History file missing for command: {cmd}"
        assert expected_plot.exists(), f"Plot file missing for command: {cmd}"
    else:
        # Update this to match what the old tool actually outputs if different!
        expected_dups = tmp_path / "grandma-dup-counts.txt" if tool == "new" else tmp_path / "grampa-dup-counts.txt"
        assert expected_dups.exists(), f"Dup counts file missing for command: {cmd}"


    # ==========================================================
    # --- NEW: Persist the Artifacts for Later Comparison ---
    # ==========================================================
    
    # Create a unique, readable folder name based on the current parameters
    # Example: ex_none_single_rectify_opt-False
    run_signature = f"{ds_dir}_{mode}_{nestedness}_opt-{optim}"
    
    # Destination path: tests/saved/ex_none_single_.../old (or /new)
    save_dir = SAVED_DIR / run_signature / tool
    
    # Wipe the save directory if it already exists from a previous test run
    if save_dir.exists():
        shutil.rmtree(save_dir)
        
    # Copy the successful tmp_path outputs to the permanent folder!
    shutil.copytree(tmp_path, save_dir)
    
    # ----------------------------------------------------------
    # Optional Automatic Comparison
    # Because Pytest order isn't guaranteed, we only compare IF 
    # the 'old' tool's output folder has already been created.
    # ----------------------------------------------------------
    if tool == "new":
        old_tool_dir = SAVED_DIR / run_signature / "old"
        if old_tool_dir.exists():
            # You can run your exe_compare.py script right here!
            pass

            # (Optional) Here is where you would call your comparison logic
            # compare_outputs(tmp_path, EXPECTED_BASELINES_DIR / ds_dir / run_id)