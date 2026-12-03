# Plots of the scaling benchmark (scripts/test_scaling_grandma.py), written to results/.
# python scripts/graph_scaling_grandma.py [scale_test_dir]      (default data/scale_test)

import re
import sys
import csv
import numpy as np
from pathlib import Path
from collections import defaultdict
from matplotlib.ticker import FixedLocator
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

# --- Configuration ---
# Define exactly how the steps appear in the bench.txt files
GROUPING_STEP = "Collapse & Filter GTs" 
RECON_STEP = "Reconcile"

COLLAPSE = "Collapsing gene tree groupings"
FILTER = "Filtering gene trees over group cap"
SWEEP = "Sweeping candidate placements"
S_COLL = "Collapsing selected gene tree groupings"
RECONCILE = "Reconciliation"

# Styling definitions
STEP_COLORS = {
    GROUPING_STEP: 'grey',
    RECON_STEP: 'black'
}
# Add more line styles if you have more than 3 tools
LINE_STYLES = [
    '-.',                           # 4. Dash-dot
    '-',                            # 1. Solid
    '--',                           # 2. Dashed
    ':',                            # 3. Dotted
    (0, (5, 5)),                    # 5. Loosely dashed
    (0, (3, 1, 1, 1, 1, 1)),        # 6. Dash-dot-dot (for a 6th tool if needed)
    (0, (1, 1)),                    # 7. Densely dotted (for a 7th tool if needed)
    (0, (3, 1, 1, 1, 1, 1, 1, 1)),  # 8. Dash-dot-dot-dot (for a 8th tool if needed)
]

LINE_COLORS = lambda i, l: plt.cm.tab10(i % l)

def determine_complexity_class(x_vals, y_vals):
    """
    Evaluates algorithmic complexity classes using Mean Squared Logarithmic Error (MSLE).
    This ensures the fit evaluates the relative shape of the curve across orders of magnitude.
    """
    valid = [(x, y) for x, y in zip(x_vals, y_vals) if x > 0 and y > 0]
    if len(valid) < 3:
        return "N/A (insufficient data)"

    x = np.array([p[0] for p in valid])
    y = np.array([p[1] for p in valid])
    log_y = np.log(y)
    
    models = {}

    def calculate_msle(y_pred):
        # Prevent log(0) or log(negative) issues if a model dips below 0
        y_pred_safe = np.maximum(y_pred, 1e-10)
        return np.sum((log_y - np.log(y_pred_safe))**2)

    try:
        # 1. Linear: y = A*x + B
        A_lin, B_lin = np.polyfit(x, y, 1)
        models['O(N) [Linear]'] = calculate_msle(A_lin * x + B_lin)

        # 2. Logarithmic: y = A*log(x) + B
        A_log, B_log = np.polyfit(np.log(x), y, 1)
        models['O(logN) [Logarithmic]'] = calculate_msle(A_log * np.log(x) + B_log)

        # 3. N log N: y = A*(x*log(x)) + B
        x_nlogn = x * np.log(x)
        A_nlogn, B_nlogn = np.polyfit(x_nlogn, y, 1)
        models['O(N logN) [Log-Linear]'] = calculate_msle(A_nlogn * x_nlogn + B_nlogn)

        # 4. Polynomial: log(y) = k*log(x) + log(A)
        k_poly, logA_poly = np.polyfit(np.log(x), np.log(y), 1)
        y_pred_poly = np.exp(logA_poly) * (x**k_poly)
        
        if 1.8 < k_poly < 2.2:
            poly_name = "O(N^2) [Quadratic]"
        elif 2.8 < k_poly < 3.2:
            poly_name = "O(N^3) [Cubic]"
        else:
            poly_name = f"O(N^{k_poly:.2f}) [Polynomial]"
            
        models[poly_name] = calculate_msle(y_pred_poly)

        # 5. Exponential: log(y) = k*x + log(A)
        k_exp, logA_exp = np.polyfit(x, np.log(y), 1)
        y_pred_exp = np.exp(logA_exp) * np.exp(k_exp * x)
        models['O(e^N) [Exponential]'] = calculate_msle(y_pred_exp)

        # 6. N * e^N: ln(y/x) = k*x + ln(A)
        k_nexp, logA_nexp = np.polyfit(x, np.log(y / x), 1)
        y_pred_nexp = np.exp(logA_nexp) * x * np.exp(k_nexp * x)
        models['O(N e^N) [N*Exponential]'] = calculate_msle(y_pred_nexp)

        # 7. log(N) * e^N: ln(y/log(x)) = k*x + ln(A)
        k_logexp, logA_logexp = np.polyfit(x, np.log(y / np.log(x)), 1)
        y_pred_logexp = np.exp(logA_logexp) * np.log(x) * np.exp(k_logexp * x)
        models['O(logN e^N) [Log-Exponential]'] = calculate_msle(y_pred_logexp)

    except Exception:
        return "Fit Error"

    return min(models, key=models.get)

def parse_grampa_log_benchmarks(log_path):
    """
    Parses step times directly from a grampa.log file when a bench file is missing.
    Returns a dictionary of { 'Raw Step Name': step_time_in_seconds }
    """
    benchmarks = {}
    score = 0
    total_time = 0
    if not Path(log_path).exists():
        print(f"Warning: Log file not found at {log_path}")
        return benchmarks, score
        
    with open(log_path, 'r') as f:
        for line in f:
            # Match lines starting with "# " followed by a date (e.g., 08.20.2026)
            if re.match(r'^#\s+\d{2}\.\d{2}\.\d{4}', line):
                
                # Split by 2 or more spaces to cleanly extract fixed-width columns
                parts = re.split(r'\s{2,}', line.strip())
                
                # Ensure line has data columns and isn't an INFO/Warning printout
                if len(parts) >= 6 and not parts[2].startswith('INFO:'):
                    step_name = parts[2].strip()
                    try:
                        # Index 5 is 'Step time (s)' based on the log formatting
                        step_time = float(parts[5].strip())
                        benchmarks[step_name] = step_time
                    except ValueError:
                        print(f"Warning: Could not parse step time from line: {line.strip()}")
                        continue

            # extract total_time from line "# Total execution time:            <value> seconds.""
            if line.startswith("# Total execution time:"):
                total_time = float(line.split(":")[1].split(" seconds.")[0].strip())

            # also extract score from line "# Score = <value>"
            if line.startswith("# Score = "):
                score = float(line.split(" = ")[1].strip())

    return benchmarks, score, total_time

def parse_benchmarks(head_dir: Path):
    """Reads bench.txt file and extracts run data."""
    folder_name = head_dir.name
    dataset, gts, _, lvs, _ = folder_name.split('_')
    data = []

    print(f"Parsing benchmarks for dataset: {folder_name}")
    
    for tool_dir in head_dir.iterdir():
        if not tool_dir.is_dir(): continue
            
        tool_name = tool_dir.name
                
        if tool_name == "grampa":

            log_file = tool_dir / "grampa.log"
            benchmarks, score, total_time = parse_grampa_log_benchmarks(log_file)

            try:
                if benchmarks:
                    data.append({
                        'Tool': tool_name,
                        'Taxa': int(lvs),
                        'GTs': int(gts),
                        'Dataset': dataset,
                        'Score': score,
                        'Total': total_time,
                        GROUPING_STEP: benchmarks[COLLAPSE] + benchmarks[FILTER],
                        RECON_STEP: benchmarks[RECONCILE]
                    })
                else:
                    print(f"Warning: No benchmark data found in grampa logfile in {head_dir}")
                    continue
            except KeyError as e:
                print(f"Warning: Missing expected step in grampa logfile in {head_dir}: {e}")
                continue

        else:
            
            bench_file = tool_dir / "grandma-benchmarks.txt"
            if not bench_file.exists():
                print(f"Warning: Benchmarks file not found for {tool_name} in {head_dir}")
                continue
                    
            times = {COLLAPSE: None, FILTER: None, RECONCILE: None, S_COLL: None, SWEEP: None}
            with open(bench_file, 'r') as f:
                reader = csv.reader(f, delimiter='\t')
                for row in reader:
                    if len(row) >= 2 and row[0] in times:
                        try:
                            times[row[0]] = float(row[1])
                        except ValueError:
                            print(f"Warning: Invalid time value for {row[0]} in {bench_file}: {row[1]}")
                            return {}
                        
            log_file = tool_dir / "grandma.log"
            score = 0
            total_time = 0
            with open(log_file, 'r') as f:
                for line in f:
                    if line.startswith("# Total execution time:"):
                        total_time = float(line.split(":")[1].split(" seconds.")[0].strip())
                    if line.startswith("# Score = "):
                        score = float(line.split("=")[1].strip())
                        break

            if times[FILTER] is not None:
                if times[RECONCILE] is not None:
                    data.append( {
                        'Tool': tool_name,
                        'Taxa': int(lvs),
                        'GTs': int(gts),
                        'Dataset': dataset,
                        'Score': score,
                        'Total': total_time,
                        GROUPING_STEP: times[COLLAPSE] + times[FILTER],
                        RECON_STEP: times[RECONCILE]
                    } )
                elif times[S_COLL] is not None and times[SWEEP] is not None:
                    data.append( {
                        'Tool': tool_name,
                        'Taxa': int(lvs),
                        'GTs': int(gts),
                        'Dataset': dataset,
                        'Score': score,
                        'Total': total_time,
                        GROUPING_STEP: times[FILTER] + times[S_COLL],
                        RECON_STEP: times[SWEEP]
                    } )
            else:
                print(f"Warning: Incomplete benchmark data for {tool_name} in {head_dir}")
                break
                
    return data

def plot_scaling(_data, tool_list, step_list, output_file="scaling_benchmarks.png"):
    """Generates the two required scaling plots."""

    print("Generating scaling plots...")

    # Filter data based on tools to keep
    data = [d.copy() for d in _data if d['Tool'] in tool_list]

    # turn number in tool name to binary, eg. optim_14 -> optim_1110
    for d in data:
        tool = d['Tool']
        if '_' in tool:
            base, num = tool.rsplit('_', 1)
            try:
                num_int = int(num)
                # Convert to binary without '0b', but with 5 bits for consistency
                binary_str = format(num_int, '05b')
                d['Tool'] = f"{base}_{binary_str}"
            except ValueError:
                pass
    
    tools = sorted(list(set(d['Tool'] for d in data)))
    tool_styles = {tool: LINE_STYLES[i % len(LINE_STYLES)] for i, tool in enumerate(tools)}

    print(f"Tools found: {tools}")
    print(f"Tool styles assigned: {tool_styles}")

    human_ticks = [1, 10, 60, 600, 3600, 36000, 86400, 129600]
    human_labels = ['1s', '10s', '1m', '10m', '1h', '10h', '24h', '36h']

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # --- Plot 1: Taxa Scaling (Fixed GTs at ~250) ---
    ax1 = axes[0]
    taxa_data = [d for d in data if 200 <= d['GTs'] <= 300] # Buffer around 250

    taxa_ranges = {
        (10, 14): 11, # 12, 10, 10
        (15, 19): 16, # 15, 16, 18, 15, 15
        (20, 29): 20,
        (30, 39): 30,
        (40, 49): 40,
        (60, 69): 60,
        (80, 89): 84
    }

    plot1_ranks = {}
    plot1_bin_times = defaultdict(dict)
    plot1_scaling_laws = {}
    
    for t_idx, tool in enumerate(tools):
        t_data = [d for d in taxa_data if d['Tool'] == tool]
        if not t_data: continue
        
        # Sort by taxa
        t_data.sort(key=lambda x: x['Taxa'])
        x_vals = [d['Taxa'] for d in t_data]

        # Group by taxa ranges and calculate mean for each step dynamically
        taxa_groups = defaultdict(lambda: {step: [] for step in step_list})
        for d in t_data:
            for (low, high), mid in taxa_ranges.items():
                if low <= d['Taxa'] <= high:
                    for step in step_list:
                        taxa_groups[mid][step].append(d[step])
                    break

        x_vals = sorted(taxa_groups.keys())
        y_means = {step: [sum(taxa_groups[x][step])/len(taxa_groups[x][step]) for x in x_vals] for step in step_list}

        for i, x in enumerate(x_vals):
            # Sum up times for all provided steps in this bin to determine the overall bin winner
            plot1_bin_times[x][tool] = sum(y_means[step][i] for step in step_list)
            
        if x_vals:
            avg_total_time = sum(sum(y_means[step]) for step in step_list) / len(x_vals)
            plot1_ranks[tool] = avg_total_time

        if tool not in plot1_scaling_laws:
            plot1_scaling_laws[tool] = {}
            
        for step in step_list:
            plot1_scaling_laws[tool][step] = determine_complexity_class(x_vals, y_means[step])

        ls = tool_styles[tool]
        
        for step in step_list:
            # Using .get() with a fallback color just in case 'Total' or a custom step lacks a predefined color
            color = STEP_COLORS.get(step, None)
            if color is None:
                # Assign a color based on the step's index in step_list to ensure distinct colors
                color = LINE_COLORS(t_idx, len(tool_list))
            ax1.plot(x_vals, y_means[step], marker='o', linestyle=ls, color=color)

    plot1_wins = {tool: 0 for tool in tools}
    for x, tool_times in plot1_bin_times.items():
        if not tool_times: continue
        best_tool = min(tool_times, key=tool_times.get) # Tool with the lowest time
        plot1_wins[best_tool] += 1

    print("\n--- Plot 1 (Taxa Scaling) Ranking ---")
    for i, (tool, wins) in enumerate(sorted(plot1_wins.items(), key=lambda item: item[1], reverse=True), 1):
        print(f"  {i}. {tool:<25} {wins} Wins")
    for i, (tool, avg_time) in enumerate(sorted(plot1_ranks.items(), key=lambda item: item[1]), 1):
        print(f"  {i}. {tool:<24} {avg_time:>8.3f}s (Avg per bin)")

    print("\n--- Plot 1 (Taxa Scaling) Empirical Complexity ---")
    for tool, laws in plot1_scaling_laws.items():
        laws_str = " | ".join(f"{step}: {laws[step]:<25}" for step in step_list)
        print(f"  {tool:<25} | {laws_str}")

    ax1.set_yscale('log')
    ax1.yaxis.set_major_locator(FixedLocator(human_ticks))
    ax1.set_yticklabels(human_labels)
    ax1.set_ylim(0.1, 129600) # Prevents the axis from clipping the top/bottom ticks
    
    ax1.set_xlabel('Number of Taxa in Species Tree', fontweight='bold')
    ax1.set_ylabel('Elapsed Time [Log Scale]', fontweight='bold')
    ax1.set_title('Mean Runtime vs. ST Size (Fixed at 250 GTs)')
    ax1.grid(True, which="both", ls="--", alpha=0.5)

    # --- Plot 2: GT Scaling (Averaged across Taxa) ---
    ax2 = axes[1]
    
    gt_data = [d for d in data if d['Taxa'] < 20] # Keep taxa in the 10-20 range for averaging

    plot2_ranks = {}
    plot2_bin_times = defaultdict(dict)
    plot2_scaling_laws = {}

    for t_idx, tool in enumerate(tools):
        t_data = [d for d in gt_data if d['Tool'] == tool]
        if not t_data: continue
        
        # Group by GTs and calculate mean dynamically
        gt_groups = defaultdict(lambda: {step: [] for step in step_list})
        for d in t_data:
            for step in step_list:
                gt_groups[d['GTs']][step].append(d[step])
            
        x_vals = sorted(gt_groups.keys())
        y_means = {step: [sum(gt_groups[x][step])/len(gt_groups[x][step]) for x in x_vals] for step in step_list}

        for i, x in enumerate(x_vals):
            plot2_bin_times[x][tool] = sum(y_means[step][i] for step in step_list)
            
        if x_vals:
            avg_total_time = sum(sum(y_means[step]) for step in step_list) / len(x_vals)
            plot2_ranks[tool] = avg_total_time

        if tool not in plot2_scaling_laws:
            plot2_scaling_laws[tool] = {}
            
        for step in step_list:
            plot2_scaling_laws[tool][step] = determine_complexity_class(x_vals, y_means[step])
        
        ls = tool_styles[tool]
        
        for step in step_list:
            color = STEP_COLORS.get(step, None)
            if color is None:
                # Assign a color based on the step's index in step_list to ensure distinct colors
                color = LINE_COLORS(t_idx, len(tool_list))
            ax2.plot(x_vals, y_means[step], marker='o', linestyle=ls, color=color)

    plot2_wins = {tool: 0 for tool in tools}
    for x, tool_times in plot2_bin_times.items():
        if not tool_times: continue
        best_tool = min(tool_times, key=tool_times.get) # Tool with the lowest time
        plot2_wins[best_tool] += 1

    print("\n--- Plot 2 (GT Scaling) Ranking ---")
    for i, (tool, wins) in enumerate(sorted(plot2_wins.items(), key=lambda item: item[1], reverse=True), 1):
        print(f"  {i}. {tool:<25} {wins} Wins")
    for i, (tool, avg_time) in enumerate(sorted(plot2_ranks.items(), key=lambda item: item[1]), 1):
        print(f"  {i}. {tool:<23} {avg_time:>8.3f}s (Avg per bin)")

    print("\n--- Plot 2 (GT Scaling) Empirical Complexity ---")
    for tool, laws in plot2_scaling_laws.items():
        laws_str = " | ".join(f"{step}: {laws[step]:<25}" for step in step_list)
        print(f"  {tool:<25} | {laws_str}")

    print("-" * 40 + "\n")

    human_ticks_2 = [0, 30, 60, 120, 240, 480, 960]
    human_labels_2 = ['0s', '30s', '1m', '2m', '4m', '8m', '16m']

    #ax2.set_yscale('log')
    ax2.yaxis.set_major_locator(FixedLocator(human_ticks_2))
    ax2.set_yticklabels(human_labels_2)
    ax2.set_ylim(0, 120)

    #ax2.yaxis.set_label_position("right")
    #ax2.yaxis.tick_right()

    ax2.set_xlabel('Number of Gene Trees', fontweight='bold')
    ax2.set_ylabel('Elapsed Time [Linear Scale]', fontweight='bold')
    ax2.set_title('Mean Runtime vs. GT Volume (10-20 Taxa per datasets)')
    ax2.grid(True, which="both", ls="--", alpha=0.5)

    # tool to t_idx dict
    tool_to_idx = {tool: idx for idx, tool in enumerate(tools)}

    # --- Custom Legends ---
    # Legend 1: Tools (Line Styles)
    tool_handles = [mlines.Line2D([], [], color=LINE_COLORS(tool_to_idx[t], len(tool_list)), linestyle=tool_styles[t], label=t) for t in tools]
    first_legend = ax2.legend(handles=tool_handles, title="Tools [x,f,s,g,d]", loc='upper left', bbox_to_anchor=(1, 1))#1.05
    ax2.add_artist(first_legend)
    
    # Legend 2: Steps (Colors)
    step_handles = [mlines.Line2D([], [], color=STEP_COLORS.get(s, 'black'), marker='o', linestyle='-', label=s) for s in step_list]
    ax2.legend(handles=step_handles, title="Algorithm Step", loc='upper left', bbox_to_anchor=(1.05, 0.5))

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Plot saved as {output_file}")

def plot_scaling_distribution(data, tool_mapping, output_file="scaling_distribution.png"):
    """
    Generates scaling plots comparing total time distributions.
    tool_mapping: dict mapping raw tool names to display labels (e.g., {'grampa': 'GRAMPA', 'optim_31': 'GRANDMA'})
    """
    print(f"Generating distribution plots for {list(tool_mapping.values())}...")

    # Filter data based on tools in the mapping
    filtered_data = [d for d in data if d['Tool'] in tool_mapping]
    tools = list(tool_mapping.keys())
    
    # Assign distinct colors per tool
    colors = {tool: plt.cm.tab10(i % 10) for i, tool in enumerate(tools)}

    human_ticks = [1, 10, 60, 600, 3600, 36000, 86400, 129600]
    human_labels = ['1s', '10s', '1m', '10m', '1h', '10h', '24h', '36h']

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # --- Plot 1: Taxa Scaling (Fixed GTs at ~250) ---
    ax1 = axes[0]
    taxa_data = [d for d in filtered_data if 200 <= d['GTs'] <= 300]

    taxa_ranges = {
        (10, 14): 11,
        (15, 19): 16,
        (20, 29): 20,
        (30, 39): 30,
        (40, 49): 40,
        (60, 69): 60,
        (80, 89): 84
    }

    for tool in tools:
        t_data = [d for d in taxa_data if d['Tool'] == tool]
        if not t_data: continue

        # Group 'Total' times by taxa bins
        taxa_groups = defaultdict(list)
        for d in t_data:
            for (low, high), mid in taxa_ranges.items():
                if low <= d['Taxa'] <= high:
                    taxa_groups[mid].append(d['Total'])
                    break

        x_vals = sorted(taxa_groups.keys())
        y_means = np.array([np.mean(taxa_groups[x]) for x in x_vals])
        y_stds = np.array([np.std(taxa_groups[x]) for x in x_vals])

        color = colors[tool]
        label = tool_mapping[tool]
        
        # Plot mean line and shaded standard deviation
        ax1.plot(x_vals, y_means, marker='o', color=color, label=label, linewidth=2)
        
        # Clamp the lower bound to 1e-2 to prevent log-scale matplotlib crashes if (mean - std) <= 0
        lower_bound = np.maximum(y_means - y_stds, 1e-2)
        ax1.fill_between(x_vals, lower_bound, y_means + y_stds, color=color, alpha=0.2)

    ax1.set_yscale('log')
    ax1.yaxis.set_major_locator(FixedLocator(human_ticks))
    ax1.set_yticklabels(human_labels)
    ax1.set_ylim(0.1, 129600)
    
    ax1.set_xlabel('Number of Taxa in Species Tree', fontweight='bold')
    ax1.set_ylabel('Total Elapsed Time [Log Scale]', fontweight='bold')
    ax1.set_title('Total Runtime Distribution vs. ST Size (Fixed at ~250 GTs)')
    ax1.grid(True, which="both", ls="--", alpha=0.5)
    ax1.legend(title="Tools (2 datasets)", loc='upper left')

    # --- Plot 2: GT Scaling (Averaged across Taxa) ---
    ax2 = axes[1]
    gt_data = [d for d in filtered_data if d['Taxa'] < 20]

    for tool in tools:
        t_data = [d for d in gt_data if d['Tool'] == tool]
        if not t_data: continue
        
        # Group 'Total' times by GT volume
        gt_groups = defaultdict(list)
        for d in t_data:
            gt_groups[d['GTs']].append(d['Total'])
            
        x_vals = sorted(gt_groups.keys())
        y_means = np.array([np.mean(gt_groups[x]) for x in x_vals])
        y_stds = np.array([np.std(gt_groups[x]) for x in x_vals])

        color = colors[tool]
        label = tool_mapping[tool]
        
        # Plot mean line and shaded standard deviation
        ax2.plot(x_vals, y_means, marker='o', color=color, label=label, linewidth=2)
        
        # Linear scale: clamp lower bound to 0
        lower_bound = np.maximum(y_means - y_stds, 0)
        ax2.fill_between(x_vals, lower_bound, y_means + y_stds, color=color, alpha=0.2)

    human_ticks_2 = [0, 30, 60, 120, 240, 480, 960]
    human_labels_2 = ['0s', '30s', '1m', '2m', '4m', '8m', '16m']

    ax2.yaxis.set_major_locator(FixedLocator(human_ticks_2))
    ax2.set_yticklabels(human_labels_2)
    ax2.set_ylim(0, 1200)
    
    ax2.set_xlabel('Number of Gene Trees', fontweight='bold')
    ax2.set_ylabel('Total Elapsed Time [Linear Scale]', fontweight='bold')
    ax2.set_title('Total Runtime Distribution vs. GT Volume (10-20 Taxa)')
    ax2.grid(True, which="both", ls="--", alpha=0.5)
    ax2.legend(title="Tools (4 datasets)", loc='upper left')#, bbox_to_anchor=(1.05, 1))

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Distribution plot saved as {output_file}\n" + "-"*40 + "\n")

if __name__ == "__main__":

    repo = Path(__file__).resolve().parent.parent
    scale_test_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "data" / "scale_test"
    out_dir = repo / "results"
    out_dir.mkdir(exist_ok=True)

    parsed_data = []
    # Collect benchmark data from the scaling tests
    for folder in scale_test_dir.iterdir():
        if folder.is_dir() and '_' in folder.name:
            benches = parse_benchmarks(folder)
            parsed_data.extend(benches)

    print(f"Parsed benchmark data len: {len(parsed_data)}")

    # compare scores among tools in each group
    # group is defined by taxa x gts x dataset
    grouped_scores = {}
    for bench in parsed_data:
        key = (bench['Taxa'], bench['GTs'], bench['Dataset'])
        if key not in grouped_scores:
            grouped_scores[key] = {}
        grouped_scores[key][bench['Tool']] = bench['Score']
    for group, tool_scores in grouped_scores.items():
        # if all same
        if len(set(score for _, score in tool_scores.items())) == 1:
            print(f"Group: {group}, All tools have the same score: {next(iter(tool_scores.values()))}")
        else:
            # invert it to be score -> list of tools
            score_to_tools = defaultdict(list)
            for tool, score in tool_scores.items():
                score_to_tools[score].append(tool)
            print(f"Group: {group}, Tools have different scores:")
            for score, tools in score_to_tools.items():
                print(f"  Score {score}: {tools}")

    # only keep datasets 'keon', 'kall', 'ding', 'mb'
    #parsed_data = [d for d in parsed_data if d['Dataset'] in ['keon', 'kall', 'ding']]


    tools_to_compare = {
            'grampa': 'GRAMPA',
            #'optim_0': 'GRANDMA (No Optimizations)',
            'optim_7': 'GRANDMA'
        }
        
    plot_scaling_distribution(
            parsed_data, 
            tool_mapping=tools_to_compare, 
            output_file=out_dir / "scaling_distribution_comparison.png"
        )

    exit(0)

    if parsed_data:

        #tools_to_check = ['grampa', 'optim_0', 'optim_3', 'optim_4', 'optim_7', 'optim_8', 'optim_11', 'optim_12', 'optim_15']
        tools_to_check = ['grampa', 'optim_24', 'optim_27', 'optim_28', 'optim_31', 'optim_8', 'optim_11', 'optim_12', 'optim_15']

        plot_scaling(parsed_data, tool_list=tools_to_check, step_list=[GROUPING_STEP, RECON_STEP], output_file=out_dir / "scaling_benchmarks_bvt.png")
        plot_scaling(parsed_data, tool_list=tools_to_check, step_list=['Total'], output_file=out_dir / "scaling_benchmarks_total_bvt.png")

        #tools_to_check = ['optim_0', 'optim_1', 'optim_2', 'optim_3', 'optim_8', 'optim_9', 'optim_10', 'optim_11']

        #plot_scaling(parsed_data, tool_list=tools_to_check, step_list=[GROUPING_STEP, RECON_STEP], output_file=out_dir / "scaling_benchmarks_ns.png")
        #plot_scaling(parsed_data, tool_list=tools_to_check, step_list=['Total'], output_file=out_dir / "scaling_benchmarks_total_ns.png")

        #tools_to_check = ['optim_4', 'optim_5', 'optim_6', 'optim_7', 'optim_12', 'optim_13', 'optim_14', 'optim_15']
        tools_to_check = ['optim_28', 'optim_29', 'optim_30', 'optim_31', 'optim_12', 'optim_13', 'optim_14', 'optim_15']

        plot_scaling(parsed_data, tool_list=tools_to_check, step_list=[GROUPING_STEP, RECON_STEP], output_file=out_dir / "scaling_benchmarks_sw.png")
        plot_scaling(parsed_data, tool_list=tools_to_check, step_list=['Total'], output_file=out_dir / "scaling_benchmarks_total_sw.png")

    else:
        print("No valid benchmark data found. Check directory structure and naming conventions.")