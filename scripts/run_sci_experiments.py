import os
import subprocess
import concurrent.futures
from pathlib import Path
import itertools

def run_experiment(dataset, seed, drift_ratio, cf_weight):
    cmd = [
        "python", "src/harnesses/sci_experiment_harness.py",
        "--run-dir", "runs/sci_expanded",
        "--dataset", dataset,
        "--seed", str(seed),
        "--drift-ratio", str(drift_ratio),
        "--cf-weight", str(cf_weight)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd="d:/NATURE-SCIENCE/eng003")
    if result.returncode != 0:
        print(f"Error in {dataset} seed {seed}:")
        print(result.stderr)
    return f"Completed {dataset} seed {seed} drift {drift_ratio} weight {cf_weight}"

def main():
    datasets = ["adult", "compas", "german", "bank"]
    seeds = [0, 1, 2] # Reduced seeds to save time in the grid sweep
    drift_ratios = [0.1, 0.3, 0.5]
    cf_weights = [1.0, 5.0, 10.0, 50.0]
    
    tasks = []
    # Cap workers to avoid memory issues
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as executor:
        for dataset, seed, drift, weight in itertools.product(datasets, seeds, drift_ratios, cf_weights):
            tasks.append(executor.submit(run_experiment, dataset, seed, drift, weight))
        
        for i, future in enumerate(concurrent.futures.as_completed(tasks)):
            if i % 10 == 0:
                print(f"Completed {i}/{len(tasks)} tasks...")

if __name__ == "__main__":
    main()
