"""
run_robust_experiments.py
Batch runner for sci_robust_harness.py
Runs all combinations in-process (no subprocess) for speed.
"""
import sys, json, importlib.util
from pathlib import Path

# Inline import of the harness module
spec = importlib.util.spec_from_file_location(
    "robust_harness",
    r"d:\NATURE-SCIENCE\eng003\src\harnesses\sci_robust_harness.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

RUN_DIR  = Path(r"d:\NATURE-SCIENCE\eng003\runs\sci_robust")
RUN_DIR.mkdir(parents=True, exist_ok=True)

# Clear previous run
out_file = RUN_DIR / "metrics_robust.jsonl"
if out_file.exists():
    out_file.unlink()

DATASETS     = ["adult", "compas", "german", "bank"]
SEEDS        = [0, 1, 2]
DRIFT_RATIOS = [0.1, 0.3, 0.5]
DRIFT_TYPES  = ["single", "multi"]
CF_TYPES     = ["simple", "robust"]

total = len(DATASETS) * len(SEEDS) * len(DRIFT_RATIOS) * len(DRIFT_TYPES) * len(CF_TYPES)
done  = 0
errors = []

for ds in DATASETS:
    for seed in SEEDS:
        for dr in DRIFT_RATIOS:
            for dt in DRIFT_TYPES:
                for ct in CF_TYPES:
                    try:
                        row = mod.run_one(ds, seed, dr, dt, ct, RUN_DIR)
                        done += 1
                        if done % 12 == 0:
                            print(f"[{done}/{total}] {ds} seed={seed} drift={dr} "
                                  f"drift_type={dt} cf_type={ct} -> "
                                  f"ret_gate={row['ret_gate_w5']:.2%} if row else 'SKIP'")
                    except Exception as e:
                        errors.append((ds, seed, dr, dt, ct, str(e)))
                        done += 1

print(f"\nDone: {done}/{total}  Errors: {len(errors)}")
for err in errors:
    print("  ERROR:", err)
print(f"Results written to: {out_file}")
