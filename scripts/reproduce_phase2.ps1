# Phase 2: Reproduce results (PowerShell)
# Usage: .\scripts\reproduce_phase2.ps1

Write-Host "=== Phase 2: Running Experiment Harness ===" -ForegroundColor Cyan
python src/harnesses/sci_experiment_harness_v2.py `
  --run-dir runs/phase2_full `
  --datasets adult,compas,german,bank `
  --seeds 42,43,44,45,46,47,48,49,50,51 `
  --drift-ratios 0.1,0.3,0.5 `
  --weights 1,5,10,50 `
  --drift-types single,multi `
  --cf-types simple,centroid `
  --jobs 6

if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Experiment harness failed." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "=== Analyzing Results ===" -ForegroundColor Cyan
python scripts/analyze_phase2.py --run-dir runs/phase2_full

if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Analysis failed." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "=== Generating Figures ===" -ForegroundColor Cyan
python scripts/gen_figures.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Figure generation failed." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "=== Done. Results saved to runs/phase2_full/ and paper/ ===" -ForegroundColor Green
