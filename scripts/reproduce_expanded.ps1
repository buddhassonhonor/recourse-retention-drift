$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$RunDir = Join-Path $Root "runs\expanded"
if (Test-Path $RunDir) { Remove-Item -Recurse -Force $RunDir }
New-Item -ItemType Directory -Force $RunDir | Out-Null
foreach ($Seed in 0,1,2) {
  python (Join-Path $Root "src\harnesses\actionable_masking_harness.py") --run-dir $RunDir --seed $Seed --mode expanded --config (Join-Path $Root "evidence\expanded\config.yaml")
}
