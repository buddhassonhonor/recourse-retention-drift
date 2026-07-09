$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$RunDir = Join-Path $Root "runs\quick"
if (Test-Path $RunDir) { Remove-Item -Recurse -Force $RunDir }
New-Item -ItemType Directory -Force $RunDir | Out-Null
python (Join-Path $Root "src\harnesses\actionable_masking_harness.py") --run-dir $RunDir --seed 0 --mode quick --config (Join-Path $Root "evidence\quick\config.yaml")
