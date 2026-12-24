<#
Full reproduction: training of the 17 policies, evaluations E1-E5, tables, figures and comparison with the
published values.

  powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1                  clean run in replication\
  powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1 -SkipTraining    published policies, new evaluations
  powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1 -Quick           short technical check (values differ)

Options: -Out DIR (output directory, default "replication"; results\ is never modified), -Force (recompute
everything in DIR instead of resuming). The script stops at the first stage that fails, writes FAILED in the log
and returns a non-zero exit code. "all done" is written only if every stage succeeded.
#>
param([string]$Out = "replication", [switch]$Force, [switch]$SkipTraining, [switch]$Quick)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
if ((Join-Path (Get-Location) $Out) -eq (Join-Path (Get-Location) "results")) {
    Write-Host "Choose another -Out directory: results\ holds the published results."; exit 2
}
New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out "pipeline.log"

function Write-Log([string]$text) { Write-Host $text; Add-Content -Path $log -Value $text -Encoding UTF8 }

function Invoke-Stage([string]$name, [string[]]$pyArgs) {
    Write-Log "=== $name start $(Get-Date -Format s)"
    & python -u @pyArgs 2>&1 | ForEach-Object { Write-Log "$_" }
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Log "=== $name FAILED (exit code $code) $(Get-Date -Format s). Pipeline stopped."
        exit $code
    }
    Write-Log "=== $name done $(Get-Date -Format s)"
}

if (-not (Get-Command python -ErrorAction SilentlyContinue)) { Write-Log "FAILED: python was not found."; exit 1 }

$io = @("--out", $Out)
if ($SkipTraining) { $io += @("--models", "results/models") }
$forceArgs = @(); if ($Force) { $forceArgs = @("--force") }
$trainArgs = @(); $evalArgs = @()
if ($Quick) { $trainArgs = @("--updates", "1"); $evalArgs = @("--every", "120") }

if (-not $SkipTraining) {
    Invoke-Stage "train" (@("-m", "experiments.run_all", "--stage", "train") + $io + $forceArgs + $trainArgs)
}
Invoke-Stage "eval" (@("-m", "experiments.run_all", "--stage", "eval") + $io + $forceArgs + $evalArgs)
Invoke-Stage "tables" (@("-m", "experiments.make_tables") + $io)
Invoke-Stage "figures 3-4" (@("-m", "experiments.fig_ctr") + $io)
Invoke-Stage "figure 2" (@("-m", "experiments.fig_layout_real") + $io)
if (-not $Quick) { Invoke-Stage "comparison" @("-m", "experiments.compare_results", "--out", $Out) }
Write-Log "=== all done $(Get-Date -Format s)"
exit 0
