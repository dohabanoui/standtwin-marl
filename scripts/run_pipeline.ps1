# Chaîne complète : entraînement de toutes les politiques, évaluations E1-E5, tables et figures.
# Usage : powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "results\pipeline.log"
New-Item -ItemType Directory -Force results | Out-Null
"=== start $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
python -u -m experiments.run_all --stage train 2>&1 | Where-Object { $_ -notmatch "nested|UserWarning|_nested_tensor" } | Out-File -Append -Encoding utf8 $log
"=== train done $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
python -u -m experiments.run_all --stage eval --which e1,gap,e4,e5 2>&1 | Where-Object { $_ -notmatch "nested|UserWarning|_nested_tensor" } | Out-File -Append -Encoding utf8 $log
"=== eval done $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
python -u -m experiments.make_tables 2>&1 | Out-File -Append -Encoding utf8 $log
"=== all done $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
