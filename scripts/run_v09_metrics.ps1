# Run from the repository root in Windows PowerShell.
$ErrorActionPreference = 'Stop'
python scripts/reproduce_metrics.py --check-reported
if ($LASTEXITCODE -ne 0) { throw 'Preliminary metric reproduction failed' }
Write-Host 'Saved metrics: results/v09_metrics_recomputed.csv'
