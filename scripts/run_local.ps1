param(
    [string]$PythonPath = 'python',
    [string]$NodePath = 'node',
    [int]$Workers = 10
)
$ErrorActionPreference = 'Stop'
$ExperimentRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLCONFIGDIR = Join-Path $ExperimentRoot 'logs\matplotlib_cache'
& $PythonPath -u (Join-Path $PSScriptRoot 'run_lopo.py') --workers $Workers
if ($LASTEXITCODE -ne 0) { throw 'LOPO training failed' }
foreach ($AnalysisScript in @('analyze.py','summarize_update.py','plot_results.py')) {
    & $PythonPath -u (Join-Path $PSScriptRoot $AnalysisScript)
    if ($LASTEXITCODE -ne 0) { throw "$AnalysisScript failed" }
}
& $NodePath (Join-Path $PSScriptRoot 'build_workbook.mjs')
if ($LASTEXITCODE -ne 0) { throw 'Workbook creation failed' }
& $PythonPath -u (Join-Path $PSScriptRoot 'verify_results.py')
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
& $PythonPath -u (Join-Path $PSScriptRoot 'finalize.py')
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed' }
