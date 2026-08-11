<#
.SYNOPSIS
    Run the whole offline demo end to end: $0, no API key, no GPU.

.EXAMPLE
    pwsh scripts/run_all.ps1
#>

$ErrorActionPreference = "Stop"

# Run from the repo root regardless of where this was invoked from.
Set-Location (Join-Path $PSScriptRoot "..")

$python = if (Test-Path ".venv/Scripts/python.exe") { ".venv/Scripts/python.exe" } else { "python" }
Write-Host "Using interpreter: $python" -ForegroundColor DarkGray

Write-Host "`n[1/3] Preparing data..." -ForegroundColor Cyan
& $python -m llm_distillation_router.cli prepare-data --test-size 56

Write-Host "`n[2/3] Evaluating all pipelines..." -ForegroundColor Cyan
& $python -m llm_distillation_router.cli evaluate

Write-Host "`n[3/3] Running tests..." -ForegroundColor Cyan
& $python -m pytest

Write-Host "`nDone. Start the API with:" -ForegroundColor Green
Write-Host "  $python -m uvicorn llm_distillation_router.serve.app:app --reload --port 8000"
