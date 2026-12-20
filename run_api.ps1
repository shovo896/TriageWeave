$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$localModelPath = Join-Path $PSScriptRoot 'artifacts\qwen3-0.6b-base'
if (-not $env:ACTIVE_MODEL_PATH -and (Test-Path -LiteralPath (Join-Path $localModelPath 'model.safetensors'))) {
    $env:ACTIVE_MODEL_PATH = $localModelPath
}

& $pythonPath -m uvicorn app.main:app --host 127.0.0.1 --port 8000
