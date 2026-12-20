$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

if (-not $env:ADMIN_PASSWORD) {
    $secret = Read-Host 'Set admin password (minimum 12 characters)' -AsSecureString
    $env:ADMIN_PASSWORD = [System.Net.NetworkCredential]::new('', $secret).Password
}

$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$localModelPath = Join-Path $PSScriptRoot 'artifacts\qwen3-0.6b-base'
if (-not $env:ACTIVE_MODEL_PATH -and (Test-Path -LiteralPath (Join-Path $localModelPath 'model.safetensors'))) {
    $env:ACTIVE_MODEL_PATH = $localModelPath
}

& $pythonPath -m uvicorn app.main:app --host 127.0.0.1 --port 8000
