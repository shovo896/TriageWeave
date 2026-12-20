param(
    [Parameter(Mandatory = $true)][string]$VmIp,
    [Parameter(Mandatory = $true)][string]$PrivateKeyPath
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$resolvedKey = (Resolve-Path -LiteralPath $PrivateKeyPath).Path
if (-not (Get-Command ssh -ErrorAction SilentlyContinue) -or -not (Get-Command scp -ErrorAction SilentlyContinue)) {
    throw 'Windows OpenSSH client is required.'
}
$archive = Join-Path $env:TEMP ('triage-oracle-' + [guid]::NewGuid().ToString('N') + '.zip')
try {
    git archive --format=zip --output=$archive HEAD
    if ($LASTEXITCODE -ne 0) { throw 'git archive failed.' }
    & scp -i $resolvedKey -o StrictHostKeyChecking=accept-new $archive "ubuntu@${VmIp}:~/triage-release.zip"
    if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
    $remoteCommand = 'sudo apt-get update && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y unzip && mkdir -p ~/smart-ticket-triage && unzip -oq ~/triage-release.zip -d ~/smart-ticket-triage && bash ~/smart-ticket-triage/scripts/oracle_vm_setup.sh'
    & ssh -i $resolvedKey "ubuntu@$VmIp" $remoteCommand
    if ($LASTEXITCODE -ne 0) { throw 'VM setup failed. Inspect the SSH output.' }
    Write-Host "Open a second PowerShell terminal and run: ssh -i `"$resolvedKey`" -L 8000:127.0.0.1:8000 ubuntu@$VmIp"
    Write-Host 'Then open http://127.0.0.1:8000/ in your browser.'
} finally {
    if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
}
