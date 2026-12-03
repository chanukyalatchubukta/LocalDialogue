$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$runtime = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $runtime)) {
    $runtime = Join-Path $PSScriptRoot '..\..\work\venv\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $runtime)) { $runtime = 'python' }
& $runtime serve.py @args
exit $LASTEXITCODE
