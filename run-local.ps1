$ErrorActionPreference = 'Stop'
$runtime = Get-Content -LiteralPath "$HOME/.cache/codex-runtimes/codex-primary-runtime/selected-framework"
$python = Join-Path $runtime 'dependencies/python/python.exe'
$originalPath = $env:PYTHONPATH
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYTHONPATH = "$PSScriptRoot/../local_lib;$PSScriptRoot/../ng_lib"
    & $python -B -m @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
} finally {
    $env:PYTHONPATH = $originalPath
    Pop-Location
}
