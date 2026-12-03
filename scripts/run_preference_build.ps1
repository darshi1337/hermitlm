$ErrorActionPreference = "Continue"
$env:HERMIT_TRAIN_DEVICE = "cpu"
$env:PREF_DEVICE = "cpu"
$env:PREF_PPO_ITER = "20"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$log = Join-Path $root "eval_out\preference_build.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

python -u scripts/build_preference_models.py 2>&1 | ForEach-Object {
    $line = $_.ToString()
    [System.IO.File]::AppendAllText($log, $line + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
    Write-Host $line
}

if ($LASTEXITCODE -ne 0) { throw "preference build failed (exit $LASTEXITCODE)" }
