# Four full SFT experiments: baseline, label smoothing, accumulation, both.
# Each run writes to its own output directory and never touches shipped checkpoints.
$ErrorActionPreference = "Continue"
$env:HERMIT_TRAIN_DEVICE = "xpu"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path (Join-Path $root "eval_out\experiments") | Out-Null

$experiments = @(
    @{ Name = "baseline"; Smoothing = "0.0"; Accum = "1"; Batch = "32" },
    @{ Name = "ls01"; Smoothing = "0.1"; Accum = "1"; Batch = "32" },
    @{ Name = "acc4"; Smoothing = "0.0"; Accum = "4"; Batch = "8" },
    @{ Name = "ls01_acc4"; Smoothing = "0.1"; Accum = "4"; Batch = "8" }
)

foreach ($exp in $experiments) {
    $name = $exp.Name
    Write-Host "== SFT experiment: $name =="
    $env:HERMIT_OUTPUT_DIR = "checkpoints/experiments/$name"
    $env:HERMIT_TRAIN_STATUS = "eval_out/experiments/${name}_status.json"
    $env:HERMIT_LABEL_SMOOTHING = $exp.Smoothing
    $env:HERMIT_GRAD_ACCUM = $exp.Accum
    $env:HERMIT_BATCH_SIZE = $exp.Batch
    $env:HERMIT_MAX_STEPS = "32000"

    $log = Join-Path $root "eval_out\experiments\$name.log"
    python -u -m hermitlm.training.train 2>&1 | ForEach-Object {
        $line = $_.ToString()
        [System.IO.File]::AppendAllText($log, $line + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
        Write-Host $line
    }
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE)" }
}
Write-Host "All SFT experiments complete."
