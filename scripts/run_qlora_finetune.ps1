# Short QLoRA fine-tune on the Intel Arc GPU with a full local log.
$ErrorActionPreference = "Continue"
$env:HERMIT_TRAIN_DEVICE = "xpu"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$log = Join-Path $root "eval_out\qlora_finetune.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

python -m hermitlm.training.train_qlora `
    --steps 400 `
    --batch-size 32 `
    --eval-interval 100 `
    --log-interval 50 `
    --out checkpoints/qlora_adapter.pt 2>&1 | ForEach-Object {
    $line = $_.ToString()
    [System.IO.File]::AppendAllText($log, $line + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
    Write-Host $line
}

if ($LASTEXITCODE -ne 0) { throw "QLoRA fine-tune failed (exit $LASTEXITCODE)" }
