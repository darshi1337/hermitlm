# Full RoPE retrain on this machine's Intel Arc GPU (PyTorch XPU).
# Resume-safe: completed stages are recorded in eval_out/rope_retrain_done.txt
# and skipped on the next run. Every line is appended to
# eval_out/rope_retrain.log; scripts/log_rope_progress.ps1 snapshots it once a
# minute into eval_out/rope_retrain_progress.log.
$ErrorActionPreference = "Stop"
$env:HERMIT_TRAIN_DEVICE = if ($env:HERMIT_TRAIN_DEVICE) { $env:HERMIT_TRAIN_DEVICE } else { "xpu" }
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$stateDir = Join-Path $root "eval_out"
New-Item -ItemType Directory -Force -Path $stateDir | Out-Null
$stateFile = Join-Path $stateDir "rope_retrain_done.txt"
$completeFile = Join-Path $stateDir "rope_retrain_complete.txt"
$logFile = Join-Path $stateDir "rope_retrain.log"
$pipelineFile = Join-Path $stateDir "rope_pipeline_status.json"

if (Test-Path $completeFile) {
    Write-Host "RoPE retrain already marked complete. Delete $completeFile to run again."
    exit 0
}

# Append without holding a provider stream open; retry briefly if another
# process (the minute monitor or an editor) has the file locked.
function Write-LogLine([string]$line) {
    $attempt = 0
    while ($true) {
        try {
            [System.IO.File]::AppendAllText(
                $logFile,
                $line + [Environment]::NewLine,
                [System.Text.UTF8Encoding]::new($false)
            )
            return
        } catch {
            $attempt++
            if ($attempt -ge 10) { throw }
            Start-Sleep -Milliseconds 200
        }
    }
}

function Log([string]$message) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $message"
    Write-LogLine $line
    Write-Host $line
}

function Write-PipelineStatus([string]$stage, [string]$status, [string]$detail = "") {
    @{
        stage = $stage
        status = $status
        detail = $detail
        updated_at = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        updated_iso = (Get-Date -Format "yyyy-MM-ddTHH:mm:ss")
    } | ConvertTo-Json | Set-Content -Path $pipelineFile -Encoding utf8
}

function Test-Step([string]$name) {
    return (Test-Path $stateFile) -and ((Get-Content $stateFile) -contains $name)
}

function Mark-Step([string]$name) {
    $attempt = 0
    while ($true) {
        try {
            [System.IO.File]::AppendAllText(
                $stateFile,
                $name + [Environment]::NewLine,
                [System.Text.UTF8Encoding]::new($false)
            )
            return
        } catch {
            $attempt++
            if ($attempt -ge 10) { throw }
            Start-Sleep -Milliseconds 200
        }
    }
}

function Invoke-Step([string]$name, [scriptblock]$body) {
    if (Test-Step $name) {
        Log "== SKIP $name (already done) =="
        return
    }

    Write-PipelineStatus $name "running"
    Log "== RUN $name =="

    # Native tools print warnings to stderr. Under ErrorActionPreference=Stop
    # PowerShell turns those into terminating errors when 2>&1 is used, so
    # relax the preference for the child and rely on explicit exit codes.
    $oldPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $body 2>&1 | ForEach-Object {
            $line = $_.ToString()
            Write-LogLine $line
            Write-Host $line
        }
    } finally {
        $ErrorActionPreference = $oldPreference
    }

    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-PipelineStatus $name "failed" "exit $code"
        throw "$name failed (exit $code)"
    }

    Mark-Step $name
    Write-PipelineStatus $name "done"
    Log "== DONE $name =="
}

# Keep the absolute-position model and its probes available for comparison.
$legacyDir = Join-Path $root "checkpoints\legacy_absolute"
New-Item -ItemType Directory -Force -Path $legacyDir | Out-Null
foreach ($file in @("best_model.pt", "decision_probe.pt", "decision_tool_probe.pt", "config.json")) {
    $source = Join-Path $root "checkpoints\$file"
    $target = Join-Path $legacyDir $file
    if ((Test-Path $source) -and -not (Test-Path $target)) {
        Copy-Item $source $target
        Log "backed up checkpoints/$file -> checkpoints/legacy_absolute/$file"
    }
}

Write-PipelineStatus "sft" "running"
Invoke-Step "sft" {
    python -m hermitlm.training.train
}

Invoke-Step "probes" {
    python scripts/train_probe.py --checkpoint checkpoints/best_model.pt --tokenizer data/tokenizer.json --train data/train.jsonl --per-class 1500 --per-fine 400 --out checkpoints/decision_probe.pt
}

Invoke-Step "tool_probe" {
    python scripts/train_tool_probe.py --checkpoint checkpoints/best_model.pt --tokenizer data/tokenizer.json --train data/tool_train.jsonl --eval data/tool_eval.jsonl --out checkpoints/decision_tool_probe.pt
}

Invoke-Step "aux_heads" {
    python scripts/train_yes_score_heads.py --score-n 6000 --probe checkpoints/decision_probe.pt
}

Invoke-Step "prior" {
    python scripts/fit_probe_prior.py --max-n 4000
}

Invoke-Step "thresholds" {
    python scripts/fit_decision_thresholds.py --max-n 1000 --target-error 0.1
}

Invoke-Step "evals" {
    python scripts/eval.py --checkpoint checkpoints/best_model.pt --out-dir eval_out/sft
    if ($LASTEXITCODE -ne 0) { return }
    python scripts/eval_decision.py --method probe --max-n 5000 --cal-n 1000 --bootstrap 1000 --out-dir eval_out/decision_probe
    if ($LASTEXITCODE -ne 0) { return }
    python scripts/eval_decision.py --eval data/human_eval.jsonl --method probe --max-n 126 --cal-n 60 --bootstrap 1000 --out-dir eval_out/human
}

Invoke-Step "onnx" {
    python scripts/export_onnx.py --output-dir web
    if ($LASTEXITCODE -ne 0) { return }
    python scripts/quantize_onnx.py --input web/model.onnx --output web/model.quant.onnx
    if ($LASTEXITCODE -ne 0) { return }
    python scripts/export_probe.py --output web/probe.json
    if ($LASTEXITCODE -ne 0) { return }
    python scripts/write_asset_manifest.py --output-dir web
}

Invoke-Step "vendor" {
    python scripts/fetch_vendor.py --output-dir web/vendor
}

Invoke-Step "tests" {
    python -m pytest -q
    if ($LASTEXITCODE -ne 0) { return }
    python -m ruff check .
}

New-Item -ItemType File -Path $completeFile -Force | Out-Null
Write-PipelineStatus "complete" "done"
Log "RoPE retrain complete. Marker: $completeFile"
