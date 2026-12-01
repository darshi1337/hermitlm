# Append one concise progress line per invocation (scheduled every minute).
# Reads eval_out/train_status.json (written by hermitlm/training/train.py) and
# eval_out/rope_pipeline_status.json (written by scripts/rope_retrain.ps1).
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$trainFile = Join-Path $root "eval_out\train_status.json"
$pipelineFile = Join-Path $root "eval_out\rope_pipeline_status.json"
$outFile = Join-Path $root "eval_out\rope_retrain_progress.log"
$latestFile = Join-Path $root "eval_out\rope_retrain_latest.txt"

function Format-Optional($value, [string]$format) {
    if ($null -eq $value) { return "--" }
    return ([double]$value).ToString($format)
}

function Format-Seconds($value) {
    if ($null -eq $value) { return "--" }
    return [TimeSpan]::FromSeconds([double]$value).ToString("hh\:mm\:ss")
}

$pipeline = $null
if (Test-Path $pipelineFile) {
    try { $pipeline = Get-Content $pipelineFile -Raw | ConvertFrom-Json } catch { $pipeline = $null }
}

$train = $null
if (Test-Path $trainFile) {
    try { $train = Get-Content $trainFile -Raw | ConvertFrom-Json } catch { $train = $null }
}

$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
$parts = @("[$stamp]")

if ($null -ne $pipeline) {
    $parts += "stage=$($pipeline.stage)"
    $parts += "pipeline=$($pipeline.status)"
}

if ($null -ne $train) {
    $progress = if ($null -ne $train.progress) { [double]$train.progress } else { 0.0 }
    $pct = [math]::Round($progress * 100.0, 1)
    $parts += "sft=$($train.status)"
    $parts += "step=$($train.step)/$($train.max_steps)"
    $parts += "($pct%)"
    $parts += "train=$(Format-Optional $train.train_loss '0.0000')"
    $parts += "eval=$(Format-Optional $train.eval_loss '0.0000')"
    $parts += "best=$(Format-Optional $train.best_eval '0.0000')"
    if ($train.beta_range) { $parts += "beta=$($train.beta_range)" }
    $parts += "elapsed=$(Format-Seconds $train.elapsed_sec)"
    $parts += "eta=$(Format-Seconds $train.eta_sec)"
    if ($train.error) { $parts += "error=$($train.error)" }
} elseif ($null -ne $pipeline) {
    if ($pipeline.detail) { $parts += "detail=$($pipeline.detail)" }
} else {
    $parts += "waiting for eval_out/train_status.json"
}

$line = $parts -join " "
# Retry briefly if the retrain pipeline is appending to the same directory.
foreach ($target in @(@($outFile, $true), @($latestFile, $false))) {
    $path = $target[0]
    $append = $target[1]
    $attempt = 0
    while ($true) {
        try {
            $content = $line + [Environment]::NewLine
            if ($append) {
                [System.IO.File]::AppendAllText($path, $content, [System.Text.UTF8Encoding]::new($false))
            } else {
                [System.IO.File]::WriteAllText($path, $content, [System.Text.UTF8Encoding]::new($false))
            }
            break
        } catch {
            $attempt++
            if ($attempt -ge 10) { throw }
            Start-Sleep -Milliseconds 200
        }
    }
}
Write-Host $line
