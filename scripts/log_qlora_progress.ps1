# Append one concise progress line per invocation (scheduled every minute).
# Reads eval_out/train_qlora_status.json, written by hermitlm/training/train_qlora.py.
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$statusFile = Join-Path $root "eval_out\train_qlora_status.json"
$outFile = Join-Path $root "eval_out\qlora_progress.log"
$latestFile = Join-Path $root "eval_out\qlora_latest.txt"

function Format-Optional($value, [string]$format) {
    if ($null -eq $value) { return "--" }
    return ([double]$value).ToString($format)
}

function Format-Seconds($value) {
    if ($null -eq $value) { return "--" }
    return [TimeSpan]::FromSeconds([double]$value).ToString("hh\:mm\:ss")
}

$status = $null
if (Test-Path $statusFile) {
    try { $status = Get-Content $statusFile -Raw | ConvertFrom-Json } catch { $status = $null }
}

$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
$parts = @("[$stamp]")
if ($null -eq $status) {
    $parts += "waiting for eval_out/train_qlora_status.json"
} else {
    $pct = if ($null -ne $status.progress) { [math]::Round([double]$status.progress * 100.0, 1) } else { 0.0 }
    $parts += "stage=$($status.stage)"
    $parts += "qlora=$($status.status)"
    $parts += "step=$($status.step)/$($status.max_steps)"
    $parts += "($pct%)"
    $parts += "train=$(Format-Optional $status.train_loss '0.0000')"
    $parts += "eval=$(Format-Optional $status.eval_loss '0.0000')"
    $parts += "base=$(Format-Optional $status.base_eval '0.0000')"
    $parts += "best=$(Format-Optional $status.best_eval '0.0000')"
    $parts += "elapsed=$(Format-Seconds $status.elapsed_sec)"
    $parts += "eta=$(Format-Seconds $status.eta_sec)"
    if ($status.error) { $parts += "error=$($status.error)" }
}

$line = $parts -join " "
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
