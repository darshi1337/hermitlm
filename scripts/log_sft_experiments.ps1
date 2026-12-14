# One line per minute summarising all four SFT experiment status files.
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$outFile = Join-Path $root "eval_out\experiments\progress.log"
$latestFile = Join-Path $root "eval_out\experiments\latest.txt"

$names = @("baseline", "ls01", "acc4", "ls01_acc4")
$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
$parts = @("[$stamp]")

foreach ($name in $names) {
    $path = Join-Path $root "eval_out\experiments\${name}_status.json"
    if (-not (Test-Path $path)) {
        $parts += "$name=waiting"
        continue
    }
    try { $s = Get-Content $path -Raw | ConvertFrom-Json } catch { $parts += "$name=error"; continue }
    $pct = if ($null -ne $s.progress) { [math]::Round([double]$s.progress * 100.0, 1) } else { 0.0 }
    $train = if ($null -ne $s.train_loss) { [double]$s.train_loss } else { [double]::NaN }
    $best = if ($null -ne $s.best_eval) { [double]$s.best_eval } else { [double]::NaN }
    $parts += ("{0}={1} {2}/{3} ({4}%) train={5:N4} best={6:N4}" -f $name, $s.status, $s.step, $s.max_steps, $pct, $train, $best)
}

$line = $parts -join " | "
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
