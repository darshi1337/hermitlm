param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$Checkpoint
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$probe = "checkpoints/${Name}_decision_probe.pt"
$toolProbe = "checkpoints/${Name}_decision_tool_probe.pt"

function Run-Step([string]$step, [string]$command) {
    Write-Host "== $Name $step =="
    Invoke-Expression $command
    if ($LASTEXITCODE -ne 0) { throw "$Name $step failed (exit $LASTEXITCODE)" }
}

Run-Step "probe" "python scripts/train_probe.py --checkpoint $Checkpoint --tokenizer data/tokenizer.json --train data/train.jsonl --per-class 1500 --per-fine 400 --out $probe"
Run-Step "tool_probe" "python scripts/train_tool_probe.py --checkpoint $Checkpoint --tokenizer data/tokenizer.json --train data/tool_train.jsonl --eval data/tool_eval.jsonl --out $toolProbe"
Run-Step "aux_heads" "python scripts/train_yes_score_heads.py --checkpoint $Checkpoint --probe $probe --score-n 1000"
Run-Step "prior" "python scripts/fit_probe_prior.py --checkpoint $Checkpoint --probe $probe --max-n 4000"
Run-Step "thresholds" "python scripts/fit_decision_thresholds.py --checkpoint $Checkpoint --probe $probe --max-n 1000 --target-error 0.1"
Run-Step "export" "python scripts/export_probe.py --probe $probe --output web/probe-${Name}.json"
Write-Host "$Name probes ready."
