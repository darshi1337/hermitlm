# Fit decision heads for the QLoRA-merged variant.
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$ckpt = "checkpoints/qlora_merged_model.pt"
$probe = "checkpoints/qlora_decision_probe.pt"

function Run-Step([string]$name, [string]$command) {
    Write-Host "== $name =="
    Invoke-Expression $command
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE)" }
}

Run-Step "merge" "python scripts/merge_lora_checkpoint.py --adapter checkpoints/qlora_adapter.pt --out checkpoints/qlora_merged_model.pt"
Run-Step "probe" "python scripts/train_probe.py --checkpoint $ckpt --tokenizer data/tokenizer.json --train data/train.jsonl --per-class 1500 --per-fine 400 --out $probe"
Run-Step "tool_probe" "python scripts/train_tool_probe.py --checkpoint $ckpt --tokenizer data/tokenizer.json --train data/tool_train.jsonl --eval data/tool_eval.jsonl --out checkpoints/qlora_decision_tool_probe.pt"
Run-Step "aux_heads" "python scripts/train_yes_score_heads.py --checkpoint $ckpt --probe $probe --score-n 2000"
Run-Step "prior" "python scripts/fit_probe_prior.py --checkpoint $ckpt --probe $probe --max-n 4000"
Run-Step "thresholds" "python scripts/fit_decision_thresholds.py --checkpoint $ckpt --probe $probe --max-n 1000 --target-error 0.1"
Run-Step "export" "python scripts/export_probe.py --probe $probe --output web/probe-qlora.json"
Write-Host "QLoRA probe artifacts ready."
