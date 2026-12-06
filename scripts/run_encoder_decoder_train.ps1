$ErrorActionPreference = "Continue"
$env:HERMIT_TRAIN_DEVICE = "xpu"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$log = Join-Path $root "eval_out\encoder_decoder_train.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

if (-not (Test-Path data\seq2seq_train.jsonl)) {
    python scripts/build_seq2seq_data.py 2>&1 | ForEach-Object { Write-Host $_ }
}

python -u scripts/train_encoder_decoder.py `
    --train data/seq2seq_train.jsonl `
    --eval data/seq2seq_eval.jsonl `
    --tokenizer data/tokenizer.json `
    --out checkpoints/encoder_decoder.pt `
    --max-steps 2000 `
    --batch-size 16 `
    --device xpu 2>&1 | ForEach-Object {
    $line = $_.ToString()
    [System.IO.File]::AppendAllText($log, $line + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
    Write-Host $line
}

if ($LASTEXITCODE -ne 0) { throw "encoder-decoder training failed (exit $LASTEXITCODE)" }
