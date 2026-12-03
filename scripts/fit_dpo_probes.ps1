$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$variants = @(
    @{ Name = "dpo"; Checkpoint = "checkpoints/dpo_final.pt" },
    @{ Name = "lora_dpo"; Checkpoint = "checkpoints/lora_dpo_final.pt" },
    @{ Name = "qlora_dpo"; Checkpoint = "checkpoints/qlora_dpo_final.pt" }
)

foreach ($variant in $variants) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File scripts\fit_variant_probes.ps1 -Name $variant.Name -Checkpoint $variant.Checkpoint
    if ($LASTEXITCODE -ne 0) { throw "probe fit failed for $($variant.Name)" }
}
Write-Host "DPO probes ready."
