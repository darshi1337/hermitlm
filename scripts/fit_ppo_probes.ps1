$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$variants = @(
    @{ Name = "ppo"; Checkpoint = "checkpoints/ppo_final.pt" },
    @{ Name = "lora_ppo"; Checkpoint = "checkpoints/lora_ppo_final.pt" },
    @{ Name = "qlora_ppo"; Checkpoint = "checkpoints/qlora_ppo_final.pt" }
)

foreach ($variant in $variants) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File scripts\fit_variant_probes.ps1 -Name $variant.Name -Checkpoint $variant.Checkpoint
    if ($LASTEXITCODE -ne 0) { throw "probe fit failed for $($variant.Name)" }
}
Write-Host "PPO probes ready."
