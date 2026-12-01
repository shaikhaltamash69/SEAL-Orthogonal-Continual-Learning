# Script to launch all 8 missing Protocol 2 experiments in separate PowerShell windows
# Run this from an external PowerShell (not Kiro terminal)

$commands = @(
    "python scripts/run_config.py --config configs/v2/config_c4_olora_selfgen.json --seed 7",
    "python scripts/run_config.py --config configs/v2/config_c4_olora_selfgen.json --seed 123",
    "python scripts/run_config.py --config configs/v2/config_c5_lori_selfgen.json --seed 42",
    "python scripts/run_config.py --config configs/v2/config_c5_lori_selfgen.json --seed 7",
    "python scripts/run_config.py --config configs/v2/config_c5_lori_selfgen.json --seed 123",
    "python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 42",
    "python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 7",
    "python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 123"
)

$projectPath = "C:\Users\Admin\Desktop\seal"

foreach ($cmd in $commands) {
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectPath'; $cmd"
    Start-Sleep -Seconds 2
}

Write-Host "`n✓ Launched 8 PowerShell windows" -ForegroundColor Green
Write-Host "These will keep running even if you close Kiro or this window." -ForegroundColor Yellow
