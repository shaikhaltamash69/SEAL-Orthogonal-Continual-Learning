# Run experiments in batches of 2 to avoid overloading the system
# This script runs 2 experiments, waits for them to complete, then runs the next 2

$projectPath = "C:\Users\Admin\Desktop\seal"

# Batch 1: C4 seeds 7 and 123
Write-Host "`n=== BATCH 1: Running C4 seeds 7 and 123 ===" -ForegroundColor Cyan
$job1 = Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectPath'; python scripts/run_config.py --config configs/v2/config_c4_olora_selfgen.json --seed 7" -PassThru
Start-Sleep -Seconds 3
$job2 = Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectPath'; python scripts/run_config.py --config configs/v2/config_c4_olora_selfgen.json --seed 123" -PassThru

Write-Host "Waiting for Batch 1 to complete..." -ForegroundColor Yellow
Write-Host "This will take about 40-50 minutes. You can close THIS window, but DON'T close the experiment windows!" -ForegroundColor Yellow

# Wait for both to finish (check every 2 minutes)
while ($true) {
    Start-Sleep -Seconds 120
    $proc1 = Get-Process -Id $job1.Id -ErrorAction SilentlyContinue
    $proc2 = Get-Process -Id $job2.Id -ErrorAction SilentlyContinue
    
    if (-not $proc1 -and -not $proc2) {
        Write-Host "`n✅ Batch 1 complete!" -ForegroundColor Green
        break
    }
}

# Batch 2: C5 seeds 42 and 7
Write-Host "`n=== BATCH 2: Running C5 seeds 42 and 7 ===" -ForegroundColor Cyan
$job3 = Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectPath'; python scripts/run_config.py --config configs/v2/config_c5_lori_selfgen.json --seed 42" -PassThru
Start-Sleep -Seconds 3
$job4 = Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectPath'; python scripts/run_config.py --config configs/v2/config_c5_lori_selfgen.json --seed 7" -PassThru

Write-Host "Waiting for Batch 2 to complete..." -ForegroundColor Yellow

while ($true) {
    Start-Sleep -Seconds 120
    $proc3 = Get-Process -Id $job3.Id -ErrorAction SilentlyContinue
    $proc4 = Get-Process -Id $job4.Id -ErrorAction SilentlyContinue
    
    if (-not $proc3 -and -not $proc4) {
        Write-Host "`n✅ Batch 2 complete!" -ForegroundColor Green
        break
    }
}

# Batch 3: C5 seed 123 and C6 seed 42
Write-Host "`n=== BATCH 3: Running C5 seed 123 and C6 seed 42 ===" -ForegroundColor Cyan
$job5 = Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectPath'; python scripts/run_config.py --config configs/v2/config_c5_lori_selfgen.json --seed 123" -PassThru
Start-Sleep -Seconds 3
$job6 = Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectPath'; python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 42" -PassThru

Write-Host "Waiting for Batch 3 to complete..." -ForegroundColor Yellow

while ($true) {
    Start-Sleep -Seconds 120
    $proc5 = Get-Process -Id $job5.Id -ErrorAction SilentlyContinue
    $proc6 = Get-Process -Id $job6.Id -ErrorAction SilentlyContinue
    
    if (-not $proc5 -and -not $proc6) {
        Write-Host "`n✅ Batch 3 complete!" -ForegroundColor Green
        break
    }
}

# Batch 4: C6 seeds 7 and 123
Write-Host "`n=== BATCH 4: Running C6 seeds 7 and 123 ===" -ForegroundColor Cyan
$job7 = Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectPath'; python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 7" -PassThru
Start-Sleep -Seconds 3
$job8 = Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectPath'; python scripts/run_config.py --config configs/v2/config_c6_lori_planned.json --seed 123" -PassThru

Write-Host "Waiting for Batch 4 to complete..." -ForegroundColor Yellow

while ($true) {
    Start-Sleep -Seconds 120
    $proc7 = Get-Process -Id $job7.Id -ErrorAction SilentlyContinue
    $proc8 = Get-Process -Id $job8.Id -ErrorAction SilentlyContinue
    
    if (-not $proc7 -and -not $proc8) {
        Write-Host "`n✅ Batch 4 complete!" -ForegroundColor Green
        break
    }
}

Write-Host "`n🎉 ALL 8 EXPERIMENTS COMPLETE!" -ForegroundColor Green
Write-Host "Run: python compile_results.py --protocol 2" -ForegroundColor Cyan
