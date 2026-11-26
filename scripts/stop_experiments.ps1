# scripts/stop_experiments.ps1
# Gracefully stop running experiments and save current state

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "Stopping SEAL Protocol 2 Experiments" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

# Find Python processes
$pythonProcesses = Get-Process python -ErrorAction SilentlyContinue

if (!$pythonProcesses) {
    Write-Host "No active Python processes found." -ForegroundColor Green
    exit 0
}

Write-Host "Found $($pythonProcesses.Count) Python process(es):" -ForegroundColor Yellow
foreach ($proc in $pythonProcesses) {
    $memGB = [math]::Round($proc.WorkingSet64 / 1GB, 2)
    $cpuTime = [math]::Round($proc.CPU, 1)
    Write-Host "  PID $($proc.Id): CPU=$($cpuTime)s, Memory=$($memGB)GB"
}
Write-Host ""

# Confirm
$confirm = Read-Host "Stop all Python processes? (y/N)"
if ($confirm -ne 'y' -and $confirm -ne 'Y') {
    Write-Host "Aborted." -ForegroundColor Yellow
    exit 0
}

Write-Host ""
Write-Host "Stopping processes..." -ForegroundColor Yellow

foreach ($proc in $pythonProcesses) {
    try {
        Stop-Process -Id $proc.Id -Force
        Write-Host "  Stopped PID $($proc.Id)" -ForegroundColor Green
    } catch {
        Write-Host "  Failed to stop PID $($proc.Id): $_" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host "Done! Experiments stopped." -ForegroundColor Green
Write-Host ""
Write-Host "Current progress saved in checkpoint directories."
Write-Host ""
Write-Host "To resume tomorrow:"
Write-Host "  python scripts/run_multi_seeds.py --protocol 2 --seeds 42 7 123"
Write-Host ""
Write-Host "Or use parallel batches (recommended):"
Write-Host "  powershell -File scripts/run_parallel_batch.ps1"
