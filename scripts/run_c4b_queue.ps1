# C4b Experiment Queue - 3 Seeds
# Runs C4b (O-LoRA Self-Gen Per-Task) with seeds 42, 123, 7

$ErrorActionPreference = "Stop"

Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "  C4b: O-LoRA Self-Gen (Per-Task) - 3 Seeds" -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host ""

$startTime = Get-Date
$experimentCount = 0
$failedExperiments = @()

function Run-Experiment {
    param(
        [string]$ConfigName,
        [string]$ConfigPath,
        [int]$Seed,
        [int]$ExperimentNum,
        [int]$TotalExperiments
    )
    
    $script:experimentCount++
    Write-Host ""
    Write-Host "[$ExperimentNum/$TotalExperiments] Running: $ConfigName (seed=$Seed)" -ForegroundColor Yellow
    Write-Host "---------------------------------------------------------------------" -ForegroundColor Yellow
    Write-Host ""
    
    $expStartTime = Get-Date
    
    try {
        python scripts/run_config.py --config $ConfigPath --seed $Seed
        
        if ($LASTEXITCODE -ne 0) {
            throw "Experiment failed with exit code $LASTEXITCODE"
        }
        
        $expEndTime = Get-Date
        $expDuration = $expEndTime - $expStartTime
        $durationStr = "{0:D2}:{1:D2}:{2:D2}" -f $expDuration.Hours, $expDuration.Minutes, $expDuration.Seconds
        Write-Host ""
        Write-Host "Success - Completed in $durationStr" -ForegroundColor Green
        Write-Host ""
        
    } catch {
        $expEndTime = Get-Date
        $expDuration = $expEndTime - $expStartTime
        $durationStr = "{0:D2}:{1:D2}:{2:D2}" -f $expDuration.Hours, $expDuration.Minutes, $expDuration.Seconds
        Write-Host ""
        Write-Host "FAILED after $durationStr : $_" -ForegroundColor Red
        Write-Host ""
        $script:failedExperiments += "$ConfigName (seed=$Seed)"
    }
}

# C4b: O-LoRA Self-Gen (Per-Task Real) - 3 seeds (order: 42, 7, 123)
Run-Experiment -ConfigName "C4b_olora_selfgen_pertask" -ConfigPath "configs/v3/config_c4b_olora_selfgen_pertask.json" -Seed 42 -ExperimentNum 1 -TotalExperiments 3

Run-Experiment -ConfigName "C4b_olora_selfgen_pertask" -ConfigPath "configs/v3/config_c4b_olora_selfgen_pertask.json" -Seed 7 -ExperimentNum 2 -TotalExperiments 3

Run-Experiment -ConfigName "C4b_olora_selfgen_pertask" -ConfigPath "configs/v3/config_c4b_olora_selfgen_pertask.json" -Seed 123 -ExperimentNum 3 -TotalExperiments 3

# Summary
$endTime = Get-Date
$totalDuration = $endTime - $startTime
$totalDurationStr = "{0:D2}:{1:D2}:{2:D2}" -f $totalDuration.Hours, $totalDuration.Minutes, $totalDuration.Seconds

Write-Host ""
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "  C4b QUEUE COMPLETE" -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "  Total experiments: $experimentCount" -ForegroundColor White
Write-Host "  Successful: $($experimentCount - $failedExperiments.Count)" -ForegroundColor Green

if ($failedExperiments.Count -eq 0) {
    Write-Host "  Failed: 0" -ForegroundColor Green
} else {
    Write-Host "  Failed: $($failedExperiments.Count)" -ForegroundColor Red
}

Write-Host "  Total time: $totalDurationStr" -ForegroundColor White
Write-Host ""

if ($failedExperiments.Count -gt 0) {
    Write-Host "Failed experiments:" -ForegroundColor Red
    foreach ($failed in $failedExperiments) {
        Write-Host "  - $failed" -ForegroundColor Red
    }
    Write-Host ""
}

Write-Host "Done! Run C7b and C8b queues next." -ForegroundColor Yellow
Write-Host ""
