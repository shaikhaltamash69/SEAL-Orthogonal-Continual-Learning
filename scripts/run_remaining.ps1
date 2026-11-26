# Run the remaining 5 Protocol 2 experiments sequentially

$remainingRuns = @(
    @{config="configs/v2/config_c9_lori_random.json"; seed=7},
    @{config="configs/v2/config_c9_lori_random.json"; seed=123},
    @{config="configs/v2/config_c10_lori_dispersed.json"; seed=42},
    @{config="configs/v2/config_c10_lori_dispersed.json"; seed=7},
    @{config="configs/v2/config_c10_lori_dispersed.json"; seed=123}
)

Write-Host "======================================================================"
Write-Host "Running Final 5 Protocol 2 Experiments"
Write-Host "======================================================================"
Write-Host "Estimated time: ~6-7 hours (LoRI methods are slow)"
Write-Host ""

$completed = 0
$total = $remainingRuns.Count

foreach ($run in $remainingRuns) {
    $completed++
    $configName = [System.IO.Path]::GetFileNameWithoutExtension($run.config)
    
    Write-Host ""
    Write-Host "[$completed/$total] Running: $configName seed=$($run.seed)"
    Write-Host "----------------------------------------------------------------------"
    
    $startTime = Get-Date
    
    python scripts/run_config.py $run.config --seed $run.seed
    
    $elapsed = (Get-Date) - $startTime
    $elapsedStr = "{0:hh\:mm\:ss}" -f $elapsed
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "COMPLETE: $configName seed=$($run.seed) (took $elapsedStr)" -ForegroundColor Green
    } else {
        Write-Host "FAILED: $configName seed=$($run.seed) (exit code $LASTEXITCODE)" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host "======================================================================"
Write-Host "All 5 runs complete!"
Write-Host "======================================================================"
