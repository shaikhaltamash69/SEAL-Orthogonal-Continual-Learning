# Protocol 2 Runner with Progress Display
# Usage: .\run_protocol2_with_progress.ps1

$startTime = Get-Date
$totalRuns = 27  # 9 configs × 3 seeds

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  SEAL Protocol 2 Experiment Suite" -ForegroundColor Cyan
Write-Host "  Total runs: $totalRuns (9 configs × 3 seeds)" -ForegroundColor Cyan
Write-Host "  Estimated time: 2-2.5 hours" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

# Start the main process in background
$job = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    python scripts/run_multi_seeds.py --protocol 2 --seeds 42 7 123
}

Write-Host "✅ Protocol 2 started (Job ID: $($job.Id))" -ForegroundColor Green
Write-Host ""
Write-Host "Monitoring progress... (Press Ctrl+C to stop monitoring, job continues)" -ForegroundColor Yellow
Write-Host ""

# Monitor progress
$lastCount = 0
while ($job.State -eq 'Running') {
    Clear-Host
    
    $elapsed = (Get-Date) - $startTime
    $elapsedStr = "{0:hh\:mm\:ss}" -f $elapsed
    
    Write-Host "======================================================================" -ForegroundColor Cyan
    Write-Host "  PROTOCOL 2 PROGRESS MONITOR" -ForegroundColor Cyan
    Write-Host "======================================================================" -ForegroundColor Cyan
    Write-Host ""
    
    # Count completed runs
    $completed = @(Get-ChildItem results/*_seed*_2026*/run_log.json -ErrorAction SilentlyContinue | Where-Object {
        try {
            $content = Get-Content $_.FullName -Raw | ConvertFrom-Json
            $null -ne $content.end_time
        } catch {
            $false
        }
    }).Count
    
    $remaining = $totalRuns - $completed
    $percentComplete = [math]::Round($completed / $totalRuns * 100, 1)
    
    # Estimate time remaining
    if ($completed -gt 0) {
        $avgTimePerRun = $elapsed.TotalSeconds / $completed
        $estimatedRemaining = New-TimeSpan -Seconds ($avgTimePerRun * $remaining)
        $etaStr = "{0:hh\:mm\:ss}" -f $estimatedRemaining
    } else {
        $etaStr = "Calculating..."
    }
    
    # Progress bar
    $barLength = 50
    $filledLength = [math]::Floor($barLength * $completed / $totalRuns)
    $bar = "█" * $filledLength + "░" * ($barLength - $filledLength)
    
    Write-Host "Progress:" -ForegroundColor Green
    Write-Host "  [$bar] $percentComplete%" -ForegroundColor Yellow
    Write-Host "  Completed: $completed / $totalRuns runs" -ForegroundColor Cyan
    Write-Host "  Remaining: $remaining runs" -ForegroundColor Magenta
    Write-Host ""
    
    Write-Host "Timing:" -ForegroundColor Green
    Write-Host "  Elapsed:   $elapsedStr" -ForegroundColor Cyan
    Write-Host "  ETA:       $etaStr" -ForegroundColor Magenta
    Write-Host ""
    
    # Show recently completed
    Write-Host "Recent Activity:" -ForegroundColor Green
    $recent = Get-ChildItem results/*_seed*_2026*/run_log.json -ErrorAction SilentlyContinue | 
        Sort-Object LastWriteTime -Descending | 
        Select-Object -First 5
    
    foreach ($logFile in $recent) {
        try {
            $log = Get-Content $logFile.FullName -Raw | ConvertFrom-Json
            $runName = $logFile.Directory.Name
            
            if ($log.end_time) {
                $finalAcc = if ($log.accuracy_matrix) {
                    $lastStep = ($log.accuracy_matrix.PSObject.Properties.Name | Measure-Object -Maximum).Maximum
                    $accs = $log.accuracy_matrix.$lastStep.PSObject.Properties.Value
                    $mean = ($accs | Measure-Object -Average).Average
                    "{0:P1}" -f $mean
                } else { "N/A" }
                Write-Host "  ✅ $runName (Final: $finalAcc)" -ForegroundColor Green
            } else {
                $currentStep = ($log.steps.PSObject.Properties.Name | Measure-Object -Maximum).Maximum
                Write-Host "  🔄 $runName (Step $currentStep/14...)" -ForegroundColor Yellow
            }
        } catch {
            Write-Host "  ⚠️ $($logFile.Directory.Name) (parsing...)" -ForegroundColor DarkYellow
        }
    }
    
    Write-Host ""
    Write-Host "Press Ctrl+C to stop monitoring (experiment continues in background)" -ForegroundColor DarkGray
    Write-Host ""
    
    # Speed notification if new run completed
    if ($completed -gt $lastCount) {
        $newCompleted = $completed - $lastCount
        Write-Host "🎉 $newCompleted new run(s) completed!" -ForegroundColor Green
        $lastCount = $completed
    }
    
    Start-Sleep -Seconds 5
}

# Job completed
Clear-Host
$totalTime = (Get-Date) - $startTime
$totalTimeStr = "{0:hh\:mm\:ss}" -f $totalTime

Write-Host "======================================================================" -ForegroundColor Green
Write-Host "  🎉 PROTOCOL 2 COMPLETE!" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "Total time: $totalTimeStr" -ForegroundColor Cyan
Write-Host "Runs completed: $totalRuns" -ForegroundColor Cyan
Write-Host ""

# Get job output
$output = Receive-Job -Job $job
Write-Host "Output:" -ForegroundColor Yellow
Write-Host $output
Write-Host ""

# Show summary
Write-Host "Next steps:" -ForegroundColor Magenta
Write-Host "  1. python compile_results.py --protocol 2" -ForegroundColor White
Write-Host "  2. python scripts/generate_figures.py" -ForegroundColor White
Write-Host "  3. python tools/bootstrap_ci.py --config-arm1 C3 --config-arm2 C4 --metric final_accuracy" -ForegroundColor White
Write-Host ""

Remove-Job -Job $job
