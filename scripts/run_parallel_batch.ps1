# scripts/run_parallel_batch.ps1
# Launch remaining Protocol 2 experiments in parallel batches to maximize GPU utilization

param(
    [int]$BatchSize = 4,
    [switch]$DryRun
)

# Remaining runs to complete (13 total)
$remainingRuns = @(
    @{config="configs/v2/config_c4_olora_selfgen.json"; seed=7},
    @{config="configs/v2/config_c4_olora_selfgen.json"; seed=123},
    @{config="configs/v2/config_c5_lori_selfgen.json"; seed=42},
    @{config="configs/v2/config_c5_lori_selfgen.json"; seed=7},
    @{config="configs/v2/config_c5_lori_selfgen.json"; seed=123},
    @{config="configs/v2/config_c6_lori_planned.json"; seed=42},
    @{config="configs/v2/config_c6_lori_planned.json"; seed=7},
    @{config="configs/v2/config_c6_lori_planned.json"; seed=123},
    @{config="configs/v2/config_c9_lori_random.json"; seed=7},
    @{config="configs/v2/config_c9_lori_random.json"; seed=123},
    @{config="configs/v2/config_c10_lori_dispersed.json"; seed=42},
    @{config="configs/v2/config_c10_lori_dispersed.json"; seed=7},
    @{config="configs/v2/config_c10_lori_dispersed.json"; seed=123}
)

$totalBatches = [Math]::Ceiling($remainingRuns.Count / $BatchSize)

Write-Host "======================================================================"
Write-Host "Protocol 2 Parallel Batch Runner"
Write-Host "======================================================================"
Write-Host "Total remaining runs: $($remainingRuns.Count)"
Write-Host "Batch size: $BatchSize experiments in parallel"
Write-Host "Estimated batches: $totalBatches"
Write-Host ""

if ($DryRun) {
    Write-Host "[DRY RUN MODE - No experiments will be launched]"
    Write-Host ""
    
    $batchNum = 1
    for ($i = 0; $i -lt $remainingRuns.Count; $i += $BatchSize) {
        Write-Host "Batch $batchNum"
        $endIdx = [Math]::Min($i + $BatchSize - 1, $remainingRuns.Count - 1)
        $batch = $remainingRuns[$i..$endIdx]
        foreach ($run in $batch) {
            $configName = [System.IO.Path]::GetFileNameWithoutExtension($run.config)
            Write-Host "  - $configName seed=$($run.seed)"
        }
        Write-Host ""
        $batchNum++
    }
    exit 0
}

# Check if any runs are currently active
Write-Host "Checking for active experiments..."
$activeProcesses = Get-Process python -ErrorAction SilentlyContinue

if ($activeProcesses) {
    $count = $activeProcesses.Count
    Write-Host "WARNING: Found $count active Python processes."
    Write-Host "These may be running experiments. Continuing will launch additional parallel runs."
    Write-Host ""
    $confirm = Read-Host "Continue anyway? (y/N)"
    if ($confirm -ne 'y' -and $confirm -ne 'Y') {
        Write-Host "Aborted."
        exit 0
    }
}

# Launch experiments in batches
$batchNum = 1

for ($i = 0; $i -lt $remainingRuns.Count; $i += $BatchSize) {
    Write-Host ""
    Write-Host "======================================================================"
    Write-Host "BATCH $batchNum of $totalBatches"
    Write-Host "======================================================================"
    
    $endIdx = [Math]::Min($i + $BatchSize - 1, $remainingRuns.Count - 1)
    $batch = $remainingRuns[$i..$endIdx]
    $batchJobs = @()
    
    # Launch all runs in this batch
    foreach ($run in $batch) {
        $configName = [System.IO.Path]::GetFileNameWithoutExtension($run.config)
        Write-Host "Launching: $configName seed=$($run.seed)"
        
        $logDir = "logs"
        if (!(Test-Path $logDir)) {
            New-Item -ItemType Directory -Path $logDir | Out-Null
        }
        
        $logFile = "$logDir/batch${batchNum}_${configName}_seed$($run.seed).log"
        
        $job = Start-Job -ScriptBlock {
            param($config, $seed, $logFile)
            $output = python scripts/run_config.py $config --seed $seed 2>&1
            $output | Out-File -FilePath $logFile -Encoding utf8
            return @{
                config = $config
                seed = $seed
                exitCode = $LASTEXITCODE
            }
        } -ArgumentList $run.config, $run.seed, $logFile
        
        $batchJobs += @{
            job = $job
            config = $configName
            seed = $run.seed
            logFile = $logFile
        }
    }
    
    Write-Host ""
    $batchCount = $batch.Count
    Write-Host "Batch $batchNum : $batchCount experiments running in parallel..."
    Write-Host "Waiting for batch to complete..."
    Write-Host ""
    
    # Monitor batch progress
    $completed = 0
    $startTime = Get-Date
    
    while ($completed -lt $batchJobs.Count) {
        Start-Sleep -Seconds 30
        
        $completed = 0
        foreach ($bj in $batchJobs) {
            if ($bj.job.State -eq 'Completed' -or $bj.job.State -eq 'Failed') {
                $completed++
            }
        }
        
        $elapsed = (Get-Date) - $startTime
        $elapsedStr = "{0:hh\:mm\:ss}" -f $elapsed
        $totalJobs = $batchJobs.Count
        Write-Host "[$elapsedStr] Batch $batchNum progress: $completed / $totalJobs complete"
    }
    
    # Collect results
    Write-Host ""
    Write-Host "Batch $batchNum complete! Results:"
    foreach ($bj in $batchJobs) {
        $result = Receive-Job -Job $bj.job
        Remove-Job -Job $bj.job
        
        if ($result.exitCode -eq 0) {
            Write-Host "  SUCCESS: $($bj.config) seed=$($bj.seed)"
        } else {
            Write-Host "  FAILED: $($bj.config) seed=$($bj.seed) (exit code $($result.exitCode))"
            Write-Host "    Log: $($bj.logFile)"
        }
    }
    
    $batchNum++
}

Write-Host ""
Write-Host "======================================================================"
Write-Host "ALL BATCHES COMPLETE"
Write-Host "======================================================================"
Write-Host ""
Write-Host "Running final progress check..."

# Final progress summary
$configs = @("C2_vanilla_lora", "C3_olora_planned", "C4_olora_selfgen", "C5_lori_selfgen", "C6_lori_planned", "C7_olora_random", "C8_olora_dispersed", "C9_lori_random", "C10_lori_dispersed")
$seeds = @(42, 7, 123)
$total = $configs.Count * $seeds.Count
$completed = 0

foreach ($config in $configs) {
    foreach ($seed in $seeds) {
        $pattern = "$config" + "_seed$seed" + "_*"
        $dirs = Get-ChildItem -Path "results" -Filter $pattern -Directory -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending
        if ($dirs) {
            $dir = $dirs[0].FullName
            $logPath = Join-Path $dir "run_log.json"
            if (Test-Path $logPath) {
                $log = Get-Content $logPath | ConvertFrom-Json
                if ($log.PSObject.Properties.Name -contains "end_time") {
                    $completed++
                }
            }
        }
    }
}

$percentComplete = [math]::Round($completed / $total * 100, 1)

Write-Host ""
Write-Host "Protocol 2 Final Status: $completed / $total runs complete ($percentComplete percent)"
Write-Host ""

if ($completed -eq $total) {
    Write-Host "ALL 27 RUNS COMPLETE! Ready to compile results."
    Write-Host ""
    Write-Host "Next steps:"
    Write-Host "  1. python compile_results.py --protocol 2"
    Write-Host "  2. python scripts/generate_figures.py"
    Write-Host "  3. python tools/bootstrap_ci.py --config-arm1 C3 --config-arm2 C4 --metric final_accuracy"
} else {
    Write-Host "Some runs may have failed. Check logs in logs directory"
}
