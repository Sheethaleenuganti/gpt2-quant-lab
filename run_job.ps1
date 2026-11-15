$ErrorActionPreference = "Stop"
$py = ".venv\Scripts\python.exe"

$steps = @(
    @("scripts/run_experiments.py", "--variant", "v3"),
    @("scripts/run_experiments.py", "--variant", "v4", "--alpha", "0.5"),
    @("scripts/run_sensitivity.py", "--mode", "w8a8"),
    @("scripts/run_sensitivity.py", "--mode", "w8_per_tensor"),
    @("scripts/run_bench.py", "--all")
)

$i = 1
foreach ($step in $steps) {
    $cmdStr = "$py $($step -join ' ')"
    Write-Host "`n[$([DateTime]::UtcNow.ToString('yyyy-MM-dd HH:mm:ssZ'))] === STEP $i/5: $cmdStr ==="
    & $py @step
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Error "Step $i failed with exit code $code - $cmdStr"
        exit $code
    }
    Write-Host "[$([DateTime]::UtcNow.ToString('yyyy-MM-dd HH:mm:ssZ'))] === STEP $i/5 COMPLETED ==="
    $i++
}

Write-Host "`n[$([DateTime]::UtcNow.ToString('yyyy-MM-dd HH:mm:ssZ'))] === ALL 5 STEPS COMPLETED SUCCESSFULLY ==="
