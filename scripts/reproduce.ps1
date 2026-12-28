[CmdletBinding()]
param([switch]$Points, [switch]$Proof, [switch]$NoFigures)
$ErrorActionPreference = "Stop"
$run = "outputs/run_" + [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ") + "_" + $PID
function Invoke-CrackTwinPython {
    & python -B @args
    if ($LASTEXITCODE -ne 0) { throw "Python failed with exit code $LASTEXITCODE" }
}
Push-Location -LiteralPath (Join-Path $PSScriptRoot "..")
try {
    if ($Proof -and $NoFigures) { throw "Choose either -Proof or -NoFigures" }
    $opts = @("--out", $run)
    if ($Points) { $opts += "--points" }
    if ($Proof) { $opts += "--proof" }
    if ($NoFigures) { $opts += "--no-figures" }
    Invoke-CrackTwinPython "tools/verify_results.py"
    Invoke-CrackTwinPython "tests/test_queue.py"
    Invoke-CrackTwinPython "tests/test_flow.py"
    Invoke-CrackTwinPython "tools/reproduce.py" @opts
    Invoke-CrackTwinPython "tools/check_run.py" $run
} finally {
    Pop-Location
}
