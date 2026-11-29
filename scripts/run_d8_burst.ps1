# run_d8_burst.ps1
# D8, second axis: failure boundary over burst size x telemetry delay.
#
# The delay axis at 4x burst is already covered by the final matrix
# (results\attempt_13..15, 9 replicates). This script adds the other burst
# sizes with every other setting identical to that matrix: base rate 1.8 req/s,
# batch 16, SLO 5 s / 5 % budget, 120 s runs, long-context prompts and the
# capacity model of attempt_15. Only --burst-multiplier changes.
#
#   burst peak = 1.8 x multiplier req/s; the top clock serves about 8 req/s
#   2x -> 3.6 (45 %)   3x -> 5.4 (68 %)   4x -> 7.2 (90 %, done)   5x -> 9.0 (overload)
#
# Default: 3 multipliers x 4 delays x 2 controllers x 3 seeds = 72 runs, plus
# static_high (max clock, no control) once per multiplier and seed = 9 runs.
# About 2.2 min per run, so roughly 3 h. Run order is shuffled within each
# seed (fixed shuffle), so slow drift does not line up with one condition.
# A run whose requests CSV exists is skipped: start it again after a stop.
#
# Run from an Administrator PowerShell (clock locking needs it):
#   .\scripts\run_d8_burst.ps1
#   .\scripts\run_d8_burst.ps1 -Multipliers 5 -Seeds 41        # one slice
#   .\scripts\run_d8_burst.ps1 -DryRun                         # list the runs only
# Then build the map (the second line makes the README figure, bursts 2-4x):
#   python src\analyze_burst_size.py
#   python src\analyze_burst_size.py --plot-multipliers 2 3 4 --fig docs\img\d8_failure_map.png

param(
    [string]$Seeds = "41,42,43",
    [string]$Multipliers = "2,3,5",
    [string]$Delays = "0,500,1250,2500",
    [string]$Controllers = "naive_slo,robust",
    [switch]$NoStatic,
    [string]$Out = "results\d8_burst_size",
    [string]$Python = "python",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)   # repository root
Set-Location $Root

# "powershell -File" passes a comma list as one string, so split it here.
function Split-List([string]$s) { @($s -split "[,\s]+" | Where-Object { $_ -ne "" }) }
$seedList  = @(Split-List $Seeds       | ForEach-Object { [int]$_ })
$multList  = @(Split-List $Multipliers | ForEach-Object { [double]$_ })
$delayList = @(Split-List $Delays      | ForEach-Object { [int]$_ })
$ctrlList  = @(Split-List $Controllers)

$Cap = Join-Path $Root "results\attempt_15\capacity.json"
$OutDir = Join-Path $Root $Out
if (-not (Test-Path $Cap)) { Write-Host "Capacity file missing: $Cap" -ForegroundColor Red; exit 1 }

$common = @("--workload", "sharp_burst",
            "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--batch-size", "16",
            "--prompts-file", "prompts/long_context.jsonl",
            "--slo-target", "5.0", "--budget-ratio", "0.05",
            "--base-rate", "1.8",
            "--duration", "120", "--warmup", "10",
            "--static-efficient-mhz", "2122", "--capacity-file", $Cap,
            "--results-dir", $OutDir)

function Format-Mult([double]$m) { ($m.ToString("0.##", [Globalization.CultureInfo]::InvariantCulture)) -replace "\.", "p" }

# Build the job list: per seed, every (controller, delay, multiplier) plus
# static_high per multiplier, then a fixed shuffle within the seed.
$jobs = @()
foreach ($s in $seedList) {
    $seedJobs = @()
    foreach ($m in $multList) {
        foreach ($c in $ctrlList) {
            foreach ($d in $delayList) { $seedJobs += ,@($s, $c, $d, $m) }
        }
        if (-not $NoStatic) { $seedJobs += ,@($s, "static_high", 0, $m) }
    }
    $rng = [System.Random]::new($s)
    $jobs += @($seedJobs | Sort-Object { $rng.Next() })
}

$total = $jobs.Count
$todo = @($jobs | Where-Object {
    $runId = "{0}_d{1}_sharp_burst_b{2}_s{3}" -f $_[1], $_[2], (Format-Mult $_[3]), $_[0]
    -not (Test-Path (Join-Path $OutDir "${runId}_requests.csv"))
}).Count
Write-Host "$total runs planned, $todo still to run, about $([math]::Ceiling($todo * 2.2)) min. Output: $OutDir" -ForegroundColor Cyan

if ($DryRun) {
    $i = 0
    foreach ($job in $jobs) {
        $s, $c, $d, $m = $job; $i++
        $runId = "{0}_d{1}_sharp_burst_b{2}_s{3}" -f $c, $d, (Format-Mult $m), $s
        $done = Test-Path (Join-Path $OutDir "${runId}_requests.csv")
        Write-Host ("[{0,3}/{1}] {2}{3}" -f $i, $total, $runId, $(if ($done) { "  (exists, skip)" } else { "" }))
    }
    exit 0
}

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { Write-Host "Open PowerShell as Administrator and run this again." -ForegroundColor Red; exit 1 }

New-Item -ItemType Directory -Force $OutDir | Out-Null
$env:PYTHONIOENCODING = "utf-8"
Start-Transcript -Path (Join-Path $OutDir "run_d8.log") -Append | Out-Null
$i = 0; $failed = @(); $t0 = Get-Date
try {
    foreach ($job in $jobs) {
        $s, $c, $d, $m = $job
        $i++
        $runId = "{0}_d{1}_sharp_burst_b{2}_s{3}" -f $c, $d, (Format-Mult $m), $s
        if (Test-Path (Join-Path $OutDir "${runId}_requests.csv")) { Write-Host "[$i/$total] skip $runId (exists)"; continue }
        $el = [math]::Round(((Get-Date) - $t0).TotalMinutes)
        Write-Host "`n[$i/$total] $runId  (burst ${m}x, delay $d ms), elapsed $el min" -ForegroundColor Cyan
        $mArg = $m.ToString([Globalization.CultureInfo]::InvariantCulture)
        & $Python src\run_experiment.py @common --controller $c --delay-ms $d --seed $s `
            --burst-multiplier $mArg --run-id $runId
        if ($LASTEXITCODE -eq 2) { Write-Host "Clock lock failed; stopping." -ForegroundColor Red; exit 2 }
        if ($LASTEXITCODE -ne 0) { $failed += $runId }
    }
    Write-Host "`nDone in $([math]::Round(((Get-Date) - $t0).TotalMinutes)) min. Failed: $($failed.Count) $($failed -join ', ')" -ForegroundColor Green
    Write-Host "Next: python src\analyze_burst_size.py" -ForegroundColor Green
}
finally {
    nvidia-smi -rgc | Out-Null   # never leave the GPU clock locked
    Stop-Transcript | Out-Null
}
