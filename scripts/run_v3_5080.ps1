# ReviTLS v3 (claim graph + Z3) on the RTX 5080 machine. Writes only to outputs\v3.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_v3_5080.ps1 -Stage all
#
# all = check, tune, then (only if tune passes its gate) report, compare, t17. Every stage can also be run
# alone, and an interrupted stage is resumed by running the same command again.

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("all", "check", "tune", "report", "compare", "t17")]
    [string]$Stage
)

$ErrorActionPreference = "Stop"
$TuneSeed = 20261226
$ReportSeed = 20261227
$Config = "configs/hybrid_revitls_v3.yaml"
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Create the venv first (see docs/RUN_ON_5080.md)." }
New-Item -ItemType Directory -Force outputs\v3, outputs\dry | Out-Null
$env:REVITLS_DISABLE_INNER_TQDM = "1"

function Invoke-Py {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "Stopped with exit code ${LASTEXITCODE}: python $args" }
}

function Assert-CleanCode {
    $dirty = git status --porcelain -- src scripts configs
    if ($dirty) { throw "Commit code and config changes first, so each result records the exact code:`n$dirty" }
}

function Invoke-Stage([string]$Name) {
    Write-Host "=== $Name  $(Get-Date -Format 'HH:mm')" -ForegroundColor Cyan
    switch ($Name) {
        "check" {
            & $py -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('z3') is None)"
            if ($LASTEXITCODE -ne 0) {
                & $py -m pip install "z3-solver>=4.13"
                if ($LASTEXITCODE -ne 0) { uv pip install --python $py "z3-solver>=4.13" }
            }
            Invoke-Py -c "import z3; print('Z3', z3.get_version_string())"
            Invoke-Py -m pytest -q
            # One incident of each kind through the real models.
            Invoke-Py scripts\run_v3_suite.py --n-per-kind 1 --seed 1 --output outputs/v3/smoke.json --fresh --require-change
        }
        "tune" {
            Invoke-Py scripts\run_v3_suite.py --seed $TuneSeed --output outputs/v3/suite_s1.json --gate
        }
        "report" {
            Invoke-Py -c "import json, sys; sys.exit(0 if json.load(open('outputs/v3/suite_s1.json', encoding='utf-8')).get('gate', {}).get('passed') else 'tune has not passed its gate')"
            Invoke-Py scripts\run_v3_suite.py --seed $ReportSeed --output outputs/v3/suite_s2.json --baseline
        }
        "compare" {
            Invoke-Py scripts\run_chain_comparison.py --config $Config --seed $ReportSeed --output outputs/v3/chains_s2.json
        }
        "t17" {
            Invoke-Py scripts\run_fullcorpus.py --datasets t17 --dual-config $Config --systems "ReviTLS (Dual-Scale)" --output outputs/v3/t17_v3.json
        }
    }
}

Assert-CleanCode
if ($Stage -eq "all") {
    foreach ($s in "check", "tune", "report", "compare", "t17") { Invoke-Stage $s }
    Write-Host "All stages finished. Push outputs\v3." -ForegroundColor Green
}
else { Invoke-Stage $Stage }
