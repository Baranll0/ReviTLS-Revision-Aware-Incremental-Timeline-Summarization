# ReviTLS-Fast (v4) on the RTX 5080 machine. Writes only to outputs\v4.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_v4_5080.ps1 -Stage all
#
# all = check, natural, chains, multisource, t17, crisis. An interrupted run is resumed by the same command.

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("all", "check", "natural", "chains", "multisource", "t17", "crisis")]
    [string]$Stage
)

$ErrorActionPreference = "Stop"
$Seed = 20261229   # never used before
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Create the venv first (see docs/RUN_ON_5080.md)." }
New-Item -ItemType Directory -Force outputs\v4, outputs\dry | Out-Null
$env:REVITLS_DISABLE_INNER_TQDM = "1"

function Invoke-Py {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "Stopped with exit code ${LASTEXITCODE}: python $args" }
}

function Invoke-Stage([string]$Name) {
    Write-Host "=== $Name  $(Get-Date -Format 'HH:mm')" -ForegroundColor Cyan
    if ($Name -eq "check") {
        Invoke-Py -c "import z3; print('Z3', z3.get_version_string())"
        Invoke-Py -m pytest -q
        Invoke-Py scripts\run_fast.py --suite chains --seed 20261228 --limit 12 --require-change --fresh --output outputs/v4/smoke.json
    }
    else { Invoke-Py scripts\run_fast.py --suite $Name --seed $Seed --output "outputs/v4/$Name.json" }
}

$dirty = git status --porcelain -- src scripts configs
if ($dirty) { throw "Commit code and config changes first, so each result records the exact code:`n$dirty" }
if ($Stage -eq "all") {
    foreach ($s in "check", "natural", "chains", "multisource", "t17", "crisis") { Invoke-Stage $s }
    Write-Host "All stages finished. Push outputs\v4." -ForegroundColor Green
}
else { Invoke-Stage $Stage }
