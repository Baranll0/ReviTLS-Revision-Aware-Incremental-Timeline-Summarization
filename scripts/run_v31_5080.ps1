# ReviTLS v3.1 and the real-news correction test on the RTX 5080 machine. Writes only to outputs\v31.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_v31_5080.ps1 -Stage all
#   powershell -ExecutionPolicy Bypass -File scripts\run_v31_5080.ps1 -Stage crisis      (long: run it overnight)
#
# all = check, dev, natural, t17, select, report. An interrupted stage is resumed by running the same command.

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("all", "check", "dev", "t17", "select", "natural", "report", "crisis")]
    [string]$Stage
)

$ErrorActionPreference = "Stop"
$DevSeed = 20261228
$ReportSeed = 20261229
$Variants = "loose", "strict", "off"
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Create the venv first (see docs/RUN_ON_5080.md)." }
New-Item -ItemType Directory -Force outputs\v31, outputs\dry | Out-Null
$env:REVITLS_DISABLE_INNER_TQDM = "1"

function Invoke-Py {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "Stopped with exit code ${LASTEXITCODE}: python $args" }
}

function Get-SelectedConfig {
    if (-not (Test-Path outputs\v31\selected.json)) { throw "Run the 'select' stage first." }
    (Get-Content outputs\v31\selected.json -Raw | ConvertFrom-Json).config
}

function Invoke-Stage([string]$Name) {
    Write-Host "=== $Name  $(Get-Date -Format 'HH:mm')" -ForegroundColor Cyan
    switch ($Name) {
        "check" {
            Invoke-Py -c "import z3; print('Z3', z3.get_version_string())"
            Invoke-Py -m pytest -q
            Invoke-Py scripts\run_natural_suite.py --limit-cases 1 --output outputs/dry/natural_smoke.json --fresh
            # 7B + embedder only (~15 min): stops here if the graph links no real correction.
            Invoke-Py scripts\run_natural_suite.py --diagnose --output outputs/v31/links.json
        }
        "dev" {
            foreach ($v in $Variants) { Invoke-Py scripts\run_v3_suite.py --config "configs/hybrid_revitls_v31_$v.yaml" --seed $DevSeed --output "outputs/v31/dev_$v.json" }
        }
        "t17" {
            foreach ($v in $Variants) { Invoke-Py scripts\run_fullcorpus.py --datasets t17 --dual-config "configs/hybrid_revitls_v31_$v.yaml" --systems "ReviTLS (Dual-Scale)" --graph-ablation --output "outputs/v31/t17_$v.json" }
            # The two topics with reused article ids, for the baselines too.
            Invoke-Py scripts\run_fullcorpus.py --datasets t17 --topics syria,libya --systems "LLM-TLS (7B),CHRONOS (7B)" --output outputs/v31/t17_baselines.json
        }
        "select" { Invoke-Py scripts\select_v31.py }
        "natural" {
            Invoke-Py scripts\run_natural_suite.py --config configs/hybrid_revitls_v31_loose.yaml --output outputs/v31/natural_loose.json
            foreach ($v in "strict", "off") { Invoke-Py scripts\run_natural_suite.py --config "configs/hybrid_revitls_v31_$v.yaml" --output "outputs/v31/natural_$v.json" --baselines-from outputs/v31/natural_loose.json }
        }
        "report" { Invoke-Py scripts\run_v3_suite.py --config (Get-SelectedConfig) --seed $ReportSeed --output outputs/v31/suite_report.json --baseline }
        "crisis" { Invoke-Py scripts\run_fullcorpus.py --datasets crisis --dual-config (Get-SelectedConfig) --systems "ReviTLS (Dual-Scale)" --graph-ablation --output outputs/v31/crisis.json }
    }
}

$dirty = git status --porcelain -- src scripts configs
if ($dirty) { throw "Commit code and config changes first, so each result records the exact code:`n$dirty" }
if ($Stage -eq "all") {
    foreach ($s in "check", "dev", "natural", "t17", "select", "report") { Invoke-Stage $s }
    Write-Host "All stages finished. Push outputs\v31." -ForegroundColor Green
}
else { Invoke-Stage $Stage }
