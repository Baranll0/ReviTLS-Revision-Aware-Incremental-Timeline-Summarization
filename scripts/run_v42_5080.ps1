# ReviTLS-Fast v4.2 on the RTX 5080 machine. Writes only to outputs\v42; downloads ENTITIES (0.5 GB) once.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_v42_5080.ps1 -Stage all
#
# all = check, natural2, chains, multisource, natural, t17, entities, crisis. LLM-TLS makes the last two long. An interrupted run is resumed by the same command.

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("all", "check", "natural2", "chains", "multisource", "natural", "t17", "entities", "crisis")]
    [string]$Stage
)

$ErrorActionPreference = "Stop"
$Seed = 20261230   # never used before
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Create the venv first (see docs/RUN_ON_5080.md)." }
New-Item -ItemType Directory -Force outputs\v42, outputs\dry | Out-Null
$env:REVITLS_DISABLE_INNER_TQDM = "1"

function Invoke-Py {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "Stopped with exit code ${LASTEXITCODE}: python $args" }
}

function Get-Entities {
    # run_fast.py converts the raw files itself. Files already downloaded are kept.
    if (@(Get-ChildItem data\raw\entities\*\articles.preprocessed.jsonl.gz -ErrorAction SilentlyContinue).Count -eq 45) { return }
    Invoke-Py scripts\download_entities.py
}

function Invoke-Stage([string]$Name) {
    Write-Host "=== $Name  $(Get-Date -Format 'HH:mm')" -ForegroundColor Cyan
    if ($Name -eq "check") {
        Invoke-Py -c "import z3; print('Z3', z3.get_version_string())"
        Invoke-Py -m pytest -q
        Invoke-Py scripts\run_fast.py --suite chains --seed 20261228 --config configs/revitls_fast_v42.yaml --limit 12 --require-change --fresh --output outputs/v42/smoke.json
    }
    else {
        if ($Name -in "natural2", "entities") { Get-Entities }
        # docs/NATURAL2_PROTOCOL.md names v4.1 for this test; it was frozen first.
        $config = if ($Name -eq "natural2") { "configs/revitls_fast_v41.yaml" } else { "configs/revitls_fast_v42.yaml" }
        $extra = @(if ($Name -in "t17", "entities", "crisis") { "--reference-sentences" })
        Invoke-Py scripts\run_fast.py --suite $Name --config $config --seed $Seed --output "outputs/v42/$Name.json" @extra
    }
}

$dirty = git status --porcelain -- src scripts configs
if ($dirty) { throw "Commit code and config changes first, so each result records the exact code:`n$dirty" }
if ($Stage -eq "all") {
    foreach ($s in "check", "natural2", "chains", "multisource", "natural", "t17", "entities", "crisis") { Invoke-Stage $s }
    Write-Host "All stages finished. Push outputs\v42." -ForegroundColor Green
}
else { Invoke-Stage $Stage }
