# ReviTLS v2 evaluation on the RTX 5080 machine. Never writes to outputs\final (the frozen paper results).
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage check
#   powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage calibrate  # embedder only, about a minute
#   powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage tune       # seed 1: frozen, v2, one run per switch
#   powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage confirm    # seed 1: the final three-switch v2, once
#   powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage report     # seed 2: only after confirm passed
#   powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage t17
#   powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage compare    # v2 vs LLM-TLS vs CHRONOS on the correction chains
#   powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage timing     # frozen and v2_final back to back, seconds only
#   powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage crisis     # long; v2_final on the Crisis corpus
#   powershell -ExecutionPolicy Bypass -File scripts\run_v2_5080.ps1 -Stage parallel   # wall-clock only; see docs\RUN_V2_ON_5080.md
#
# Every stage is resumable. Thresholds may be changed between tune and report, never after report.

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("check", "calibrate", "tune", "confirm", "report", "t17", "compare", "timing", "crisis", "parallel")]
    [string]$Stage
)

$ErrorActionPreference = "Stop"
$TuneSeed = 20261224
$ReportSeed = 20261225
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Create the venv first (see docs/RUN_ON_5080.md)." }
New-Item -ItemType Directory -Force outputs\v2 | Out-Null
$env:REVITLS_DISABLE_INNER_TQDM = "0"

function Invoke-Py {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "Failed with exit code ${LASTEXITCODE}: python $args" }
}

function Assert-CleanCode {
    $dirty = git status --porcelain -- src scripts configs
    if ($dirty) { throw "Commit code and config changes first, so each result records the exact code:`n$dirty" }
}

function Invoke-Heldout([string]$Tag, [int]$Seed, [string]$Name, [string]$Systems = "ReviTLS (full)") {
    $config = if ($Name -eq "frozen") { "configs/hybrid_revitls.yaml" } else { "configs/hybrid_revitls_$Name.yaml" }
    Invoke-Py scripts\run_heldout_suite.py --config $config --seed $Seed --systems $Systems --output "outputs/v2/heldout_${Tag}_$Name.json"
}

switch ($Stage) {
    "check" {
        Invoke-Py -m pytest -q
        ollama list
        foreach ($name in "hybrid_revitls", "hybrid_revitls_v2_final") {
            Invoke-Py scripts\run_heldout_suite.py --dry-run --limit-cases 12 --config "configs/$name.yaml" --output "outputs/dry/$name.json" --fresh
        }
        # Three real chains through v2: proves the models, the stop sequence and the JSON handling work.
        Invoke-Py scripts\run_heldout_suite.py --limit-cases 3 --config configs/hybrid_revitls_v2_final.yaml --systems "ReviTLS (full)" --output outputs/dry/v2_final_real.json --fresh
        Write-Host "Check OK" -ForegroundColor Green
    }
    "calibrate" {
        Invoke-Py scripts\calibrate_similarity.py --seed $TuneSeed
    }
    "tune" {
        Assert-CleanCode
        $names = "frozen", "v2", "v2_siblings", "v2_probe", "v2_single", "v2_lexical", "v2_norationale"
        foreach ($name in $names) { Invoke-Heldout "s1" $TuneSeed $name }
        Invoke-Py scripts\compare_heldout.py @($names | ForEach-Object { "outputs/v2/heldout_s1_$_.json" })
    }
    "confirm" {
        Assert-CleanCode
        Invoke-Heldout "s1" $TuneSeed "v2_final"
        Invoke-Py scripts\compare_heldout.py outputs/v2/heldout_s1_frozen.json outputs/v2/heldout_s1_v2_siblings.json outputs/v2/heldout_s1_v2_final.json
    }
    "report" {
        Assert-CleanCode
        if (-not (Test-Path outputs\v2\heldout_s1_v2_final.json)) { throw "Run -Stage confirm first." }
        Invoke-Heldout "s2" $ReportSeed "frozen" "ReviTLS (full),LLM-TLS (7B),LLM-TLS + 90d + latest + 14B"
        Invoke-Heldout "s2" $ReportSeed "v2_final"
        Invoke-Py scripts\compare_heldout.py outputs/v2/heldout_s2_frozen.json outputs/v2/heldout_s2_v2_final.json
    }
    "t17" {
        Assert-CleanCode
        Invoke-Py scripts\run_fullcorpus.py --datasets t17 --dual-config configs/hybrid_revitls_v2_final.yaml --systems "ReviTLS (Dual-Scale)" --output outputs/v2/t17_v2_final.json
    }
    "compare" {
        Assert-CleanCode
        Invoke-Py scripts\run_chain_comparison.py --limit-cases 2 --output outputs/dry/chains_smoke.json --fresh
        Invoke-Py scripts\run_chain_comparison.py --config configs/hybrid_revitls_v2_final.yaml --seed $ReportSeed --output outputs/v2/chains_s2.json
    }
    "timing" {
        # Quality numbers come from "report"; this repeats the same runs on an idle machine for the seconds only.
        Assert-CleanCode
        Invoke-Heldout "timing" $ReportSeed "frozen"
        Invoke-Heldout "timing" $ReportSeed "v2_final"
        Invoke-Py scripts\compare_heldout.py outputs/v2/heldout_timing_frozen.json outputs/v2/heldout_timing_v2_final.json
    }
    "crisis" {
        Assert-CleanCode
        Invoke-Py scripts\run_fullcorpus.py --datasets crisis --dual-config configs/hybrid_revitls_v2_final.yaml --systems "ReviTLS (Dual-Scale)" --output outputs/v2/crisis_v2_final.json
    }
    "parallel" {
        Assert-CleanCode
        Invoke-Heldout "s1" $TuneSeed "v2_parallel"
        Invoke-Py scripts\compare_heldout.py outputs/v2/heldout_s1_v2_final.json outputs/v2/heldout_s1_v2_parallel.json
    }
}
