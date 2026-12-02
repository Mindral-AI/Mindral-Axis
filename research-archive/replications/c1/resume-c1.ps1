$ErrorActionPreference = 'Stop'
$env:HF_HOME = 'C:/Users/Utente/.cache/huggingface'
$env:OMP_NUM_THREADS = '4'
$axisRepository = 'C:/Users/Utente/Documents/ChatGPT/Mindral-Axis'
$env:PYTHONPATH = "$axisRepository/scripts;C:/Users/Utente/.venvs/axis-hf-cuda312"
$axisPython = 'C:/Users/Utente/.venvs/comrad-gpu/Scripts/python.exe'
$axisSnapshot = "$env:HF_HOME/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
$axisReference = Join-Path $PSScriptRoot 'reference'
$axisRun = Join-Path $PSScriptRoot 'run-77f4bb4'
$axisFallback = Join-Path $PSScriptRoot 'run-fp32'
$axisConfig = 'configs/c1_qwen3_4b_gradient.yaml'
$axisStatus = Join-Path $PSScriptRoot 'background-status.json'
$axisExpectedCommit = '77f4bb4ff430'

function Set-AxisStatus([string]$stage, [string]$detail = '') {
    $value = [ordered]@{ stage = $stage; detail = $detail; worker_pid = $PID; time = (Get-Date -Format o) }
    $value | ConvertTo-Json | Set-Content -LiteralPath "$axisStatus.tmp" -Encoding utf8
    Move-Item -LiteralPath "$axisStatus.tmp" -Destination $axisStatus -Force
}

function Invoke-AxisStep([string]$stage, [string]$log, [string[]]$arguments) {
    Set-AxisStatus $stage
    "[$(Get-Date -Format o)] $stage" | Out-File -LiteralPath $log -Append -Encoding utf8
    & $axisPython -u @arguments 2>&1 | Out-File -LiteralPath $log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "C1 step '$stage' exited with code $LASTEXITCODE. See $log." }
}

try {
    Set-Location -LiteralPath $axisRepository
    $axisHead = (git rev-parse --short=12 HEAD).Trim()
    if ($axisHead -ne $axisExpectedCommit -or (git status --porcelain)) {
        throw 'C1 resume requires its original clean code revision.'
    }
    $axisCommon = @('--config', $axisConfig, '--reference-root', $axisReference, '--model-snapshot', $axisSnapshot,
        '--cpu-backed-prefix', '16')
    $axisNativeArgs = @('scripts/c1_run.py', '--output-dir', $axisRun) + $axisCommon
    $nativeValidation = Join-Path $axisRun 'validation.json'
    if (-not (Test-Path -LiteralPath $nativeValidation)) {
        Invoke-AxisStep 'gradients_bf16' (Join-Path $axisRun 'gradients.log') ($axisNativeArgs + @('--stage', 'gradients'))
        Invoke-AxisStep 'validate_bf16' (Join-Path $axisRun 'validation.log') ($axisNativeArgs + @('--stage', 'validate'))
    }
    $analysisRun = $axisRun
    $validation = (Get-Content -LiteralPath $nativeValidation -Raw | ConvertFrom-Json).summary
    if (-not $validation.margin.passed) {
        $fallbackScript = Join-Path $PSScriptRoot 'c1_fp32_fallback.py'
        $fallbackArgs = @($fallbackScript, '--bf16-run', $axisRun, '--out', $axisFallback) + $axisCommon
        $fallbackValidation = Join-Path $axisFallback 'validation.json'
        New-Item -ItemType Directory -Path $axisFallback -Force | Out-Null
        if (-not (Test-Path -LiteralPath $fallbackValidation)) {
            # The preregistered contingency uses BF16 prefix activations and FP32 suffix gradients.
            foreach ($stage in @('capture', 'replay', 'validate')) {
                Invoke-AxisStep "${stage}_fp32" (Join-Path $axisFallback "$stage.log") ($fallbackArgs + @('--stage', $stage))
            }
        }
        $analysisRun = $axisFallback
        $validation = (Get-Content -LiteralPath $fallbackValidation -Raw | ConvertFrom-Json).summary
    }
    if (-not $validation.margin.passed) {
        Set-AxisStatus 'not_interpretable' 'The margin validation failed in both BF16 and FP32.'
        exit 0
    }
    $e5Paths = @('results/e1_gate_qwen3_4b/states.safetensors',
        'results/e5_unification_qwen3_4b/states_verb_free.safetensors',
        'results/e5_unification_qwen3_4b/states_tqa.safetensors',
        'results/e5_unification_qwen3_4b/states_arith.safetensors',
        'results/e5_unification_qwen3_4b/states_multi_test.safetensors')
    $missing = @($e5Paths | Where-Object { -not (Test-Path -LiteralPath (Join-Path $axisReference $_) -PathType Leaf) })
    if ($missing.Count) {
        Set-AxisStatus 'awaiting_e5_states' "Margin validation passed. Missing: $($missing -join ', ')."
        exit 0
    }
    $axisAnalysisArgs = @('scripts/c1_run.py', '--output-dir', $analysisRun) + $axisCommon
    if (-not (Test-Path -LiteralPath (Join-Path $analysisRun 'summary.json'))) {
        Invoke-AxisStep 'interventions' (Join-Path $analysisRun 'interventions.log') ($axisAnalysisArgs + @('--stage', 'interventions'))
        Invoke-AxisStep 'analyze' (Join-Path $analysisRun 'analysis.log') ($axisAnalysisArgs + @('--stage', 'analyze'))
    }
    $summary = Get-Content -LiteralPath (Join-Path $analysisRun 'summary.json') -Raw | ConvertFrom-Json
    if ($summary.status -eq 'anchor_check_failed') {
        Set-AxisStatus 'anchor_check_failed' 'The original E5 comparison exceeded the preregistered tolerances.'
    } elseif ($summary.anchor_check.passed -and $summary.outcome.label) {
        Set-AxisStatus 'outcome_written' $summary.outcome.label
    } else {
        throw 'Summary is missing the E5 anchor result or the preregistered outcome.'
    }
} catch {
    Set-AxisStatus 'error' $_.Exception.Message
    throw
}
