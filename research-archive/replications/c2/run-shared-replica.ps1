$ErrorActionPreference = 'Stop'
$replicaRepository = 'C:/Users/Utente/Documents/ChatGPT/Mindral-Axis'
$replicaCommit = '9a2c40cc9c84ce3e82168cc107e1550ce4e16512'
$replicaPython = 'C:/Users/Utente/.venvs/comrad-gpu/Scripts/python.exe'
$replicaReference = Join-Path (Split-Path -Parent $PSScriptRoot) 'c1/reference'
$replicaRecords = Join-Path $PSScriptRoot 'replica-rtx5060-9a2c40c'
New-Item -ItemType Directory -Force -Path $replicaRecords | Out-Null
$replicaLockPath = Join-Path $replicaRecords 'supervisor.lock'
$replicaLock = [System.IO.File]::Open($replicaLockPath, [System.IO.FileMode]::OpenOrCreate,
    [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
$replicaStarted = [DateTimeOffset]::UtcNow.ToString('o')
$replicaStage = 'startup'
$replicaPowerRequest = $false

function Write-ReplicaState([string]$state, [string]$errorMessage = '') {
    $target = Join-Path $replicaRecords 'status.json'
    $temporary = "$target.tmp"
    [ordered]@{
        state = $state
        stage = $replicaStage
        supervisor_pid = $PID
        code = $replicaCommit
        c2_preregistration_addition = '7b4cc71'
        c3_preregistration = '19cc66e'
        started_utc = $replicaStarted
        updated_utc = [DateTimeOffset]::UtcNow.ToString('o')
        system_sleep_request_active = $replicaPowerRequest
        error = $errorMessage
    } | ConvertTo-Json | Set-Content -LiteralPath $temporary -Encoding utf8
    [System.IO.File]::Move($temporary, $target, $true)
}

function Assert-ReplicaCheckout {
    if ((git rev-parse HEAD).Trim() -ne $replicaCommit -or (git status --porcelain)) {
        throw "The replica requires a clean checkout at $replicaCommit"
    }
}

try {
    Set-Location -LiteralPath $replicaRepository
    Assert-ReplicaCheckout
    $env:PYTHONPATH = "$replicaRepository/scripts;C:/Users/Utente/.venvs/axis-hf-cuda312"
    $env:HF_HOME = 'C:/Users/Utente/.cache/huggingface'
    $env:OMP_NUM_THREADS = '4'
    $env:PYTHONUTF8 = '1'
    try {
        Add-Type -Namespace MindralAxis -Name ReplicaPower -MemberDefinition '
            [System.Runtime.InteropServices.DllImport("kernel32.dll")]
            public static extern uint SetThreadExecutionState(uint flags);'
        $replicaPowerRequest = [MindralAxis.ReplicaPower]::SetThreadExecutionState(2147483649) -ne 0
    } catch {
        Write-Output 'Could not request system wakefulness for the replica process.'
    }
    Write-ReplicaState 'running'
    foreach ($replicaArm in @('main', 'removal')) {
        $replicaStage = $replicaArm
        Assert-ReplicaCheckout
        Write-ReplicaState 'running'
        $replicaArmResult = Join-Path $replicaRecords "generations_$replicaArm.jsonl"
        if (Test-Path -LiteralPath $replicaArmResult) {
            Write-Output "Using completed arm $replicaArm from $replicaRecords"
            continue
        }
        $replicaArmStdout = Join-Path $replicaRecords "$replicaArm.stdout.log"
        $replicaArmStderr = Join-Path $replicaRecords "$replicaArm.stderr.log"
        & $replicaPython -u (Join-Path $PSScriptRoot 'run-main-rtx5060.py') --part $replicaArm --reference-root $replicaReference --out $replicaRecords 1>>$replicaArmStdout 2>>$replicaArmStderr
        if ($LASTEXITCODE -ne 0) { throw "Generation arm $replicaArm exited with code $LASTEXITCODE" }
        if (-not (Test-Path -LiteralPath $replicaArmResult)) { throw "Generation arm $replicaArm produced no consolidated result" }
    }
    $replicaStage = 'c3-analysis'
    Assert-ReplicaCheckout
    Write-ReplicaState 'running'
    if (-not (Test-Path -LiteralPath (Join-Path $replicaRecords 'c3_summary.json'))) {
        $replicaC3Stdout = Join-Path $replicaRecords 'c3.stdout.log'
        $replicaC3Stderr = Join-Path $replicaRecords 'c3.stderr.log'
        & $replicaPython -u 'scripts/c3_report.py' $replicaRecords --with-text --reference-root $replicaReference 1>>$replicaC3Stdout 2>>$replicaC3Stderr
        if ($LASTEXITCODE -ne 0) { throw "C3 analysis exited with code $LASTEXITCODE" }
    }
    Write-ReplicaState 'complete'
} catch {
    Write-ReplicaState 'failed' $_.Exception.Message
    throw
} finally {
    if ($replicaPowerRequest) {
        [void][MindralAxis.ReplicaPower]::SetThreadExecutionState(2147483648)
    }
    $replicaLock.Dispose()
}
