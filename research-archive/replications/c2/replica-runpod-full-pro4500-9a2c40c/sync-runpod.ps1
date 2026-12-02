$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$sshKey = Join-Path (Join-Path ([Environment]::GetFolderPath('UserProfile')) '.ssh') 'id_ed25519_runpod'
$sshArgs = @('-p','40008','-i',$sshKey,'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3','root@213.192.6.103')
$remoteRoot = '/root/.mindral-axis-c2c3-9a2c40c'
$logFile = Join-Path $PSScriptRoot 'sync.log'
$tempFile = Join-Path $PSScriptRoot 'snapshot-incoming.tar.gz'
$snapshot = Join-Path $PSScriptRoot 'snapshot-latest.tar.gz'
$expires = (Get-Date).AddHours(12)
$failures = 0
while ((Get-Date) -lt $expires) {
    & ssh.exe @sshArgs "python -I $remoteRoot/export_full_snapshot.py" 2>> $logFile > $tempFile
    $sshSucceeded = $LASTEXITCODE -eq 0
    if ($sshSucceeded) {
        $members = & tar.exe -tzf $tempFile 2>> $logFile
        if ($LASTEXITCODE -eq 0 -and $members -contains 'logs/full/runner.log') {
            Move-Item -LiteralPath $tempFile -Destination $snapshot -Force
            $result = & tar.exe -xOf $snapshot logs/full/runner.log 2>> $logFile | Select-Object -Last 1
            Add-Content -LiteralPath $logFile -Value ('{0:o} Copied {1} entries' -f (Get-Date), $members.Count)
            $failures = 0
            if ($result -match 'FULL_RUN_EXIT=(\d+)$') {
                $export = Join-Path $PSScriptRoot 'export'
                New-Item -ItemType Directory -Path $export -Force | Out-Null
                & tar.exe -xzf $snapshot -C $export 2>> $logFile
                if ($LASTEXITCODE -eq 0) {
                    Add-Content -LiteralPath $logFile -Value ('{0:o} Final snapshot extracted, {1}' -f (Get-Date), $result)
                    exit 0
                }
            }
        } else { $failures += 1 }
    } else { $failures += 1 }
    if ($failures -ge 5) { break }
    Start-Sleep -Seconds 180
}
Add-Content -LiteralPath $logFile -Value ('{0:o} Sync ended before the final export' -f (Get-Date))
exit 1

