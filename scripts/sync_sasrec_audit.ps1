param(
    [Parameter(Mandatory = $true)][string]$RemoteRoot,
    [Parameter(Mandatory = $true)][string]$AuditPath,
    [Parameter(Mandatory = $true)][string]$StateDirectory,
    [Parameter(Mandatory = $true)][datetime]$DeadlineUtc
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path $StateDirectory | Out-Null
$statePath = Join-Path $StateDirectory 'audit-sync.json'
$logPath = Join-Path $StateDirectory 'audit-sync.log'
$temporaryPath = Join-Path $StateDirectory 'audit.download.md'
$operationPath = Join-Path $StateDirectory 'parallel-operation.json'
$reportPath = Join-Path (Split-Path -Parent $AuditPath) 'update_2.md'
$reportHash = if (Test-Path -LiteralPath $reportPath) { (Get-FileHash -LiteralPath $reportPath -Algorithm SHA256).Hash } else { $null }
$syncState = @{ status = 'polling'; started_utc = [datetime]::UtcNow.ToString('o'); remote_root = $RemoteRoot; audit_path = $AuditPath; report_sha256 = $reportHash }

try {
    while ($true) {
        $ErrorActionPreference = 'Continue'
        & scp -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 "opus:${RemoteRoot}/audit.md" $temporaryPath 2>> $logPath
        $downloadExitCode = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        if ($downloadExitCode -eq 0) {
            $content = Get-Content -LiteralPath $temporaryPath -Raw -Encoding UTF8
            if ($content -notmatch 'SASRec' -or $content -notmatch 'audit') { throw 'Downloaded file is not a SASRec audit.' }
            if ($reportHash -and (Get-FileHash -LiteralPath $reportPath -Algorithm SHA256).Hash -ne $reportHash) {
                $syncState.report_changed_externally = $true
            }
            Move-Item -LiteralPath $temporaryPath -Destination $AuditPath -Force
            $ErrorActionPreference = 'Continue'
            & scp -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 "opus:${RemoteRoot}/parallel-operation.json" $operationPath 2>> $logPath
            $ErrorActionPreference = 'Stop'
            $syncState.status = 'downloaded'
            $syncState.audit_sha256 = (Get-FileHash -LiteralPath $AuditPath -Algorithm SHA256).Hash
            break
        }
        $syncState.last_poll_utc = [datetime]::UtcNow.ToString('o')
        $syncState | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
        # Attempt one final transfer after wake, even if sleep passed the deadline.
        if ([datetime]::UtcNow -ge $DeadlineUtc.ToUniversalTime()) { break }
        Start-Sleep -Seconds 45
    }
    if ($syncState.status -eq 'polling') { $syncState.status = 'deadline-without-audit' }
} catch {
    $syncState.status = 'failed'
    $syncState.error = $_.Exception.Message
    throw
} finally {
    $syncState.ended_utc = [datetime]::UtcNow.ToString('o')
    $syncState | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
}
