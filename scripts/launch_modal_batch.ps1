$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskPython = Join-Path $taskRoot '.venv/Scripts/python.exe'
$taskManifest = Join-Path $taskRoot 'research/experiments/002-pemf-cd-text-similarity/artifacts/detached-shuffle11-shuffle42-tuning/submission.json'
if (Test-Path -LiteralPath $taskManifest) {
    throw "Submission manifest already exists. Inspect it; do not duplicate this batch: $taskManifest"
}
$taskCommit = (& git -C $taskRoot rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve source commit' }
$taskSource = Join-Path $taskRoot ('.tools/modal-batch-' + $taskCommit.Substring(0, 12))
if (-not (Test-Path -LiteralPath $taskSource)) {
    & git -C $taskRoot worktree add --detach $taskSource $taskCommit
    if ($LASTEXITCODE -ne 0) { throw 'Cannot create isolated source worktree' }
}
$taskSourceCommit = (& git -C $taskSource rev-parse HEAD).Trim()
if ($taskSourceCommit -ne $taskCommit) { throw 'Isolated source commit mismatch' }
$taskDirty = & git -C $taskSource status --porcelain
if ($taskDirty) { throw 'Isolated source worktree is dirty' }
$taskBundleDir = Join-Path $taskSource '.tools/modal-source'
New-Item -ItemType Directory -Force $taskBundleDir | Out-Null
& git -C $taskSource bundle create (Join-Path $taskBundleDir 'source.bundle') HEAD
if ($LASTEXITCODE -ne 0) { throw 'Cannot create source bundle' }
$env:PYTHONIOENCODING = 'utf-8'
& $taskPython -m modal deploy (Join-Path $taskSource 'scripts/modal_batch.py')
if ($LASTEXITCODE -ne 0) { throw 'Modal deployment failed; no batch submitted' }
& $taskPython (Join-Path $taskSource 'scripts/modal_batch.py') --submit $taskManifest
if ($LASTEXITCODE -ne 0) { throw "Submission incomplete. Inspect $taskManifest before retrying" }
Write-Output "Submitted three durable jobs. Local monitoring ends. Manifest: $taskManifest"
