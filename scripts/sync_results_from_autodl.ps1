param(
  [string]$HostName = "connect.bjb1.seetacloud.com",
  [int]$Port = 23226,
  [string]$User = "root",
  [string]$RemoteRoot = "/root/autodl-tmp/outputs/rangecompact",
  [string]$LocalRoot = (Split-Path -Parent $PSScriptRoot),
  [switch]$IncludeCheckpoints
)

$ErrorActionPreference = "Stop"
$resultsRoot = Join-Path $LocalRoot "remote_results\rangecompact"
$logsRoot = Join-Path $LocalRoot "remote_logs\rangecompact"
$reportsRoot = Join-Path $LocalRoot "reports\rangecompact_latest"
New-Item -ItemType Directory -Force -Path $resultsRoot, $logsRoot, $reportsRoot | Out-Null

scp -P $Port -r "${User}@${HostName}:${RemoteRoot}/summaries" $resultsRoot
scp -P $Port -r "${User}@${HostName}:${RemoteRoot}/runs" $resultsRoot
scp -P $Port -r "${User}@${HostName}:${RemoteRoot}/logs" $logsRoot

if ($IncludeCheckpoints) {
  scp -P $Port -r "${User}@${HostName}:${RemoteRoot}/checkpoints" $resultsRoot
}

$summarySource = Join-Path $resultsRoot "summaries"
if (Test-Path $summarySource) {
  Copy-Item -Path (Join-Path $summarySource "*") -Destination $reportsRoot -Recurse -Force
}
Write-Host "Synced results to $resultsRoot"
Write-Host "Synced logs to $logsRoot"
