param(
    [Parameter(Position = 0)]
    [ValidateSet("up", "down", "status", "logs", "restart")]
    [string]$Action = "status"
)

$ErrorActionPreference = "Stop"

# Resolve Docker Desktop CLI binary even if not yet on user PATH
$DockerCandidates = @(
    (Get-Command docker -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    "$env:LOCALAPPDATA\Programs\DockerDesktop\resources\bin\docker.exe",
    "C:\Program Files\Docker\Docker\resources\bin\docker.exe"
) | Where-Object { $_ -and (Test-Path $_) }

if (-not $DockerCandidates) {
    throw "docker.exe not found. Please start Docker Desktop first."
}
$Docker = $DockerCandidates[0]
$DockerBin = Split-Path -Parent $Docker
if ($env:Path -notlike "*$DockerBin*") { $env:Path = "$DockerBin;$env:Path" }
$CvatDir = Join-Path (Split-Path -Parent $PSScriptRoot) "cvat"

Push-Location $CvatDir
try {
    switch ($Action) {
        "up"      { & $Docker compose up -d }
        "down"    { & $Docker compose down }
        "restart" { & $Docker compose restart }
        "status"  { & $Docker compose ps }
        "logs"    { & $Docker compose logs -f --tail 100 cvat_server }
    }
} finally {
    Pop-Location
}
