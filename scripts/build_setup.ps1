<#
.SYNOPSIS
    Builds the lightweight Mac-style `Ranga-Setup.exe` installer from compiled `Ranga.exe` + `manga-cli.exe`.

.DESCRIPTION
    Packages only the lightweight application binaries into a `.zip` payload (excluding `models/`),
    embeds it into `manga-setup`, and emits `Ranga-Setup.exe`. Defaults to Debug binaries so dev
    workflows stay fast and Release builds remain opt-in (`-Release`).
#>
[CmdletBinding()]
param(
    [switch]$Release,
    [switch]$SkipAppBuild,
    [switch]$StaticCrt,
    [switch]$UseCargo,
    [string]$OutDir = '',
    [string]$SetupName = 'Ranga-Setup.exe'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $RepoRoot

function Invoke-Cargo {
    param([Parameter(Mandatory = $true)][string[]]$CargoArgs)
    if ($UseCargo) {
        & cargo @CargoArgs
    } else {
        & cargo gc @CargoArgs
    }
    if ($LASTEXITCODE -ne 0) {
        throw "cargo failed with exit code ${LASTEXITCODE}: $($CargoArgs -join ' ')"
    }
}

$profileDir = if ($Release) { 'release' } else { 'debug' }
$binDir = Join-Path $RepoRoot (Join-Path 'target' $profileDir)
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot 'dist'
} elseif (-not [System.IO.Path]::IsPathRooted($OutDir)) {
    $OutDir = Join-Path $RepoRoot $OutDir
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

if (-not $SkipAppBuild) {
    $cargoTool = if ($UseCargo) { 'cargo' } else { 'cargo gc' }
    Write-Host "==> Building Ranga and manga-cli ($profileDir) via $cargoTool" -ForegroundColor Cyan
    if ($Release) {
        Invoke-Cargo @('build', '--release', '-p', 'manga-ui', '-p', 'manga-cli')
    } else {
        Invoke-Cargo @('build', '-p', 'manga-ui', '-p', 'manga-cli')
    }
}

$uiExe = Join-Path $binDir 'Ranga.exe'
$cliExe = Join-Path $binDir 'manga-cli.exe'
foreach ($req in @($uiExe, $cliExe)) {
    if (-not (Test-Path -LiteralPath $req -PathType Leaf)) {
        throw "Missing binary required for installer payload: $req"
    }
}

$stageDir = Join-Path $OutDir '.setup-payload-stage'
$payloadZip = Join-Path $OutDir '.setup-payload.zip'
if (Test-Path -LiteralPath $stageDir) {
    Remove-Item -LiteralPath $stageDir -Recurse -Force
}
if (Test-Path -LiteralPath $payloadZip) {
    Remove-Item -LiteralPath $payloadZip -Force
}
New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

Copy-Item -LiteralPath $uiExe -Destination (Join-Path $stageDir 'Ranga.exe') -Force
Copy-Item -LiteralPath $cliExe -Destination (Join-Path $stageDir 'manga-cli.exe') -Force
foreach ($doc in @('LICENSE')) {
    $src = Join-Path $RepoRoot $doc
    if (Test-Path -LiteralPath $src -PathType Leaf) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $stageDir $doc) -Force
    }
}

Write-Host "==> Compressing lightweight payload archive ($payloadZip)" -ForegroundColor Cyan
$py = Get-Command python -ErrorAction SilentlyContinue
if ($null -ne $py) {
    $pyCode = @'
import os, sys, zipfile
src, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for root, _, files in os.walk(src):
        for f in sorted(files):
            full = os.path.join(root, f)
            rel = os.path.relpath(full, src)
            zf.write(full, rel)
'@
    & $py.Source -c $pyCode $stageDir $payloadZip
    if ($LASTEXITCODE -ne 0) {
        throw "Python payload compression failed with exit code $LASTEXITCODE"
    }
} else {
    Compress-Archive -Path (Join-Path $stageDir '*') -DestinationPath $payloadZip -CompressionLevel Optimal
}

Write-Host "==> Building manga-setup ($profileDir, StaticCrt=$StaticCrt)" -ForegroundColor Cyan
$prevPayload = $env:RANGA_SETUP_PAYLOAD
$prevRustflags = $env:RUSTFLAGS
try {
    $env:RANGA_SETUP_PAYLOAD = $payloadZip
    if ($StaticCrt) {
        if ([string]::IsNullOrWhiteSpace($prevRustflags)) {
            $env:RUSTFLAGS = '-C target-feature=+crt-static'
        } else {
            $env:RUSTFLAGS = "$prevRustflags -C target-feature=+crt-static"
        }
    }
    if ($Release) {
        Invoke-Cargo @('build', '--release', '-p', 'manga-setup')
    } else {
        Invoke-Cargo @('build', '-p', 'manga-setup')
    }
} finally {
    if ($null -eq $prevPayload) {
        Remove-Item Env:RANGA_SETUP_PAYLOAD -ErrorAction SilentlyContinue
    } else {
        $env:RANGA_SETUP_PAYLOAD = $prevPayload
    }
    if ($null -eq $prevRustflags) {
        Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
    } else {
        $env:RUSTFLAGS = $prevRustflags
    }
    Remove-Item -LiteralPath $stageDir -Recurse -Force -ErrorAction SilentlyContinue
}

$builtSetup = Join-Path $binDir 'manga-setup.exe'
$finalSetup = Join-Path $OutDir $SetupName
Copy-Item -LiteralPath $builtSetup -Destination $finalSetup -Force
Remove-Item -LiteralPath $payloadZip -Force -ErrorAction SilentlyContinue

$sizeMb = [math]::Round(((Get-Item -LiteralPath $finalSetup).Length / 1MB), 2)
Write-Host "Setup built: $finalSetup ($sizeMb MB)" -ForegroundColor Green
