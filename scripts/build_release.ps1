<#
.SYNOPSIS
    One-click Release build and packaging script for Ranga (manga-ui + manga-cli).

.DESCRIPTION
    Uses `cargo gc` for workspace checks, Release compilation, smoke verification,
    and optional portable bundle packaging under `dist/`.

.EXAMPLE
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_release.ps1
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_release.ps1 -Bundle dml -Zip
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_release.ps1 -Bundle full -Zip
#>
[CmdletBinding()]
param(
    [ValidateSet('none', 'dml', 'full')]
    [string]$Bundle = 'none',

    [switch]$Zip,

    [switch]$SkipCheck,

    [switch]$SkipSmoke,

    [switch]$CleanUnused,

    [switch]$UseCargo,

    [switch]$DryRun,

    [string]$OutRoot = 'dist'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $RepoRoot

function Invoke-Step {
    param(
        [Parameter(Mandatory = $true)][string]$Title,
        [Parameter(Mandatory = $true)][scriptblock]$Action
    )
    Write-Host "`n==> $Title" -ForegroundColor Cyan
    if ($DryRun) {
        Write-Host "    [DryRun] skipped execution" -ForegroundColor DarkGray
        return
    }
    & $Action
}

function Invoke-CheckedExe {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][string[]]$Arguments
    )
    Write-Host "    > $FilePath $($Arguments -join ' ')" -ForegroundColor DarkGray
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')"
    }
}

function Copy-DirRobocopy {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination,
        [string[]]$ExcludeDirs = @()
    )
    if (-not (Test-Path -LiteralPath $Source)) {
        throw "Source directory does not exist: $Source"
    }
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    $args = @($Source, $Destination, '/E', '/R:2', '/W:1', '/NFL', '/NDL', '/NJH', '/NJS', '/NP')
    if ($ExcludeDirs.Count -gt 0) {
        $args += '/XD'
        $args += $ExcludeDirs
    }
    & robocopy @args | Out-Null
    if ($LASTEXITCODE -ge 8) {
        throw "robocopy failed (exit code $LASTEXITCODE) copying $Source -> $Destination"
    }
}

# Read workspace version and git revision.
$cargoToml = Get-Content -LiteralPath (Join-Path $RepoRoot 'Cargo.toml') -Raw -Encoding UTF8
$versionMatch = [regex]::Match($cargoToml, '(?m)^\s*version\s*=\s*"([^"]+)"')
$version = if ($versionMatch.Success) { $versionMatch.Groups[1].Value } else { '0.1.0' }

$gitSha = 'nogit'
try {
    $shaOut = (& git rev-parse --short HEAD 2>$null)
    if ($LASTEXITCODE -eq 0 -and $shaOut) {
        $gitSha = $shaOut.Trim()
    }
    $dirtyOut = (& git status --porcelain 2>$null)
    if ($LASTEXITCODE -eq 0 -and $dirtyOut) {
        $gitSha = "$gitSha-dirty"
    }
} catch {
    $gitSha = 'nogit'
}

$timestamp = Get-Date -Format 'yyyyMMdd-HHmm'
$packageName = "Ranga-v$version-$timestamp-$gitSha-win64"
$outBase = if ([System.IO.Path]::IsPathRooted($OutRoot)) { $OutRoot } else { Join-Path $RepoRoot $OutRoot }
$stageDir = Join-Path $outBase $packageName
$releaseDir = Join-Path $RepoRoot 'target\release'
$uiExe = Join-Path $releaseDir 'Ranga.exe'
$cliExe = Join-Path $releaseDir 'manga-cli.exe'

Write-Host "Ranga Release Builder" -ForegroundColor Green
Write-Host "  Repo     : $RepoRoot"
Write-Host "  Version  : v$version ($gitSha)"
Write-Host "  Bundle   : $Bundle"
Write-Host "  Zip      : $Zip"
Write-Host "  StageDir : $stageDir"

if (-not $UseCargo) {
    # Verify cargo gc is available for local developer builds.
    $null = & cargo gc --version 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "Required tool 'cargo gc' is not available. Please install or add cargo-gc to PATH, or pass -UseCargo on CI."
    }
}

$cargoPrefix = if ($UseCargo) { @() } else { @('gc') }

if ($CleanUnused -and -not $UseCargo) {
    Invoke-Step -Title 'Cleaning unused Cargo build artifacts (cargo gc --unused)' -Action {
        Invoke-CheckedExe -FilePath 'cargo' -Arguments @('gc', '--unused')
    }
}

if (-not $SkipCheck) {
    Invoke-Step -Title 'Running workspace clippy check' -Action {
        Invoke-CheckedExe -FilePath 'cargo' -Arguments ($cargoPrefix + @('clippy', '--all-targets', '--', '-D', 'warnings'))
    }
}

Invoke-Step -Title 'Building Release binaries (Ranga & manga-cli)' -Action {
    Invoke-CheckedExe -FilePath 'cargo' -Arguments ($cargoPrefix + @('build', '--release', '-p', 'manga-ui', '-p', 'manga-cli'))
    if (-not (Test-Path -LiteralPath $uiExe)) {
        throw "Missing compiled binary: $uiExe"
    }
    if (-not (Test-Path -LiteralPath $cliExe)) {
        throw "Missing compiled binary: $cliExe"
    }
}

if (-not $SkipSmoke) {
    Invoke-Step -Title 'Running Release binary smoke checks' -Action {
        Invoke-CheckedExe -FilePath $cliExe -Arguments @()
        $smokeTree = Join-Path $env:TEMP "ranga-release-smoke-$PID.json"
        try {
            # Release manga-ui is a GUI-subsystem process: PowerShell's & returns without waiting.
            $smokeProc = Start-Process -FilePath $uiExe -ArgumentList @('--settle', '--tree', $smokeTree) -Wait -PassThru
            if ($smokeProc.ExitCode -ne 0) {
                throw "UI smoke check failed with exit code $($smokeProc.ExitCode)"
            }
            if (-not (Test-Path -LiteralPath $smokeTree)) {
                throw "UI smoke check did not produce tree output: $smokeTree"
            }
        } finally {
            if (Test-Path -LiteralPath $smokeTree) {
                Remove-Item -LiteralPath $smokeTree -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

Invoke-Step -Title "Staging release package ($packageName)" -Action {
    if (Test-Path -LiteralPath $stageDir) {
        Remove-Item -LiteralPath $stageDir -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

    Copy-Item -LiteralPath $uiExe -Destination (Join-Path $stageDir 'Ranga.exe') -Force
    Copy-Item -LiteralPath $cliExe -Destination (Join-Path $stageDir 'manga-cli.exe') -Force

    $modelsSrc = Join-Path $RepoRoot 'models'
    if ($Bundle -eq 'dml') {
        if (-not (Test-Path -LiteralPath $modelsSrc)) {
            throw "Missing models directory for bundling: $modelsSrc"
        }
        Write-Host "    Bundling models + DirectML/Vulkan runtime (excluding CUDA)..." -ForegroundColor DarkGray
        Copy-DirRobocopy -Source $modelsSrc -Destination (Join-Path $stageDir 'models') -ExcludeDirs @('cuda', 'llama-cuda')
    } elseif ($Bundle -eq 'full') {
        if (-not (Test-Path -LiteralPath $modelsSrc)) {
            throw "Missing models directory for bundling: $modelsSrc"
        }
        Write-Host "    Bundling full models + CUDA/DirectML/llama runtimes..." -ForegroundColor DarkGray
        Copy-DirRobocopy -Source $modelsSrc -Destination (Join-Path $stageDir 'models')
    }

    $infoLines = @(
        "Ranga Release Package"
        "Version    : $version"
        "Git Commit : $gitSha"
        "Built At   : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')"
        "Bundle Mode: $Bundle"
        ""
        "Notes:"
        "- Double-click Ranga.exe to launch the desktop workbench."
        "- If Bundle Mode is 'none', run Ranga-Setup.exe or double-click Ranga.exe to download CUDA/DirectML/models from the built-in setup screen."
    )
    Set-Content -LiteralPath (Join-Path $stageDir 'RELEASE_INFO.txt') -Value $infoLines -Encoding UTF8
}

Invoke-Step -Title 'Building lightweight Mac-style installer (Ranga-Setup.exe)' -Action {
    $setupOutName = "Ranga-v$version-$timestamp-$gitSha-win64-Setup.exe"
    $setupScript = Join-Path $PSScriptRoot 'build_setup.ps1'
    & $setupScript -Release -SkipAppBuild -StaticCrt -UseCargo:$UseCargo -OutDir $outBase -SetupName $setupOutName
    if ($LASTEXITCODE -ne 0) {
        throw "build_setup.ps1 failed with exit code $LASTEXITCODE"
    }
}

if ($Zip) {
    $zipPath = "$stageDir.zip"
    Invoke-Step -Title "Creating release archive ($zipPath)" -Action {
        if (Test-Path -LiteralPath $zipPath) {
            Remove-Item -LiteralPath $zipPath -Force
        }
        $py = Get-Command python -ErrorAction SilentlyContinue
        if ($null -ne $py) {
            $pyCode = @'
import os, sys, zipfile
src, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
    for root, _, files in os.walk(src):
        for f in sorted(files):
            full = os.path.join(root, f)
            rel = os.path.relpath(full, os.path.dirname(src))
            zf.write(full, rel)
'@
            & $py.Source -c $pyCode $stageDir $zipPath
            if ($LASTEXITCODE -ne 0) {
                throw "Python ZIP64 archiving failed with exit code $LASTEXITCODE"
            }
        } else {
            Compress-Archive -Path (Join-Path $stageDir '*') -DestinationPath $zipPath -CompressionLevel Optimal
        }
    }
}

Write-Host "`nDone!" -ForegroundColor Green
if ($DryRun) {
    Write-Host "  [DryRun] No files were built or written." -ForegroundColor Yellow
} else {
    Write-Host "  Release EXEs : $releaseDir"
    Write-Host "  Staged Dir   : $stageDir"
    if ($Zip) {
        Write-Host "  Archive      : $stageDir.zip"
    }
}
