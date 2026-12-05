<#
.SYNOPSIS
    Local helper for bumping workspace version, verifying checks, and triggering master-based GitHub Releases.

.DESCRIPTION
    Keeps `Cargo.toml`, `Cargo.lock`, and `.github/workflows/release.yml` in sync.
    Runs releases on the `master`/`main` branch so GitHub Actions reuses the Rust release build cache
    across versions, and lets the CI release job create/update the `vX.Y.Z` tag after E2E passes.
    Does not push unless `-Push` is explicitly passed.

.EXAMPLE
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\release.ps1 -Bump patch -Push
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\release.ps1 -Version 0.2.0 -Push
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\release.ps1 -Push -Retag
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\release.ps1 -DryRun -Bump minor
#>
[CmdletBinding()]
param(
    [string]$Version = '',

    [ValidateSet('', 'patch', 'minor', 'major')]
    [string]$Bump = '',

    [switch]$Push,

    [switch]$Retag,

    [switch]$Prerelease,

    [switch]$SkipCheck,

    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $RepoRoot

if (-not [string]::IsNullOrWhiteSpace($Version) -and -not [string]::IsNullOrWhiteSpace($Bump)) {
    throw 'Pass either -Version or -Bump, not both.'
}

$dirty = (& git status --porcelain)
if ($LASTEXITCODE -ne 0) {
    throw 'Failed to inspect git working tree status.'
}
if (-not [string]::IsNullOrWhiteSpace(($dirty -join '')) -and -not $DryRun) {
    throw 'Working tree is not clean. Commit or stash changes before running release.ps1.'
}

$branch = (& git rev-parse --abbrev-ref HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($branch) -or $branch -eq 'HEAD') {
    throw 'Release helper must be run from a named branch (e.g. master or main).'
}
if ($branch -notin @('master', 'main') -and -not $DryRun) {
    throw "Current branch is '$branch'. Switch to 'master' or 'main' so GitHub Actions reuses the default-branch release cache."
}

$cargoTomlPath = Join-Path $RepoRoot 'Cargo.toml'
$cargoRaw = Get-Content -LiteralPath $cargoTomlPath -Raw -Encoding UTF8
$versionRegex = [regex]'(?ms)(\[workspace\.package\][^\[]*?^\s*version\s*=\s*")([^"]+)(")'
$match = $versionRegex.Match($cargoRaw)
if (-not $match.Success) {
    throw 'Could not locate [workspace.package] version in Cargo.toml.'
}
$currentVersion = $match.Groups[2].Value

$targetVersion = if (-not [string]::IsNullOrWhiteSpace($Version)) {
    $Version.Trim().TrimStart('v', 'V')
} elseif (-not [string]::IsNullOrWhiteSpace($Bump)) {
    $parts = $currentVersion.Split('-')[0].Split('.')
    if ($parts.Count -ne 3) {
        throw "Cannot semver-bump non-x.y.z version '$currentVersion'. Pass -Version explicitly."
    }
    $major = [int]$parts[0]
    $minor = [int]$parts[1]
    $patch = [int]$parts[2]
    switch ($Bump) {
        'major' { "$($major + 1).0.0" }
        'minor' { "$major.$($minor + 1).0" }
        'patch' { "$major.$minor.$($patch + 1)" }
    }
} else {
    $currentVersion
}

if ($targetVersion -notmatch '^\d+\.\d+\.\d+(-[0-9A-Za-z\.-]+)?$') {
    throw "Invalid semver version: '$targetVersion'"
}

$tagName = "v$targetVersion"
$versionChanged = ($targetVersion -ne $currentVersion)

if (-not $Retag) {
    $null = & git ls-remote --exit-code --tags origin "refs/tags/$tagName" 2>$null
    $remoteTagCode = $LASTEXITCODE
    $global:LASTEXITCODE = 0
    if ($remoteTagCode -eq 0) {
        throw "Remote tag '$tagName' already exists on origin. Pass -Retag to move it, or bump to a new version."
    }
}

Write-Host 'Ranga Release Flow' -ForegroundColor Green
Write-Host "  Branch          : $branch"
Write-Host "  Current Version : $currentVersion"
Write-Host "  Target Version  : $targetVersion ($tagName)"
Write-Host "  Push / Trigger  : $Push"
Write-Host "  Retag Existing  : $Retag"
Write-Host "  Dry Run         : $DryRun"

if ($DryRun) {
    Write-Host "`n[DryRun] Planned steps:" -ForegroundColor Yellow
    if ($versionChanged) {
        Write-Host "  1. Update Cargo.toml [workspace.package] version -> $targetVersion and refresh Cargo.lock"
        Write-Host "  2. Commit Cargo.toml & Cargo.lock as 'chore(release): $tagName'"
    } else {
        Write-Host "  1. Keep current Cargo.toml version ($currentVersion)"
    }
    if (-not $SkipCheck) {
        Write-Host '  3. Run cargo gc clippy --all-targets -- -D warnings'
    }
    if ($Push) {
        if ($versionChanged) {
            Write-Host "  4. Push '$branch' to origin (auto-triggers .github/workflows/release.yml on $branch)"
        } else {
            Write-Host "  4. Push '$branch' to origin and dispatch release.yml via 'gh workflow run' (publish_release=true, retag=$Retag)"
        }
    } else {
        Write-Host "  4. Push manually later: git push origin HEAD (or run workflow_dispatch on $branch if version unchanged)"
    }
    return
}

if ($versionChanged) {
    Write-Host "`n==> Updating Cargo.toml to $targetVersion" -ForegroundColor Cyan
    $updatedRaw = $versionRegex.Replace($cargoRaw, "`${1}$targetVersion`${3}", 1)
    [System.IO.File]::WriteAllText($cargoTomlPath, $updatedRaw, [System.Text.UTF8Encoding]::new($false))

    Write-Host '==> Refreshing Cargo.lock via cargo gc check' -ForegroundColor Cyan
    & cargo gc check --workspace
    if ($LASTEXITCODE -ne 0) { throw "cargo gc check failed ($LASTEXITCODE)" }
}

if (-not $SkipCheck) {
    Write-Host '==> Running workspace clippy check via cargo gc' -ForegroundColor Cyan
    & cargo gc clippy --all-targets -- -D warnings
    if ($LASTEXITCODE -ne 0) { throw "cargo gc clippy failed ($LASTEXITCODE)" }
}

if ($versionChanged) {
    & git add Cargo.toml Cargo.lock
    if ($LASTEXITCODE -ne 0) { throw "git add failed ($LASTEXITCODE)" }
    & git commit -m "chore(release): $tagName"
    if ($LASTEXITCODE -ne 0) { throw "git commit failed ($LASTEXITCODE)" }
}

if ($Push) {
    Write-Host "==> Pushing $branch to origin" -ForegroundColor Cyan
    & git push origin HEAD
    if ($LASTEXITCODE -ne 0) { throw "git push failed ($LASTEXITCODE)" }

    if ($versionChanged) {
        Write-Host "`nPushed 'chore(release): $tagName' to $branch. GitHub Actions will build, tag $tagName, and publish the release." -ForegroundColor Green
    } else {
        $ghCmd = Get-Command gh -ErrorAction SilentlyContinue
        if ($null -eq $ghCmd) {
            Write-Host "`nBranch pushed, and 'gh' CLI was not found to dispatch the workflow automatically." -ForegroundColor Yellow
            Write-Host "Open GitHub Actions -> Release -> Run workflow on '$branch' (publish_release=true, retag=$($Retag.ToString().ToLowerInvariant()))." -ForegroundColor White
            return
        }
        Write-Host "==> Dispatching Release workflow on $branch for $tagName" -ForegroundColor Cyan
        & $ghCmd.Source workflow run release.yml --ref $branch `
            -f publish_release=true `
            -f "prerelease=$($Prerelease.ToString().ToLowerInvariant())" `
            -f "retag=$($Retag.ToString().ToLowerInvariant())"
        if ($LASTEXITCODE -ne 0) { throw "gh workflow run failed ($LASTEXITCODE)" }
        Write-Host "`nTriggered GitHub Actions Release workflow on $branch for $tagName." -ForegroundColor Green
    }
} else {
    Write-Host "`nLocal release commit ready on $branch (not pushed)." -ForegroundColor Green
    if ($versionChanged) {
        Write-Host 'Run to trigger GitHub Release on default branch:' -ForegroundColor White
        Write-Host '  git push origin HEAD' -ForegroundColor White
    } else {
        Write-Host "Push branch and run Release workflow manually (workflow_dispatch) on '$branch'." -ForegroundColor White
    }
}
