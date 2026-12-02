<#
.SYNOPSIS
    Local helper for bumping workspace version, verifying checks, tagging, and triggering GitHub Releases.

.DESCRIPTION
    Keeps `Cargo.toml`, `Cargo.lock`, annotated Git tag `vX.Y.Z`, and GitHub Actions
    `.github/workflows/release.yml` in sync. Does not push unless `-Push` is explicitly passed.

.EXAMPLE
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\release.ps1 -Bump patch
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\release.ps1 -Version 0.2.0 -Push
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\release.ps1 -DryRun -Bump minor
#>
[CmdletBinding()]
param(
    [string]$Version = '',

    [ValidateSet('', 'patch', 'minor', 'major')]
    [string]$Bump = '',

    [switch]$Push,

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
    throw "Working tree is not clean. Commit or stash changes before running release.ps1."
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
$existingTag = (& git rev-parse -q --verify "refs/tags/$tagName" 2>$null)
$tagLookupCode = $LASTEXITCODE
$global:LASTEXITCODE = 0
if ($tagLookupCode -eq 0 -and -not [string]::IsNullOrWhiteSpace($existingTag)) {
    throw "Git tag '$tagName' already exists locally."
}

Write-Host "Ranga Release Flow" -ForegroundColor Green
Write-Host "  Current Version : $currentVersion"
Write-Host "  Target Version  : $targetVersion ($tagName)"
Write-Host "  Push to Origin  : $Push"
Write-Host "  Dry Run         : $DryRun"

if ($DryRun) {
    Write-Host "`n[DryRun] Planned steps:" -ForegroundColor Yellow
    if ($targetVersion -ne $currentVersion) {
        Write-Host "  1. Update Cargo.toml [workspace.package] version -> $targetVersion and refresh Cargo.lock"
        Write-Host "  2. Commit Cargo.toml & Cargo.lock as 'chore(release): $tagName'"
    } else {
        Write-Host "  1. Keep current Cargo.toml version ($currentVersion)"
    }
    if (-not $SkipCheck) {
        Write-Host "  3. Run cargo gc clippy --all-targets -- -D warnings"
    }
    Write-Host "  4. Create annotated tag '$tagName'"
    if ($Push) {
        Write-Host "  5. Push commit and tag to origin (triggers .github/workflows/release.yml)"
    } else {
        Write-Host "  5. Run manually when ready: git push origin HEAD --follow-tags"
    }
    return
}

if ($targetVersion -ne $currentVersion) {
    Write-Host "`n==> Updating Cargo.toml to $targetVersion" -ForegroundColor Cyan
    $updatedRaw = $versionRegex.Replace($cargoRaw, "`${1}$targetVersion`${3}", 1)
    [System.IO.File]::WriteAllText($cargoTomlPath, $updatedRaw, [System.Text.UTF8Encoding]::new($false))

    Write-Host "==> Refreshing Cargo.lock via cargo gc check" -ForegroundColor Cyan
    & cargo gc check --workspace
    if ($LASTEXITCODE -ne 0) { throw "cargo gc check failed ($LASTEXITCODE)" }
}

if (-not $SkipCheck) {
    Write-Host "==> Running workspace clippy check via cargo gc" -ForegroundColor Cyan
    & cargo gc clippy --all-targets -- -D warnings
    if ($LASTEXITCODE -ne 0) { throw "cargo gc clippy failed ($LASTEXITCODE)" }
}

if ($targetVersion -ne $currentVersion) {
    & git add Cargo.toml Cargo.lock
    if ($LASTEXITCODE -ne 0) { throw "git add failed ($LASTEXITCODE)" }
    & git commit -m "chore(release): $tagName"
    if ($LASTEXITCODE -ne 0) { throw "git commit failed ($LASTEXITCODE)" }
}

Write-Host "==> Creating annotated tag $tagName" -ForegroundColor Cyan
& git tag -a $tagName -m "Release $tagName"
if ($LASTEXITCODE -ne 0) { throw "git tag failed ($LASTEXITCODE)" }

if ($Push) {
    Write-Host "==> Pushing commit and tag $tagName to origin" -ForegroundColor Cyan
    & git push origin HEAD --follow-tags
    if ($LASTEXITCODE -ne 0) { throw "git push failed ($LASTEXITCODE)" }
    Write-Host "`nTriggered GitHub Actions Release workflow for $tagName." -ForegroundColor Green
} else {
    Write-Host "`nLocal tag $tagName created. Push to trigger GitHub Release:" -ForegroundColor Green
    Write-Host "  git push origin HEAD --follow-tags" -ForegroundColor White
}
