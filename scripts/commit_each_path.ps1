param(
    [Parameter(Mandatory = $false)]
    [string] $Root = (Get-Location).Path,
    [switch] $WhatIf
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Get-RepoFiles {
    param([string] $Base)
    $baseResolved = (Resolve-Path $Base).Path
    Get-ChildItem -Path $baseResolved -Recurse -File -Force | ForEach-Object {
        $p = $_.FullName
        if ($p -match '\\\.git\\') { return }
        if ($p -match '\\venv\\' -or $p -match '/venv/') { return }
        if ($p -match '\\.venv\\' -or $p -match '/.venv/') { return }
        if ($p -match '__pycache__') { return }
        if ($p -match '\.pytest_cache') { return }
        if ($p -like '*.pyc') { return }
        if ($p -match '[\\/]\.env$') { return }
        if ($p -match '\.pth$') { return }
        if ($p -match '\\logs\\' -or $p -match '/logs/') { return }
        if ($p -match '\.log$') { return }
        $rel = $p.Substring($baseResolved.Length).TrimStart("\", "/") -replace '\\', '/'
        [PSCustomObject]@{ Rel = $rel; Full = $p }
    } | Sort-Object Rel
}

Push-Location $Root
if (-not (Test-Path ".git")) {
    Pop-Location
    Write-Error "Run this from the repository root (no .git found)."
}
$list = @(Get-RepoFiles -Base ".")
if ($list.Count -eq 0) {
    Pop-Location
    Write-Error "No files to commit."
}
Write-Host "Files: $($list.Count)" -ForegroundColor Cyan
if ($WhatIf) {
    $list | ForEach-Object { Write-Host "  $($_.Rel)" }
    Pop-Location
    return
}
foreach ($item in $list) {
    git add -- $item.Rel
    if (git diff --cached --quiet) { continue }
    $msg = "Add $($item.Rel)"
    git commit -m $msg
}
Pop-Location
Write-Host "Done." -ForegroundColor Green
