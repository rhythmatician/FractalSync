param([switch]$Probe)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ([System.Environment]::OSVersion.Platform -ne [System.PlatformID]::Win32NT) {
    throw 'This helper is for Windows. On other systems run lake build FractalSync:docs.'
}

Push-Location $PSScriptRoot
$previousPath = $env:PATH
$previousCPath = $env:CPATH
$tempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("fractalsync-docgen-" + [guid]::NewGuid())
$configPath = Join-Path $PSScriptRoot '..\.lake\packages\UnicodeBasic\lakefile.lean'
$original = $null
$changed = $false
try {
    # Resolve the committed workspace manifest and download missing packages without building them.
    & lake env lean --version | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Could not initialize the documentation workspace.' }
    $toolchain = (& lean --print-prefix).Trim()
    if ($LASTEXITCODE -ne 0) { throw 'Could not locate the pinned Lean toolchain.' }

    $manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'lake-manifest.json') -Raw | ConvertFrom-Json
    $package = @($manifest.packages | Where-Object { $_.name -eq 'UnicodeBasic' })
    if ($package.Count -ne 1) { throw 'The UnicodeBasic manifest entry is missing or ambiguous.' }
    $packageDir = Split-Path -Parent $configPath
    $revision = (& git -C $packageDir rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or $revision -ne $package[0].rev) { throw 'UnicodeBasic is not at its pinned revision.' }
    $dirty = @(& git -C $packageDir status --porcelain -- lakefile.lean)
    if ($LASTEXITCODE -ne 0 -or $dirty.Count -ne 0) { throw 'UnicodeBasic lakefile.lean has local changes.' }

    $original = [System.IO.File]::ReadAllBytes($configPath)
    $text = [System.Text.Encoding]::UTF8.GetString($original)
    $old = 'precompileModules := true'
    if (($text.Split(@($old), [System.StringSplitOptions]::None)).Count -ne 2) {
        throw 'UnicodeBasic configuration does not match the expected pinned version.'
    }

    New-Item -ItemType Directory -Path $tempDir | Out-Null
    $cc = Join-Path $tempDir 'cc.exe'
    $clang = Join-Path $toolchain 'bin\clang.exe'
    try { New-Item -ItemType HardLink -Path $cc -Target $clang | Out-Null }
    catch { Copy-Item -LiteralPath $clang -Destination $cc }
    $env:PATH = "$tempDir;$(Join-Path $toolchain 'bin');$previousPath"
    $env:CPATH = "$(Join-Path $toolchain 'include\clang');$previousCPath"
    $changed = $true
    [System.IO.File]::WriteAllBytes($configPath, [System.Text.Encoding]::UTF8.GetBytes($text.Replace($old, 'precompileModules := false')))

    if ($Probe) {
        & lake build '@doc-gen4/doc-gen4'
        if ($LASTEXITCODE -ne 0) { throw 'Could not build the documentation generator.' }
        $generator = Join-Path $PSScriptRoot '..\.lake\packages\doc-gen4\.lake\build\bin\doc-gen4.exe'
        $commit = (& git -C $PSScriptRoot rev-parse HEAD).Trim()
        if ($LASTEXITCODE -ne 0) { throw 'Could not determine the source revision.' }
        $source = "https://github.com/rhythmatician/FractalSync/blob/$commit/formal/FractalSync/ScaleMetric.lean"
        & lake env $generator bibPrepass --build .lake/probe --none
        if ($LASTEXITCODE -ne 0) { throw 'Could not prepare probe references.' }
        & lake env $generator single --build .lake/probe FractalSync.ScaleMetric $source
        if ($LASTEXITCODE -ne 0) { throw 'Could not generate the probe page.' }
        & lake env $generator index --build .lake/probe
        if ($LASTEXITCODE -ne 0) { throw 'Could not generate the probe search index.' }
    }
    else {
        & lake build FractalSync:docs
        if ($LASTEXITCODE -ne 0) { throw 'Documentation build failed.' }
    }
}
finally {
    try {
        if ($changed) { [System.IO.File]::WriteAllBytes($configPath, $original) }
    }
    finally {
        $env:PATH = $previousPath
        $env:CPATH = $previousCPath
        try {
            $cc = Join-Path $tempDir 'cc.exe'
            if (Test-Path -LiteralPath $cc) { Remove-Item -LiteralPath $cc -Force }
            if (Test-Path -LiteralPath $tempDir) { [System.IO.Directory]::Delete($tempDir) }
        }
        finally { Pop-Location }
    }
}
