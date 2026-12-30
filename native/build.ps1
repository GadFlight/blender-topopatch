# SPDX-License-Identifier: CC0-1.0
param([string]$Maturin = 'maturin', [switch]$Distribution)
$ErrorActionPreference = 'Stop'
$crate = $PSScriptRoot
$repo = Split-Path -Parent $crate
$target = if ($env:CARGO_TARGET_DIR) {
    [IO.Path]::GetFullPath($env:CARGO_TARGET_DIR)
} else { Join-Path $crate 'target' }
$profile = if ($Distribution) { 'dist' } else { 'release' }
$cpu = if ($Distribution) { 'x86-64-v3' } else { 'native' }
$previousFlags = $env:CARGO_ENCODED_RUSTFLAGS
try {
    $flags = @('-C', "target-cpu=$cpu")
    if ($Distribution) {
        # Scrub build paths from Rust panic locations and the MSVC debug directory.
        $flags += @("--remap-path-prefix=$repo=source",
                    "--remap-path-prefix=$([Environment]::GetFolderPath('UserProfile'))=builder",
                    '-C', 'strip=debuginfo', '-C', 'link-arg=/PDBALTPATH:%_PDB%')
    }
    $env:CARGO_ENCODED_RUSTFLAGS = $flags -join [char]31
    $wheels = Join-Path $target "$profile-wheels"
    # pyproject.toml selects the extension package (`crates/extension`).
    Push-Location $crate
    try { & $Maturin build --locked --profile $profile --target-dir $target --out $wheels }
    finally { Pop-Location }
    if ($LASTEXITCODE -ne 0) { throw 'Topopatch engine build failed' }
    $library = Join-Path $target "$profile/_analysis.dll"
    if ($Distribution) {
        Write-Output "Distribution engine: $library"
        return
    }
    $version = (Get-FileHash -LiteralPath $library -Algorithm SHA256).Hash.ToLowerInvariant()
    $runtime = Join-Path $repo 'topopatch/native'
    $destination = Join-Path $runtime "deployed/$version"
    $null = New-Item -ItemType Directory -Path $destination -Force
    $extension = Join-Path $destination '_analysis.pyd'
    if (-not (Test-Path -LiteralPath $extension)) {
        Copy-Item -LiteralPath $library -Destination "$extension.partial" -Force
        Move-Item -LiteralPath "$extension.partial" -Destination $extension
    }
    $active = Join-Path $runtime 'active.txt'
    Set-Content -LiteralPath "$active.partial" -Value $version -Encoding ascii
    Move-Item -LiteralPath "$active.partial" -Destination $active -Force
    Write-Output "Development engine: $extension"
} finally {
    $env:CARGO_ENCODED_RUSTFLAGS = $previousFlags
}
