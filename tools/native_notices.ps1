# SPDX-License-Identifier: CC0-1.0
param([string]$Target = 'x86_64-pc-windows-msvc')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$manifest = Join-Path $root 'native/crates/extension/Cargo.toml'
$tree = & cargo tree --locked --manifest-path $manifest --target $Target --features pyo3/extension-module `
    --edges normal,build --prefix none --format '{p}'
if ($LASTEXITCODE -ne 0) { throw 'Could not enumerate active dependencies' }
$active = @{}
foreach ($line in $tree) {
    if ($line -match '^([\w-]+) v([\w.+-]+)') { $active[$matches[1]+' '+$matches[2]] = $true }
}
$metadata = & cargo metadata --locked --manifest-path $manifest --format-version 1 --filter-platform $Target
if ($LASTEXITCODE -ne 0) { throw 'Could not read dependency metadata' }
$packages = ($metadata | ConvertFrom-Json).packages
$groups = [ordered]@{}
foreach ($package in ($packages | Sort-Object name,version)) {
    $key = $package.name + ' ' + $package.version
    if (-not $active.ContainsKey($key) -or ($package.name -like 'topopatch-*' -and $package.name -ne 'topopatch-geometry')) { continue }
    $dir = Split-Path -Parent $package.manifest_path
    $files = @(Get-ChildItem -LiteralPath $dir -Recurse -File | Where-Object Name -Match '^(LICENSE|LICENCE|NOTICE|COPYING|COPYRIGHT|AUTHORS)([._-]|$)' | Sort-Object FullName)
    if (-not $files) { throw "Inspect license notices for $key" }
    foreach ($file in $files) {
        $text = [IO.File]::ReadAllText($file.FullName).Replace("`r`n","`n").TrimEnd()
        if (-not $groups.Contains($text)) { $groups[$text] = [Collections.Generic.List[string]]::new() }
        $groups[$text].Add("$key ($([IO.Path]::GetRelativePath($dir, $file.FullName).Replace('\','/')))")
    }
    # Some crates license individual implementation files in their source headers.
    foreach ($file in (Get-ChildItem -LiteralPath $dir -Recurse -File | Where-Object Extension -In '.rs','.c','.h','.cpp','.s','.asm' | Sort-Object FullName)) {
        $source = [IO.File]::ReadAllText($file.FullName).Replace("`r`n","`n")
        foreach ($header in [regex]::Matches($source, '(?im)^(//[/!]?)[ \t]*Copyright[^\n]*(?:\n\1(?![/!])[^\n]*)*')) {
            $text = $header.Value.TrimEnd()
            if (-not $groups.Contains($text)) { $groups[$text] = [Collections.Generic.List[string]]::new() }
            $groups[$text].Add("$key ($([IO.Path]::GetRelativePath($dir, $file.FullName).Replace('\','/')))")
        }
    }
}
$lines = [Collections.Generic.List[string]]::new()
$lines.Add("Topopatch native build dependencies for $Target")
$lines.Add('Identical license texts are shared below. Each heading identifies the crates that supply that text.')
foreach ($text in $groups.Keys) {
    $lines.Add('')
    $lines.Add(($groups[$text] -join ', '))
    $lines.Add('')
    $lines.Add($text)
}
[IO.File]::WriteAllText((Join-Path $root 'licenses/NATIVE-DEPENDENCIES.txt'), ($lines -join "`n")+"`n", [Text.UTF8Encoding]::new($false))

$sysroot = & rustc --print sysroot
if ($LASTEXITCODE -ne 0) { throw 'Could not identify Rust toolchain' }
Copy-Item -LiteralPath (Join-Path $sysroot 'share/doc/rust/COPYRIGHT-library.html') -Destination (Join-Path $root 'licenses/RUST-STANDARD-LIBRARY.html') -Force
