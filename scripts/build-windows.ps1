#Requires -Version 5.1
<#
.SYNOPSIS
    Build the Sweetsplat desktop app on Windows:
      1. web UI (npm run build)
      2. native shell + Brush/wgpu trainer (cargo build --release -p mvsplat-studio)
      3. optional portable standalone directory & zip (-Standalone)

.EXAMPLE
    pwsh -File scripts/build-windows.ps1 -Standalone
#>
param(
    [switch]$SkipWeb,
    [switch]$SkipCargo,
    [switch]$SkipProbe,
    [switch]$Standalone
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Brush = Join-Path $Root "brush-wasm"
$Bin = [System.IO.Path]::Combine($Brush, "target", "release", "mvsplat-studio.exe")
$PyVersion = "3.12"
$ProbeTimeoutSec = 30

function Invoke-Checked {
    param(
        [Parameter(Mandatory)][string]$FilePath,
        [string[]]$Arguments = @()
    )
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')"
    }
}

if (-not $SkipWeb) {
    Write-Host "==> Building web UI"
    Push-Location (Join-Path $Root "web")
    $prevViteEngine = $env:VITE_ENGINE
    try {
        if (-not (Test-Path "node_modules")) {
            Invoke-Checked "npm" @("ci")
        }
        $env:VITE_ENGINE = "server"
        Invoke-Checked "npm" @("exec", "--", "vite", "build")
    } finally {
        if ($null -eq $prevViteEngine) {
            Remove-Item Env:VITE_ENGINE -ErrorAction SilentlyContinue
        } else {
            $env:VITE_ENGINE = $prevViteEngine
        }
        Pop-Location
    }
}

if (-not $SkipCargo) {
    Write-Host "==> Building mvsplat-studio (release)"
    Push-Location $Brush
    try {
        Invoke-Checked "cargo" @("build", "--release", "-p", "mvsplat-studio")
    } finally {
        Pop-Location
    }
}

if (-not (Test-Path $Bin -PathType Leaf)) {
    throw "Missing binary: $Bin"
}

if (-not $SkipProbe) {
    Write-Host "==> Probing GPU (timeout ${ProbeTimeoutSec}s)"
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $Bin
    $psi.Arguments = "probe"
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    try {
        if (-not $proc.WaitForExit($ProbeTimeoutSec * 1000)) {
            try { $proc.Kill() } catch {}
            Write-Warning "GPU probe timed out after ${ProbeTimeoutSec}s; native training may be unavailable"
        } else {
            $out = $proc.StandardOutput.ReadToEnd().Trim()
            $err = $proc.StandardError.ReadToEnd().Trim()
            if ($out) { Write-Host $out }
            if ($proc.ExitCode -ne 0) {
                if ($err) { Write-Warning $err }
                Write-Warning "GPU probe exited with $($proc.ExitCode); native training may be unavailable"
            }
        }
    } finally {
        $proc.Dispose()
    }
}

$CargoTomlPath = [System.IO.Path]::Combine($Brush, "studio", "Cargo.toml")
$CargoToml = Get-Content -Raw $CargoTomlPath
$VersionMatch = [regex]::Match($CargoToml, '(?m)^version\s*=\s*"([^"]+)"')
if (-not $VersionMatch.Success) {
    throw "Could not parse version from brush-wasm/studio/Cargo.toml"
}
$Version = $VersionMatch.Groups[1].Value

if (-not $Standalone) {
    Write-Host "==> Done: $Bin (version $Version)"
    exit 0
}

$WebIndex = [System.IO.Path]::Combine($Root, "web", "dist", "index.html")
if (-not (Test-Path $WebIndex -PathType Leaf)) {
    throw "Missing web/dist/index.html (run without -SkipWeb)"
}

$DistRoot = Join-Path $Root "dist-app"
$OutDir = Join-Path $DistRoot "Sweetsplat"
$Staging = Join-Path $DistRoot ".Sweetsplat.staging"
$AppDir = Join-Path $Staging "app"
$PyDir = Join-Path $AppDir ".venv"
$Reqs = [System.IO.Path]::GetTempFileName()

New-Item -ItemType Directory -Force -Path $DistRoot | Out-Null
if (Test-Path $Staging) {
    Remove-Item -Recurse -Force $Staging
}

try {
    Write-Host "==> Assembling standalone bundle ($Version)"
    New-Item -ItemType Directory -Force -Path (Join-Path $AppDir "src") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $AppDir "web") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $AppDir "examples") | Out-Null

    $StagedExe = Join-Path $Staging "mvsplat-studio.exe"
    Copy-Item -Force $Bin $StagedExe

    Write-Host "==> Embedding Python $PyVersion and backend dependencies"
    Invoke-Checked "uv" @("python", "install", $PyVersion)
    $BasePy = (& uv python find --managed-python $PyVersion).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $BasePy) {
        throw "uv python find --managed-python $PyVersion failed"
    }
    $BasePrefix = (& $BasePy -c "import sys; print(sys.base_prefix)").Trim()
    if ($LASTEXITCODE -ne 0 -or -not $BasePrefix) {
        throw "Failed to determine Python sys.base_prefix"
    }

    Copy-Item -Path $BasePrefix -Destination $PyDir -Recurse -Force

    $Py = Join-Path $PyDir "python.exe"
    if (-not (Test-Path $Py -PathType Leaf)) {
        $Py = [System.IO.Path]::Combine($PyDir, "Scripts", "python.exe")
    }
    if (-not (Test-Path $Py -PathType Leaf)) {
        throw "Embedded python.exe not found under $PyDir"
    }

    # Blank $env:USERPROFILE\ in mvsplat-studio.exe (same-length byte replacement)
    # so panic paths do not ship the build machine's username.
    if ($env:USERPROFILE) {
        $blankScript = @'
import os, pathlib, sys
exe = pathlib.Path(sys.argv[1])
home = sys.argv[2].rstrip(os.sep + "/")
parent, leaf = os.path.split(home)
if leaf:
    blank = "x" * len(leaf)
    data = exe.read_bytes()
    for sep in (chr(92), "/"):
        norm_parent = parent.replace(chr(92), sep).replace("/", sep).rstrip(sep)
        src = (norm_parent + sep + leaf + sep).encode("utf-8")
        dst = (norm_parent + sep + blank + sep).encode("utf-8")
        if len(src) == len(dst):
            data = data.replace(src, dst)
    exe.write_bytes(data)
'@
        Invoke-Checked $Py @("-c", $blankScript, $StagedExe, $env:USERPROFILE)
    }

    Push-Location $Root
    try {
        Invoke-Checked "uv" @("export", "--frozen", "--no-dev", "--no-emit-project", "--no-hashes", "--quiet", "-o", $Reqs)
    } finally {
        Pop-Location
    }
    Invoke-Checked "uv" @("pip", "install", "--quiet", "--python", $Py, "--break-system-packages", "-r", $Reqs)

    $Site = (& $Py -c "import sysconfig; print(sysconfig.get_paths()['purelib'])").Trim()
    if ($LASTEXITCODE -ne 0 -or -not $Site) {
        throw "Failed to resolve embedded site-packages path"
    }

    $pthScript = 'import os, pathlib, sys; site, src = sys.argv[1], sys.argv[2]; (pathlib.Path(site) / "sweetsplat.pth").write_text(os.path.relpath(src, site) + chr(10), encoding="utf-8")'
    Invoke-Checked $Py @("-c", $pthScript, $Site, (Join-Path $AppDir "src"))

    # Strip console scripts (carry absolute build-machine paths); keep python*.exe if present.
    $ScriptsDir = Join-Path $PyDir "Scripts"
    if (Test-Path $ScriptsDir -PathType Container) {
        Get-ChildItem -Path $ScriptsDir -Force | Where-Object {
            $_.Name -notlike 'python*.exe'
        } | Remove-Item -Recurse -Force
    }

    $pruneTargets = @(
        [System.IO.Path]::Combine($PyDir, "Lib", "test"),
        [System.IO.Path]::Combine($PyDir, "Lib", "idlelib"),
        [System.IO.Path]::Combine($PyDir, "Lib", "tkinter"),
        [System.IO.Path]::Combine($PyDir, "Lib", "turtledemo"),
        (Join-Path $PyDir "tcl"),
        (Join-Path $PyDir "include"),
        (Join-Path $PyDir "libs"),
        (Join-Path $PyDir "Doc")
    )
    foreach ($target in $pruneTargets) {
        if (Test-Path $target) {
            Remove-Item -Recurse -Force $target
        }
    }

    Copy-Item -Recurse -Force ([System.IO.Path]::Combine($Root, "src", "multiview_splat")) ([System.IO.Path]::Combine($AppDir, "src", "multiview_splat"))
    Copy-Item -Recurse -Force ([System.IO.Path]::Combine($Root, "web", "dist")) ([System.IO.Path]::Combine($AppDir, "web", "dist"))
    Copy-Item -Recurse -Force ([System.IO.Path]::Combine($Root, "examples", "fruits")) ([System.IO.Path]::Combine($AppDir, "examples", "fruits"))
    Copy-Item -Recurse -Force (Join-Path $Root "configs") (Join-Path $AppDir "configs")
    Copy-Item -Force (Join-Path $Root "pyproject.toml") (Join-Path $AppDir "pyproject.toml")
    Copy-Item -Force (Join-Path $Root "LICENSE") (Join-Path $AppDir "LICENSE")
    [System.IO.File]::WriteAllBytes((Join-Path $AppDir ".sweetsplat-bundled"), [byte[]]@())

    Get-ChildItem -Path $AppDir -Directory -Recurse -Filter "__pycache__" -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force

    Write-Host "==> Precompiling Python bytecode"
    $sep = [System.IO.Path]::DirectorySeparatorChar
    $CompilePrefix = "C:${sep}Sweetsplat${sep}app"
    Invoke-Checked $Py @("-m", "compileall", "-q", "-j", "0", "-s", $AppDir, "-p", $CompilePrefix, (Join-Path $AppDir "src"), $Site)

    if (Test-Path $OutDir) {
        Remove-Item -Recurse -Force $OutDir
    }
    Move-Item -Path $Staging -Destination $OutDir
} finally {
    if (Test-Path $Reqs) {
        Remove-Item -Force $Reqs -ErrorAction SilentlyContinue
    }
    if (Test-Path $Staging) {
        Remove-Item -Recurse -Force $Staging -ErrorAction SilentlyContinue
    }
}

$ZipPath = Join-Path $DistRoot "Sweetsplat-$Version-windows-x86_64.zip"
Write-Host "==> Zipping $ZipPath"
if (Test-Path $ZipPath) {
    Remove-Item -Force $ZipPath
}
Invoke-Checked "tar.exe" @("-a", "-c", "-f", $ZipPath, "-C", $DistRoot, "Sweetsplat")

$ZipSizeMB = [math]::Round((Get-Item $ZipPath).Length / 1MB, 1)
Write-Host "==> Done: $ZipPath (${ZipSizeMB} MB)"
