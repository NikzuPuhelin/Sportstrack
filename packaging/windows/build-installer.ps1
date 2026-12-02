<#
.SYNOPSIS
  Build the Sportstrack Windows installer (dist\Sportstrack-<version>-x64.msi) on this computer.

.DESCRIPTION
  Double-click Build-Installer.cmd, or run:
      powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\build-installer.ps1 [-NoModels] [-Test] [-Yes]

  What the build needs - each is installed with winget when it is missing, after asking (-Yes: without asking):
    * Python 3.13, 64-bit (python.org's: the installer contains exactly the Python that builds it)
    * a .NET SDK, 6 or newer (WiX Toolset runs on it; winget installs the .NET 8 SDK)
    * the Visual C++ runtime (from Visual Studio when it is installed, else the Visual C++ Redistributable)
  WiX Toolset 5.0.2 and its UI and Util extensions go into the build folder, not into this user's tools.
  The build downloads the embeddable Python, the packages and the model files: it needs the internet.
  Written for Windows PowerShell 5.1 (every Windows 10 and 11 has it) and PowerShell 7.

.PARAMETER NoModels
  Leave the model files out of the installer (the program downloads them on its first run).
.PARAMETER Test
  Afterwards install the new installer, use it, add the service and remove it again (run as administrator).
.PARAMETER Yes
  Install what is missing without asking.
#>
param([switch] $NoModels, [switch] $Test, [switch] $Yes)

$ErrorActionPreference = "Stop"
$PythonVersion = "3.13"
$WixVersion = "5.0.2"   # build_msi.py's WIX_VERSION

# A function that reads a program's output sets $ErrorActionPreference = "Continue" for itself: Windows PowerShell
# turns the program's redirected error output into errors, which "Stop" would make fatal.

function Find-Root {
    $dir = $PSScriptRoot
    while ($dir -and -not (Test-Path (Join-Path $dir "pyproject.toml"))) { $dir = Split-Path $dir -Parent }
    if (-not $dir) { throw "pyproject.toml not found above $($PSScriptRoot), so run this from the Sportstrack folder" }
    return $dir
}
function Step([string] $text) { Write-Host ""; Write-Host "==> $text" -ForegroundColor Cyan }
function Update-Path {
    # What winget installs is on the registry's PATH, not yet on this window's. The build's WiX comes first.
    $parts = @($wixHome, [Environment]::GetEnvironmentVariable("Path", "Machine"),
               [Environment]::GetEnvironmentVariable("Path", "User"))
    $env:Path = ($parts | Where-Object { $_ }) -join ";"
}
function Install-Missing([string] $what, [string] $wingetId) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "$what is missing and winget is not available: install $what yourself, then run this again"
    }
    if (-not $Yes) {
        $answer = Read-Host "$what is missing. Install it now with winget ($wingetId)? [Y/n]"
        if ($answer -and $answer -notmatch "^[Yy]") { throw "$what is needed to build the installer" }
    }
    & winget install --id $wingetId --exact --silent --accept-source-agreements --accept-package-agreements
    if ($LASTEXITCODE -ne 0) { throw "winget could not install $what (exit code $LASTEXITCODE)" }
    Update-Path
}
function Find-Python {
    # 64-bit CPython: as registered (PEP 514: for this user or for everyone), else through the py launcher
    $ErrorActionPreference = "Continue"
    foreach ($hive in @("HKCU:", "HKLM:")) {
        $key = Get-ItemProperty "$hive\Software\Python\PythonCore\$PythonVersion\InstallPath" -ErrorAction SilentlyContinue
        if (-not $key) { continue }
        $exe = $key.ExecutablePath
        if (-not $exe -and $key.'(default)') { $exe = Join-Path $key.'(default)' "python.exe" }
        if ($exe -and (Test-Path $exe)) { return $exe }
    }
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $exe = & py "-$PythonVersion-64" -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $exe) { return "$exe".Trim() }
    }
    return $null
}
function Find-DotnetSdk {
    # the newest .NET SDK, 6 or newer (what WiX Toolset 5 needs), as "dotnet --list-sdks" shows it
    $ErrorActionPreference = "Continue"
    if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) { return $null }
    $sdks = @(& dotnet --list-sdks 2>$null | Where-Object { "$_" -match "^(\d+)\." -and [int]$Matches[1] -ge 6 })
    if ($sdks.Count -eq 0) { return $null }
    return "$($sdks[-1])"
}
function Get-WixVersion {
    $ErrorActionPreference = "Continue"
    if (-not (Test-Path $wix)) { return "" }
    return "$(& $wix --version 2>$null)".Trim()
}
function Test-VCRuntime {
    # as build_msi.py looks: the newest Visual Studio's redistributable folder, else the Redistributable in System32
    $ErrorActionPreference = "Continue"
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vs = "$(& $vswhere -latest -products * -property installationPath 2>$null)".Trim()
        if ($vs -and (Get-ChildItem (Join-Path $vs "VC\Redist\MSVC\*\x64\Microsoft.VC14*.CRT\msvcp140.dll") -ErrorAction SilentlyContinue)) {
            return $true
        }
    }
    return (Test-Path (Join-Path $env:SystemRoot "System32\msvcp140.dll"))
}
function Test-Admin {
    $me = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
    return $me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

$root = Find-Root
Set-Location $root
Write-Host "Sportstrack Windows installer build, in $root"
if ($Test -and -not (Test-Admin)) { throw "-Test installs for every user: run this window as administrator" }

# The deepest file of the packages is some 160 characters below the work folder, and Windows stops at 260 unless
# long paths are turned on: from a long folder (an "Extract All" in Downloads) the build works in a short one.
$work = Join-Path $root "build\windows"
$longPaths = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -ErrorAction SilentlyContinue).LongPathsEnabled
if ($longPaths -ne 1 -and $work.Length -gt 70) {
    $work = Join-Path $env:SystemDrive "sportstrack-build"
    Write-Host "    (this folder's path is long and Windows' long paths are off: the build works in $work)"
}
$wixHome = Join-Path $work "wix"
$wix = Join-Path $wixHome "wix.exe"
$env:WIX_EXTENSIONS = $wixHome   # wix keeps its "global" extensions in $env:WIX_EXTENSIONS\.wix\extensions
Update-Path

Step "1. Python $PythonVersion (64-bit)"
$python = Find-Python
if (-not $python) {
    Install-Missing "Python $PythonVersion" "Python.Python.$PythonVersion"
    $python = Find-Python
    if (-not $python) { throw "Python $PythonVersion was installed but is not found: open a new window and run this again" }
}
Write-Host "    $python"

Step "2. .NET SDK"
$sdk = Find-DotnetSdk
if (-not $sdk) {
    Install-Missing "The .NET 8 SDK" "Microsoft.DotNet.SDK.8"
    $sdk = Find-DotnetSdk
    if (-not $sdk) { throw "the .NET SDK was installed but is not found: open a new window and run this again" }
}
Write-Host "    $sdk"

Step "3. WiX Toolset $WixVersion"
if ((Get-WixVersion) -notmatch ('^' + [regex]::Escape($WixVersion) + '(\+|$)')) {
    if (Test-Path $wix) { & dotnet tool uninstall wix --tool-path $wixHome | Out-Null }
    & dotnet tool install wix --version $WixVersion --tool-path $wixHome
    if ($LASTEXITCODE -ne 0) { throw "WiX Toolset could not be installed (dotnet tool, exit code $LASTEXITCODE)" }
}
$cache = Join-Path $wixHome ".wix\extensions"
$missing = @(@("WixToolset.UI.wixext", "WixToolset.Util.wixext") |
             Where-Object { -not (Test-Path (Join-Path $cache "$_\$WixVersion")) } |
             ForEach-Object { "$_/$WixVersion" })
if ($missing.Count -gt 0) {
    & $wix extension add -g @missing
    if ($LASTEXITCODE -ne 0) { throw "the WiX extensions could not be added (exit code $LASTEXITCODE)" }
}
Write-Host "    wix $(Get-WixVersion) in $wixHome"

Step "4. The Visual C++ runtime"
if (-not (Test-VCRuntime)) { Install-Missing "The Visual C++ Redistributable (x64)" "Microsoft.VCRedist.2015+.x64" }
Write-Host "    found"

Step "5. The installer (this takes a while: about 1 GB of packages, compressed into one file)"
$buildArgs = @((Join-Path $root "packaging\windows\build_msi.py"), "--work", $work)
if ($NoModels) { $buildArgs += "--no-models" }
& $python @buildArgs
if ($LASTEXITCODE -ne 0) { throw "the build failed (see above)" }
$msi = Get-ChildItem (Join-Path $root "dist") -Filter "Sportstrack-*-x64.msi" | Sort-Object LastWriteTime | Select-Object -Last 1

if ($Test) {
    Step "6. Install it, use it, add the service, remove it"
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "packaging\windows\smoke-test.ps1")
    if ($LASTEXITCODE -ne 0) { throw "the installer's test failed (see above; install.log, service.log, uninstall.log)" }
}

Step "Done"
Write-Host "    $($msi.FullName)  ($([math]::Round($msi.Length / 1MB)) MB)"
Write-Host "    Install it by opening it, or: msiexec /i `"$($msi.FullName)`""
$server = Get-ChildItem (Join-Path $root "dist") -Filter "Sportstrack-Server-*-x64.zip" | Sort-Object LastWriteTime | Select-Object -Last 1
if ($server) {
    Write-Host "    For Windows Server: $($server.FullName)"
    Write-Host "    (copy it to the server, extract it, double-click Install-SportstrackServer.cmd)"
}
Write-Host "    (the build's work folder, $work, can be deleted)"
