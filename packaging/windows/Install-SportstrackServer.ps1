<#
.SYNOPSIS
  Install or update the Sportstrack backend on Windows Server, as a service the other computers on the network use:
  one run does everything on the server's side.

.DESCRIPTION
  Double-click Install-SportstrackServer.cmd (it asks for administrator rights), or in PowerShell:
      powershell -NoProfile -ExecutionPolicy Bypass -File Install-SportstrackServer.ps1 [options]

  One run:
    1. checks the server: 64-bit Windows Server 2016 or newer (or Windows 10 / 11), the port;
    2. installs or updates Sportstrack from its .msi with every feature: the program with its own Python, its
       packages and the model files, the sportstrack command, and the background service (account LocalService,
       started at boot, restarted when it fails);
    3. sets the service up for the network in C:\ProgramData\Sportstrack\sportstrack.env: it listens on every address
       (-Listen) on -Port and accepts the names this server is reached by - its computer name, its DNS name and
       -AllowHost; optionally it keeps the sessions on another disk (-SessionsDir) and tracks by itself (-Autostart);
    4. opens the port in Windows Firewall, for the service's program only (-FirewallProfile, -RemoteAddress);
    5. restarts the service, waits until it says it is ready, runs the readiness checks, and prints the links that
       sign a browser in (they carry the access token).
  Run it again to update: the settings, the access token and the sessions are kept.  -Uninstall removes it.

  The installer it installs: -Msi; else the newest Sportstrack-*-x64.msi next to this script (the server bundle has
  it there); else the one in dist\ of a checkout; else the one of the latest release on GitHub (its SHA-256 checked).
  Written for Windows PowerShell 5.1 (every supported Windows Server has it) and PowerShell 7.

.PARAMETER Msi
  The installer (.msi) to install.
.PARAMETER Port
  The port the backend listens on (default 8765).
.PARAMETER Listen
  The address it listens on: 0.0.0.0, every network (default), or 127.0.0.1, this server only (behind a reverse proxy).
.PARAMETER AllowHost
  More names browsers reach the server by (DNS aliases, a reverse proxy's public name), comma separated.
.PARAMETER SessionsDir
  Keep the sessions there instead of C:\ProgramData\Sportstrack\sessions (the service account may write there then).
.PARAMETER Autostart
  Start tracking by itself on every camera and stream that is connected.
.PARAMETER FirewallProfile
  The Windows Firewall profiles the port is opened for: Domain,Private (default), or Any.
.PARAMETER RemoteAddress
  Who may connect: Any (default), LocalSubnet, or addresses and ranges such as 10.0.0.0/8,192.168.1.0/24.
.PARAMETER NoFirewall
  Leave Windows Firewall alone (another firewall, or a Group Policy, manages it).
.PARAMETER InstallFolder
  Where the program goes on a first install (default C:\Program Files\Sportstrack).
.PARAMETER Repository
  The GitHub repository whose latest release is downloaded when no installer is at hand.
.PARAMETER Uninstall
  Remove the program, the service and the firewall rule; the settings, the access token and the sessions are kept.
.PARAMETER RemoveData
  With -Uninstall: also delete C:\ProgramData\Sportstrack (settings, token, sessions, logs).
.PARAMETER Yes
  Ask nothing (unattended installs, PowerShell remoting).
.PARAMETER Pause
  Wait for Enter before the window closes (Install-SportstrackServer.cmd passes it when double-clicked).
#>
[CmdletBinding()]
param(
    [string] $Msi,
    [ValidateRange(1, 65535)] [int] $Port = 8765,
    [string] $Listen = "0.0.0.0",
    [string[]] $AllowHost = @(),
    [string] $SessionsDir,
    [switch] $Autostart,
    [string[]] $FirewallProfile = @("Domain", "Private"),
    [string[]] $RemoteAddress = @("Any"),
    [switch] $NoFirewall,
    [string] $InstallFolder,
    [string] $Repository = "NikzuPuhelin/Sportstrack",
    [switch] $Uninstall,
    [switch] $RemoveData,
    [switch] $Yes,
    [switch] $Pause
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # (Windows PowerShell's progress bar makes a big download many times slower)

$ServiceName = "Sportstrack"               # the Windows service (backend\service.py WINDOWS_SERVICE)
$ProductName = "Sportstrack"               # the .msi's product name, as Windows lists installed programs
$ServiceExe = "python\sportstrack-service.exe"   # the service's program, in the installation folder
$FirewallGroup = "Sportstrack"
$LocalService = "*S-1-5-19"                # NT AUTHORITY\LocalService, the service's account, by its SID
$MinBuild = 14393                          # Windows Server 2016 (and Windows 10 1607)
$ReadyWait = 180                           # seconds the service may take to start (the models load first)
$DataDir = Join-Path $env:ProgramData "Sportstrack"
$SettingsFile = Join-Path $DataDir "sportstrack.env"
$Checks = @("python", "platform", "packages", "models", "weights", "hardware", "storage", "settings", "security")
$Given = $PSBoundParameters
$RebootNeeded = $false
$Python = $null

# A function that reads a program's output sets $ErrorActionPreference = "Continue" for itself: Windows PowerShell
# turns the program's redirected error output into errors, which "Stop" would make fatal.

function Step([string] $text) { Write-Host ""; Write-Host "==> $text" -ForegroundColor Cyan }
function Note([string] $text) { Write-Host "    $text" }
function Warn([string] $text) { Write-Host "    ! $text" -ForegroundColor Yellow }

function Split-List([string[]] $values) {
    # "a,b" and "a","b" alike: a list given to -File arrives as one string
    return @($values | ForEach-Object { "$_" -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
}
function Test-Admin {
    $me = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
    return $me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}
function Test-Loopback([string] $address) {
    return @("127.0.0.1", "localhost", "::1", "[::1]") -contains $address.ToLower()
}
function Confirm-Step([string] $question) {
    if ($Yes) { return }
    $answer = Read-Host "$question [Y/n]"
    if ($answer -and $answer -notmatch "^[Yy]") { throw "stopped before changing anything" }
}

function Start-Elevated {
    # this same script again, as administrator, with the same options; it runs in a window of its own
    $hostExe = (Get-Process -Id $PID).Path
    $argList = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"")
    foreach ($entry in $Given.GetEnumerator()) {
        if ($entry.Value -is [System.Management.Automation.SwitchParameter]) {
            if ($entry.Value.IsPresent) { $argList += "-$($entry.Key)" }
        } else {
            $text = (@($entry.Value) | ForEach-Object { "$_" }) -join ","
            if ($text.EndsWith("\")) { $text += "\" }   # (D:\x\ before a closing quote would escape it)
            $argList += "-$($entry.Key)"
            $argList += "`"$text`""
        }
    }
    if (-not $Given.ContainsKey("Pause") -and -not $Yes) { $argList += "-Pause" }   # (its window must stay open)
    Write-Host "Administrator rights are needed: Windows asks for them now."
    try {
        $child = Start-Process -FilePath $hostExe -ArgumentList $argList -Verb RunAs -Wait -PassThru
    } catch {
        throw "administrator rights were not given ($($_.Exception.Message))"
    }
    exit $child.ExitCode
}

function Test-Server {
    if (-not [Environment]::Is64BitOperatingSystem) { throw "Sportstrack needs 64-bit Windows" }
    $os = Get-CimInstance Win32_OperatingSystem
    $build = [int]$os.BuildNumber
    $what = "$($os.Caption), build $build"
    $kind = (Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion" -ErrorAction SilentlyContinue).InstallationType
    if ($kind) { $what += " ($kind)" }
    Note $what
    if ($build -lt $MinBuild) { throw "Windows Server 2016 (build $MinBuild) or newer is needed; this is build $build" }
    if ($os.ProductType -eq 1) { Warn "not a server edition: it works, but a PC that sleeps stops serving" }
}

function Test-PortFree {
    foreach ($listener in @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)) {
        $process = Get-Process -Id $listener.OwningProcess -ErrorAction SilentlyContinue
        $name = if ($process) { $process.ProcessName } else { "process $($listener.OwningProcess)" }
        if ($name -ne "sportstrack-service") {
            throw "port $Port is in use by $($name): choose another one with -Port"
        }
    }
    Note "port $Port is free (or Sportstrack's own)"
}

function Get-InstalledProduct {
    $keys = "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*"
    return @(Get-ItemProperty -Path $keys -ErrorAction SilentlyContinue |
             Where-Object { $_.DisplayName -eq $ProductName -and $_.PSChildName -match "^\{[0-9A-Fa-f-]{36}\}$" })
}

function Get-ReleaseMsi {
    Note "no installer here: downloading the latest release's from github.com/$Repository"
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $headers = @{ "User-Agent" = "Sportstrack-server-installer"; "Accept" = "application/vnd.github+json" }
    $release = Invoke-RestMethod -UseBasicParsing -Headers $headers -Uri "https://api.github.com/repos/$Repository/releases/latest"
    $asset = @($release.assets | Where-Object { $_.name -like "Sportstrack-*-x64.msi" }) | Select-Object -First 1
    if (-not $asset) { throw "the latest release ($($release.tag_name)) has no Sportstrack-*-x64.msi: give one with -Msi" }
    $folder = Join-Path $env:TEMP "Sportstrack-install"
    New-Item -ItemType Directory -Force -Path $folder | Out-Null
    $target = Join-Path $folder $asset.name
    Note "$($asset.browser_download_url) ($([math]::Round($asset.size / 1MB)) MB)"
    Invoke-WebRequest -UseBasicParsing -Headers @{ "User-Agent" = "Sportstrack-server-installer" } -Uri $asset.browser_download_url -OutFile $target
    if ("$($asset.digest)" -match "^sha256:([0-9a-fA-F]{64})$") {
        $expected = $Matches[1]
        $actual = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash
        if ($actual -ne $expected) {
            Remove-Item -LiteralPath $target -Force
            throw "the download's SHA-256 is $actual, the release says $($expected): not installed"
        }
        Note "SHA-256 checked"
    } else {
        Warn "the release names no SHA-256 for it: the download is not checked"
    }
    return $target
}

function Find-Msi {
    if ($Msi) {
        if (-not (Test-Path -LiteralPath $Msi)) { throw "no installer at $Msi" }
        return (Resolve-Path -LiteralPath $Msi).Path
    }
    foreach ($folder in @($PSScriptRoot, (Join-Path $PSScriptRoot "..\..\dist"))) {
        if (-not (Test-Path -LiteralPath $folder)) { continue }
        $found = Get-ChildItem -LiteralPath $folder -Filter "Sportstrack-*-x64.msi" -ErrorAction SilentlyContinue |
                 Sort-Object LastWriteTime | Select-Object -Last 1
        if ($found) { return $found.FullName }
    }
    return Get-ReleaseMsi
}

function Install-Program([string] $msiPath) {
    Unblock-File -LiteralPath $msiPath -ErrorAction SilentlyContinue
    $log = Join-Path $env:TEMP ("Sportstrack-install-{0}.log" -f (Get-Date -Format "yyyyMMdd-HHmmss"))
    $arguments = "/i `"$msiPath`" /qn /norestart ADDLOCAL=ALL /l*v `"$log`""
    if ($InstallFolder) { $arguments += " INSTALLFOLDER=`"$InstallFolder`"" }
    Note "msiexec $arguments"
    $process = Start-Process -FilePath "msiexec.exe" -ArgumentList $arguments -Wait -PassThru
    switch ($process.ExitCode) {
        0 { Note "installed (its log: $log)" }
        3010 { $script:RebootNeeded = $true; Note "installed; Windows asks for a restart to finish (log: $log)" }
        1641 { $script:RebootNeeded = $true; Note "installed; Windows restarts to finish (log: $log)" }
        1618 { throw "another installation is running: wait until it has finished, then run this again" }
        default {
            Get-Content -LiteralPath $log -Tail 40 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "      $_" }
            throw "msiexec ended with $($process.ExitCode) (its log: $log)"
        }
    }
}

function Get-ProgramRoot {
    # where the program is: the service knows (an installation can be in another folder than the default)
    $service = Get-CimInstance Win32_Service -Filter "Name='$ServiceName'"
    if (-not $service) { throw "the service $ServiceName is not there after the installation (see the installer's log)" }
    $command = "$($service.PathName)"
    $exe = if ($command -match '^"([^"]+)"') { $Matches[1] } else { $command.Substring(0, $command.ToLower().IndexOf(".exe") + 4) }
    return Split-Path (Split-Path $exe -Parent) -Parent
}

function Get-SettingsLines {
    if (-not (Test-Path -LiteralPath $SettingsFile)) {
        # the service writes its defaults when it first starts; when it has not yet, write them now
        & $Python -I -X utf8 -c "from sportstrack.backend import winservice; winservice.prepare()"
        if ($LASTEXITCODE -ne 0) { throw "the service's settings file could not be made" }
    }
    $lines = New-Object System.Collections.Generic.List[string]
    foreach ($line in [IO.File]::ReadAllLines($SettingsFile)) { $lines.Add($line) }
    return ,$lines
}
function Get-Setting($lines, [string] $key) {
    $pattern = "^\s*" + [regex]::Escape($key) + "\s*=(.*)$"
    foreach ($line in $lines) { if ($line -match $pattern) { return $Matches[1].Trim() } }
    return ""
}
function Set-Setting($lines, [string] $key, [string] $value) {
    # the line that sets it, else the commented-out example of it, else a new line at the end
    $name = [regex]::Escape($key)
    foreach ($pattern in @("^\s*" + $name + "\s*=", "^\s*#\s*" + $name + "\s*=")) {
        for ($i = 0; $i -lt $lines.Count; $i++) {
            if ($lines[$i] -match $pattern) { $lines[$i] = "$key=$value"; return }
        }
    }
    $lines.Add("$key=$value")
}
function Save-Settings($lines) {
    $utf8 = New-Object System.Text.UTF8Encoding $false
    [IO.File]::WriteAllLines($SettingsFile, [string[]] $lines.ToArray(), $utf8)
}

function Get-ServerNames {
    $names = New-Object System.Collections.Generic.List[string]
    $names.Add($env:COMPUTERNAME.ToLower())
    try {
        $fqdn = [System.Net.Dns]::GetHostEntry([string]$env:COMPUTERNAME).HostName.ToLower()
        if ($fqdn -and -not $names.Contains($fqdn)) { $names.Add($fqdn) }
    } catch { }
    return $names.ToArray()
}
function Get-ServerAddresses {
    return @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
             Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
             Sort-Object InterfaceMetric | ForEach-Object { $_.IPAddress } | Select-Object -Unique)
}

function Get-AccessToken {
    $ErrorActionPreference = "Continue"
    $out = & $Python -I -X utf8 -m sportstrack token --env-file $SettingsFile 2>$null
    if ($LASTEXITCODE -eq 0 -and "$out".Trim()) { return "$out".Trim() }
    $file = Join-Path $DataDir "config\token"   # (an installation older than 0.14.0 looks for it elsewhere)
    if (Test-Path -LiteralPath $file) { return ([IO.File]::ReadAllText($file)).Trim() }
    return $null
}

function Install-Server {
    $network = -not (Test-Loopback $Listen)

    Step "1. This server"
    Test-Server
    Test-PortFree

    Step "2. The installer"
    $msiPath = Find-Msi
    $version = if ((Split-Path $msiPath -Leaf) -match "^Sportstrack-(.+)-x64\.msi$") { $Matches[1] } else { "(version unknown)" }
    Note "$msiPath (Sportstrack $version)"
    foreach ($product in @(Get-InstalledProduct)) {
        Note "installed now: Sportstrack $($product.DisplayVersion) - it is updated; its settings, token and sessions stay"
    }
    if ($network) {
        Note "the service will listen on $($Listen):$Port for the network, protected by an access token"
    } else {
        Note "the service will listen on $($Listen):$Port, for this server only"
    }
    Confirm-Step "Install Sportstrack $version as this server's backend?"

    Step "3. Sportstrack and its service"
    Install-Program $msiPath
    $root = Get-ProgramRoot
    $script:Python = Join-Path $root "python\python.exe"
    $serviceProgram = Join-Path $root $ServiceExe
    Note "the program: $root"

    Step "4. The service's settings ($SettingsFile)"
    $lines = Get-SettingsLines
    Set-Setting $lines "SPORTSTRACK_HOST" $Listen
    Set-Setting $lines "SPORTSTRACK_PORT" "$Port"
    $hosts = New-Object System.Collections.Generic.List[string]
    $wanted = @((Get-Setting $lines "SPORTSTRACK_ALLOW_HOSTS") -split ",") + @(Get-ServerNames) + $AllowHost
    foreach ($name in $wanted) {
        $name = "$name".Trim().ToLower()
        if ($name -and -not $hosts.Contains($name)) { $hosts.Add($name) }
    }
    if ($network -or $AllowHost) { Set-Setting $lines "SPORTSTRACK_ALLOW_HOSTS" ($hosts -join ",") }
    if ($SessionsDir) {
        New-Item -ItemType Directory -Force -Path $SessionsDir | Out-Null
        & icacls.exe $SessionsDir /grant "$($LocalService):(OI)(CI)M" /T /Q | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "the service account could not be given write access to $SessionsDir" }
        Set-Setting $lines "SPORTSTRACK_SESSIONS_DIR" $SessionsDir
    }
    if ($Autostart) { Set-Setting $lines "SPORTSTRACK_AUTOSTART" "1" }
    Save-Settings $lines
    foreach ($key in @("SPORTSTRACK_HOST", "SPORTSTRACK_PORT", "SPORTSTRACK_ALLOW_HOSTS", "SPORTSTRACK_SESSIONS_DIR", "SPORTSTRACK_AUTOSTART")) {
        $value = Get-Setting $lines $key
        if ($value) { Note "$key=$value" }
    }

    Step "5. Windows Firewall"
    if (-not $network) {
        Note "nothing to open: the service listens on $Listen only"
    } elseif ($NoFirewall) {
        Note "left alone (-NoFirewall): allow TCP port $Port for $serviceProgram in the firewall that manages this server"
    } else {
        try {
            Get-NetFirewallRule -Group $FirewallGroup -ErrorAction SilentlyContinue | Remove-NetFirewallRule
            $rule = @{
                DisplayName   = "Sportstrack backend (TCP $Port)"
                Group         = $FirewallGroup
                Description   = "Browsers on the network reach the Sportstrack service (added by Install-SportstrackServer.ps1)"
                Direction     = "Inbound"
                Action        = "Allow"
                Protocol      = "TCP"
                LocalPort     = $Port
                Profile       = $FirewallProfile
                RemoteAddress = $RemoteAddress
                Program       = $serviceProgram
            }
            New-NetFirewallRule @rule | Out-Null
            Note "TCP $Port is open for the service (profiles $($FirewallProfile -join ', '); from $($RemoteAddress -join ', '))"
        } catch {
            Warn "the firewall rule could not be added ($($_.Exception.Message))"
            Warn "a Group Policy may manage the firewall: allow TCP port $Port there"
        }
    }

    Step "6. The service"
    Set-Service -Name $ServiceName -StartupType Automatic
    if ((Get-Service -Name $ServiceName).Status -eq "Running") {
        Restart-Service -Name $ServiceName -Force
    } else {
        Start-Service -Name $ServiceName
    }
    Note "started; waiting until it is ready (at most $ReadyWait s)"
    & $Python -I -X utf8 -m sportstrack health --wait $ReadyWait --ready --env-file $SettingsFile
    if ($LASTEXITCODE -ne 0) {
        $log = Join-Path $DataDir "logs\sportstrack.log"
        Get-Content -LiteralPath $log -Tail 40 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "      $_" }
        throw "the service does not say it is ready (its log: $log)"
    }

    Step "7. Readiness checks"
    $checkArgs = @()
    foreach ($check in $Checks) { $checkArgs += @("--check", $check) }
    & $Python -I -X utf8 -m sportstrack doctor --env-file $SettingsFile @checkArgs
    if ($LASTEXITCODE -ne 0) { Warn "a check failed (above): the service runs, but read what it says" }

    Step "Done: Sportstrack $version is this server's backend"
    if ($network) {
        $token = Get-AccessToken
        Write-Host "    Open it from another computer - the link signs the browser in, so keep it private:"
        foreach ($name in @(@(Get-ServerNames) + @(Get-ServerAddresses) | Select-Object -Unique)) {
            if ($token) {
                Write-Host "      http://$($name):$Port/?token=$token" -ForegroundColor Green
            } else {
                Write-Host "      http://$($name):$Port/" -ForegroundColor Green
            }
        }
        if (-not $token) { Warn "the access token was not found: sportstrack token --url --env-file `"$SettingsFile`"" }
        Note "the link again: sportstrack token --url --env-file `"$SettingsFile`""
    } else {
        Note "on this server: http://localhost:$Port/ (point a reverse proxy here; give its public name with -AllowHost)"
    }
    Note "settings: $SettingsFile (change one, then: Restart-Service $ServiceName)"
    Note "log:      $(Join-Path $DataDir 'logs\sportstrack.log')"
    Note "update:   run this again with a newer installer.  Remove: Install-SportstrackServer.cmd -Uninstall"
    if ($script:RebootNeeded) { Warn "Windows asks for a restart to finish the installation" }
}

function Uninstall-Server {
    Step "Removing Sportstrack"
    $products = @(Get-InstalledProduct)
    $sessions = ""
    if (Test-Path -LiteralPath $SettingsFile) {
        $sessions = Get-Setting ([IO.File]::ReadAllLines($SettingsFile)) "SPORTSTRACK_SESSIONS_DIR"
    }
    if ($RemoveData) {
        Confirm-Step "Remove the program, the service, the firewall rule AND $DataDir (settings, token, sessions)?"
    } else {
        Confirm-Step "Remove the program, the service and the firewall rule (settings, token and sessions stay)?"
    }
    Get-NetFirewallRule -Group $FirewallGroup -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    Note "the firewall rule is removed"
    foreach ($product in $products) {
        $log = Join-Path $env:TEMP ("Sportstrack-uninstall-{0}.log" -f (Get-Date -Format "yyyyMMdd-HHmmss"))
        $process = Start-Process -FilePath "msiexec.exe" -ArgumentList "/x $($product.PSChildName) /qn /norestart /l*v `"$log`"" -Wait -PassThru
        if (@(0, 1605, 3010) -notcontains $process.ExitCode) { throw "msiexec /x ended with $($process.ExitCode) (its log: $log)" }
        Note "Sportstrack $($product.DisplayVersion) is removed"
    }
    if ($products.Count -eq 0) { Note "Sportstrack was not installed" }
    if ($RemoveData) {
        if (Test-Path -LiteralPath $DataDir) { Remove-Item -LiteralPath $DataDir -Recurse -Force }
        Note "$DataDir is deleted"
    } else {
        Note "kept: $DataDir (settings, access token, sessions, logs)"
    }
    if ($sessions -and -not $sessions.StartsWith($DataDir, [StringComparison]::OrdinalIgnoreCase)) {
        Note "the sessions in $sessions are yours to keep or delete"
    }
}

$code = 0
try {
    if (-not (Test-Admin)) { Start-Elevated }
    $AllowHost = @(Split-List $AllowHost)
    $FirewallProfile = @(Split-List $FirewallProfile)
    $RemoteAddress = @(Split-List $RemoteAddress)
    if ($SessionsDir) { $SessionsDir = [IO.Path]::GetFullPath($SessionsDir) }
    if ($InstallFolder) { $InstallFolder = $InstallFolder.TrimEnd("\") }
    Write-Host "Sportstrack server installer"
    if ($Uninstall) { Uninstall-Server } else { Install-Server }
} catch {
    Write-Host ""
    Write-Host "Stopped: $($_.Exception.Message)" -ForegroundColor Red
    $code = 1
}
if ($Pause) { Read-Host "Press Enter to close this window" | Out-Null }
exit $code
