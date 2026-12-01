<#
  Install the built MSI quietly, use the program, add the background service, and remove everything again.
  Run in CI on Windows (as administrator) after build_msi.py:  pwsh packaging/windows/smoke-test.ps1
  Every step must succeed; the installer's logs (install.log, service.log, uninstall.log) stay for a failed run.
#>
$ErrorActionPreference = "Stop"
$msi = (Get-ChildItem -Path dist -Filter "Sportstrack-*-x64.msi" | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
if (-not $msi) { throw "no dist\Sportstrack-*-x64.msi: run build_msi.py first" }
$root = Join-Path $env:ProgramFiles "Sportstrack"
$cmd = Join-Path $root "bin\sportstrack.cmd"
$python = Join-Path $root "python\python.exe"

function Invoke-Msi([string] $arguments, [string] $log) {
    Write-Host "msiexec $arguments"
    $p = Start-Process -FilePath msiexec.exe -ArgumentList "$arguments /qn /norestart /l*v `"$log`"" -Wait -PassThru
    if ($p.ExitCode -ne 0) {
        Get-Content $log -Tail 80
        throw "msiexec $arguments ended with $($p.ExitCode)"
    }
}
function Assert-Ok([string] $what) {
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
    Write-Host "ok: $what"
}
function Get-MachinePath { [Environment]::GetEnvironmentVariable("Path", "Machine") }

# 1. the default features: the program, the Start menu, the command on the PATH
Invoke-Msi "/i `"$msi`"" "install.log"
if (-not (Test-Path $python)) { throw "the program is not in $root" }
if ((Get-MachinePath) -notlike "*Sportstrack\bin*") { throw "the command is not on the PATH" }
$menu = Join-Path $env:ProgramData "Microsoft\Windows\Start Menu\Programs\Sportstrack\Sportstrack.lnk"
if (-not (Test-Path $menu)) { throw "no Start menu shortcut ($menu)" }

# 2. the program works: its packages, a model on the CPU, the readiness check, a tracking run
& $cmd --version; Assert-Ok "sportstrack --version"
& $python -I -X utf8 -c "import torch, cv2, numpy, scipy, ultralytics, lap, sportstrack; print('torch', torch.__version__, '| OpenCV', cv2.__version__, '| Ultralytics', ultralytics.__version__)"
Assert-Ok "the bundled packages import"
$model = Join-Path $root "models\yolov8s.pt"
& $python -I -X utf8 -c "import sys, numpy; from ultralytics import YOLO; r = YOLO(sys.argv[1])(numpy.zeros((640, 640, 3), numpy.uint8), verbose=False); print('inference ok:', len(r), 'result')" $model
Assert-Ok "a detection model runs on the CPU"
& $cmd doctor; Assert-Ok "sportstrack doctor"
& $cmd models list; Assert-Ok "sportstrack models list"
$temp = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { $env:TEMP }
$demo = Join-Path $temp "sportstrack-demo"
& $cmd demo --frames 40 --out $demo; Assert-Ok "sportstrack demo"
if (-not (Get-ChildItem -Path $demo -Recurse -File | Select-Object -First 1)) { throw "the demo wrote nothing" }

# 3. the background service, added to the installation afterwards (a maintenance install)
Invoke-Msi "/i `"$msi`" ADDLOCAL=Service" "service.log"
$service = Get-Service -Name Sportstrack
if ($service.Status -ne "Running") { throw "the service is $($service.Status)" }
$settings = Join-Path $env:ProgramData "Sportstrack\sportstrack.env"
& $cmd health --wait 180 --ready --env-file $settings
if ($LASTEXITCODE -ne 0) {
    Get-Content (Join-Path $env:ProgramData "Sportstrack\logs\sportstrack.log") -Tail 60 -ErrorAction SilentlyContinue
    throw "the service does not answer (exit code $LASTEXITCODE)"
}
Write-Host "ok: the service answers and is ready"
& $cmd service status; Assert-Ok "sportstrack service status"
Restart-Service -Name Sportstrack
& $cmd health --wait 180 --env-file $settings; Assert-Ok "the service answers after a restart"

# 4. removed: the program, the service and the PATH entry go; the service's data stays
Invoke-Msi "/x `"$msi`"" "uninstall.log"
if (Test-Path $python) { throw "the program is still in $root" }
if (Get-Service -Name Sportstrack -ErrorAction SilentlyContinue) { throw "the service is still installed" }
if ((Get-MachinePath) -like "*Sportstrack\bin*") { throw "the PATH still names the command" }
if (-not (Test-Path $settings)) { throw "the service's settings were removed with the program" }
Write-Host "installed, used and removed cleanly"
