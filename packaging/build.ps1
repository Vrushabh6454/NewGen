# Build NewGen.exe (PyInstaller, one-folder) and NewGen-Setup-<version>.exe (Inno Setup 6).
#
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
#
# Options:
#   -SkipInstaller   stop after the PyInstaller build + self-test
#   -SkipSelfTest    don't run "NewGen.exe --selftest" (not recommended)
#
# Windows PowerShell 5.1 compatible.

param(
    [switch]$SkipInstaller,
    [switch]$SkipSelfTest
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2

$PackagingDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $PackagingDir
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Spec = Join-Path $PackagingDir 'newgen.spec'
$Icon = Join-Path $PackagingDir 'newgen.ico'
$Iss = Join-Path $PackagingDir 'newgen.iss'
$DistDir = Join-Path $Root 'dist'
$BuildDir = Join-Path $Root 'build'
$AppDir = Join-Path $DistDir 'NewGen'
$AppExe = Join-Path $AppDir 'NewGen.exe'

function Write-Step([string]$msg) {
    Write-Host ''
    Write-Host "==> $msg" -ForegroundColor Cyan
}

# Run a native program and return its exit code. Windows PowerShell 5.1 turns a native program's
# stderr lines into error records when output is redirected; with 'Stop' that would abort the build
# on PyInstaller's ordinary INFO logging (which goes to stderr), so relax it for the call.
function Invoke-Native([string]$exe, [string[]]$arguments) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $exe @arguments 2>&1 | ForEach-Object { Write-Host $_ }
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Get-FolderSizeMB([string]$path) {
    $sum = (Get-ChildItem -LiteralPath $path -Recurse -File -Force | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $sum) { $sum = 0 }
    return [math]::Round($sum / 1MB, 1)
}

Set-Location $Root

# (a) venv Python ------------------------------------------------------------
if (-not (Test-Path $Python)) {
    throw "Virtual environment not found: $Python  (create it and 'pip install -e .' + pyinstaller first)"
}
& $Python -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller is not installed in the venv. Run: $Python -m pip install pyinstaller"
}

$Version = (& $Python -c "import re,pathlib; print(re.search(r'__version__\s*=\s*[\x22\x27]([^\x22\x27]+)', pathlib.Path(r'$Root\src\newgen\__init__.py').read_text(encoding='utf-8')).group(1))").Trim()
if (-not $Version) { throw 'Could not read __version__ from src\newgen\__init__.py' }
Write-Host "NewGen version $Version"

# (b) icon -------------------------------------------------------------------
if (-not (Test-Path $Icon)) {
    Write-Step 'Generating packaging\newgen.ico'
    $code = Invoke-Native $Python @((Join-Path $PackagingDir 'make_icon.py'))
    if ($code -ne 0) { throw 'make_icon.py failed' }
}

# (c) PyInstaller --------------------------------------------------------------
Write-Step 'Running PyInstaller (clean, one-folder)'
if (Test-Path $AppDir) { Remove-Item -LiteralPath $AppDir -Recurse -Force }
$code = Invoke-Native $Python @('-m', 'PyInstaller', '--clean', '--noconfirm', '--log-level', 'WARN',
    '--distpath', $DistDir, '--workpath', $BuildDir, $Spec)
if ($code -ne 0) { throw "PyInstaller failed (exit $code)" }
if (-not (Test-Path $AppExe)) { throw "PyInstaller finished but $AppExe is missing" }

# (d) self-test ----------------------------------------------------------------
if (-not $SkipSelfTest) {
    Write-Step 'Self-test: NewGen.exe --selftest'
    $Report = Join-Path $env:USERPROFILE '.newgen\logs\selftest.txt'
    if (Test-Path $Report) { Remove-Item -LiteralPath $Report -Force }
    # NewGen.exe is a windowed app: Start-Process -Wait is the reliable way to get its exit code.
    $proc = Start-Process -FilePath $AppExe -ArgumentList '--selftest' -WorkingDirectory $AppDir -Wait -PassThru -WindowStyle Hidden
    $code = $proc.ExitCode
    if (Test-Path $Report) {
        Get-Content -LiteralPath $Report | ForEach-Object { Write-Host $_ }
    } else {
        Write-Host "(no report written to $Report)" -ForegroundColor Yellow
    }
    if ($code -ne 0) {
        throw "Self-test failed (exit $code). See $Report"
    }
    Write-Host 'Self-test passed.' -ForegroundColor Green
}

# (e) installer ----------------------------------------------------------------
$SetupExe = Join-Path $DistDir "NewGen-Setup-$Version.exe"
if (-not $SkipInstaller) {
    Write-Step 'Building installer with Inno Setup'
    $candidates = @(
        (Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'),
        (Join-Path $env:ProgramFiles 'Inno Setup 6\ISCC.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe')
    )
    $Iscc = $null
    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c)) { $Iscc = $c; break }
    }
    if ($null -eq $Iscc) {
        $cmd = Get-Command 'ISCC.exe' -ErrorAction SilentlyContinue
        if ($null -ne $cmd) { $Iscc = $cmd.Source }
    }
    if ($null -eq $Iscc) {
        Write-Host 'Inno Setup 6 (ISCC.exe) was not found, so no installer was built.' -ForegroundColor Yellow
        Write-Host 'Install it with:  winget install --id JRSoftware.InnoSetup -e' -ForegroundColor Yellow
        Write-Host "The app folder is ready at $AppDir" -ForegroundColor Yellow
    } else {
        if (Test-Path $SetupExe) { Remove-Item -LiteralPath $SetupExe -Force }
        Write-Host "Using $Iscc"
        $code = Invoke-Native $Iscc @('/Qp', "/DAppVersion=$Version", $Iss)
        if ($code -ne 0) { throw "ISCC failed (exit $code)" }
        if (-not (Test-Path $SetupExe)) { throw "ISCC finished but $SetupExe is missing" }
    }
}

# Summary ----------------------------------------------------------------------
Write-Step 'Done'
Write-Host ("dist\NewGen folder : {0} MB  ({1})" -f (Get-FolderSizeMB $AppDir), $AppDir)
if (Test-Path $SetupExe) {
    $mb = [math]::Round((Get-Item -LiteralPath $SetupExe).Length / 1MB, 1)
    Write-Host ("Setup exe          : {0} MB  ({1})" -f $mb, $SetupExe)
}
