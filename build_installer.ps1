param(
    [switch]$SkipExeBuild
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not $SkipExeBuild -or -not (Test-Path ".\dist\alternatives\alternatives.exe")) {
    & powershell -ExecutionPolicy Bypass -File "$PSScriptRoot\build_exe.ps1"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$isccCandidates = @(
    (Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { $_ -and (Test-Path $_) }

$iscc = $isccCandidates | Select-Object -First 1
if (-not $iscc) {
    Write-Host "Inno Setup 6 (ISCC.exe) tidak ditemukan di PC ini." -ForegroundColor Yellow
    Write-Host "Install terlebih dahulu lewat terminal:" -ForegroundColor Cyan
    Write-Host "  winget install JRSoftware.InnoSetup"
    Write-Host "Atau download dari: https://jrsoftware.org/isdl.php"
    Write-Host "Lalu jalankan ulang: .\build_installer.ps1 -SkipExeBuild"
    exit 1
}

New-Item -ItemType Directory -Force -Path "$PSScriptRoot\installer_out" | Out-Null
& $iscc "$PSScriptRoot\installer\alternatives.iss"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Installer selesai: $PSScriptRoot\installer_out\alternatives-setup.exe"
