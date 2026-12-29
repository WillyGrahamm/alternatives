$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (Test-Path ".\dist\Alternatives") { Remove-Item -Recurse -Force ".\dist\Alternatives" }
if (Test-Path ".\build_c") { Remove-Item -Recurse -Force ".\build_c" }
python .\build_c_stage.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m PyInstaller --noconfirm --clean --distpath "$PSScriptRoot\dist" --workpath "$PSScriptRoot\build" "$PSScriptRoot\build_c\alternatives.spec"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if (Test-Path ".\build_c") { Remove-Item -Recurse -Force ".\build_c" }
$exePath = "$PSScriptRoot\dist\alternatives\alternatives.exe"
python -c "import ctypes; s = ctypes.windll.shell32; s.SHChangeNotify(0x00002000, 0x0005, r'$exePath', 0); s.SHChangeNotify(0x08000000, 0x0000, 0, 0)"
if (Get-Command ie4uinit.exe -ErrorAction SilentlyContinue) { & ie4uinit.exe -show | Out-Null }
Write-Host "Build selesai: $exePath"
