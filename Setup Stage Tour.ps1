$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    $found = $false
    foreach ($version in @('-3.12','-3.11')) {
        try {
            & py $version -m venv .venv
            if ($LASTEXITCODE -eq 0) { $found = $true; break }
        } catch {}
    }
    if (-not $found) { throw 'Install Python 3.12 or 3.11 with the Windows py launcher and try again.' }
}
& $python -m pip install -e . -r stage-tour\requirements-companion.txt UnityPy==1.25.4
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
if (-not (Test-Path -LiteralPath 'tools\onyx\onyx-command-line-20251011-windows-x64\onyx.exe')) {
    New-Item -ItemType Directory -Force tools | Out-Null
    Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/mtolly/onyx/releases/download/20251011/onyx-command-line-20251011-windows-x64.zip' -OutFile 'tools\onyx.zip'
    Expand-Archive -LiteralPath 'tools\onyx.zip' -DestinationPath 'tools\onyx' -Force
}
& $python -c 'import PySide6.QtWebEngineWidgets, mido, soundfile, rarfile, py7zr, rb3charts.fretformer'
if ($LASTEXITCODE -ne 0) { throw 'Installation check failed.' }
Write-Host 'Setup complete. Close Stage Tour and run 2 Install Mod.cmd.'
