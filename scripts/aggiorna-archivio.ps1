# Eseguito da Windows ogni 3 ore: scarica le corse mancanti e scrive il registro.
$cartella = Split-Path -Parent $PSScriptRoot
Set-Location $cartella
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force -Path logs | Out-Null
$registro = "logs\archivio-$(Get-Date -Format 'yyyy-MM').log"
& ".venv\Scripts\python.exe" -m meteo.cli update 2>&1 |
    ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $registro
exit $LASTEXITCODE
