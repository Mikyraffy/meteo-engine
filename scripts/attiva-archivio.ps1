# Registra in Windows l'aggiornamento dell'archivio ogni 3 ore (Q6). Da lanciare una volta.
# Se il PC era spento, Windows recupera l'avvio perso poco dopo l'accensione.
# Per toglierlo: Unregister-ScheduledTask -TaskName "Meteo archivio quotidiano"
$ErrorActionPreference = "Stop"
$script = Join-Path $PSScriptRoot "aggiorna-archivio.ps1"
$azione = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`""
$quando = New-ScheduledTaskTrigger -Once -At (Get-Date).Date -RepetitionInterval (New-TimeSpan -Hours 3)
$opzioni = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName "Meteo archivio quotidiano" -Action $azione -Trigger $quando `
    -Settings $opzioni -Description "Scarica le nuove corse dei modelli meteo" -Force | Out-Null
Get-ScheduledTaskInfo -TaskName "Meteo archivio quotidiano" | Select-Object TaskName, NextRunTime
