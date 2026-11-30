# Scheduled open-license collection (Task Scheduler friendly). Ledger prevents repeats.
# Usage: .\Farm.ps1 -Folder data\open-audio -ClientId <jamendo id>
param([Parameter(Mandatory)][string]$Folder,[Parameter(Mandatory)][string]$ClientId,[int]$Limit=50)
.\.venv\Scripts\python.exe -m rb3charts.training.farm jamendo $Folder --client-id $ClientId --limit $Limit
