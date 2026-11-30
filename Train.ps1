# Unattended training loop. Restarts after crashes/reboots; resumes from last.pt.
# Usage: .\Train.ps1 -Manifest data\bass\manifest.jsonl -Out runs\bass-v1
param([Parameter(Mandatory)][string]$Manifest,[Parameter(Mandatory)][string]$Out,[double]$HoursPerChunk=8,[int]$MaxChunks=1000)
for($i=0;$i -lt $MaxChunks;$i++){
    .\.venv\Scripts\python.exe -m rb3charts.training.run $Manifest $Out --hours $HoursPerChunk
    if($LASTEXITCODE -ne 0){Start-Sleep -Seconds 60}
    if(Test-Path "$Out\DONE"){break}
}
