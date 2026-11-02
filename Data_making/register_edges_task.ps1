# Data_making/register_edges_task.ps1
#
# Регистрирует разовую задачу Windows: 30.10.2026 19:30 (местное время)
# запустить run_edges_scheduled.ps1 — извлечение рёбер через DeepSeek
# и загрузку результата в Neo4j.
#
# Запуск:
#   powershell -NoProfile -ExecutionPolicy Bypass -File Data_making\register_edges_task.ps1

$taskName = "DrugLLM_ExtractEdges_1930"
$scriptPath = "E:\Chausov\Drug_LLM_2.0\Data_making\run_edges_scheduled.ps1"

$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument ('-NoProfile -ExecutionPolicy Bypass -File "{0}"' -f $scriptPath)

$trigger = New-ScheduledTaskTrigger -Once -At ([datetime]"2026-10-30 19:30:00")

$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3)

Register-ScheduledTask `
    -TaskName $taskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Drug LLM: extract graph edges via DeepSeek at 19:30 and load into Neo4j" `
    -Force | Out-Null

Write-Output "--- task registered ---"
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State
Get-ScheduledTaskInfo -TaskName $taskName | Select-Object NextRunTime, LastRunTime, LastTaskResult
