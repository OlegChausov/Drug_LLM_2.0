# Data_making/run_edges_scheduled.ps1
#
# Запускается Планировщиком задач Windows в 19:30 по местному времени (Минск).
# Последовательность:
#   1. extract_edges.py --workers 6   → Data_making/edges.json
#   2. load_graph.py --edges-only     → Neo4j
#
# Пишет:
#   edge_schedule.log   — старт/финиш и коды возврата
#   edge_run.out.log    — stdout извлечения
#   edge_run.err.log    — stderr извлечения
#   graph_load.out.log  — stdout загрузки
#   graph_load.err.log  — stderr загрузки

$ErrorActionPreference = "Continue"

$root = "E:\Chausov\Drug_LLM_2.0"
Set-Location $root

$log = Join-Path $root "edge_schedule.log"
$py = Join-Path $root ".venv\Scripts\python.exe"

function Write-Log([string]$message) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $message
    Add-Content -Path $log -Value $line -Encoding UTF8
}

Write-Log "START extraction"

$extract = Join-Path $root "Data_making\extract_edges.py"
$p1 = Start-Process -FilePath $py `
    -ArgumentList @($extract, "--workers", "6") `
    -WorkingDirectory $root `
    -RedirectStandardOutput (Join-Path $root "edge_run.out.log") `
    -RedirectStandardError (Join-Path $root "edge_run.err.log") `
    -NoNewWindow -Wait -PassThru

Write-Log ("extraction exit=" + $p1.ExitCode)

if ($p1.ExitCode -eq 0) {
    Write-Log "START loading edges into Neo4j"

    $load = Join-Path $root "Data_making\load_graph.py"
    $p2 = Start-Process -FilePath $py `
        -ArgumentList @($load, "--edges-only") `
        -WorkingDirectory $root `
        -RedirectStandardOutput (Join-Path $root "graph_load.out.log") `
        -RedirectStandardError (Join-Path $root "graph_load.err.log") `
        -NoNewWindow -Wait -PassThru

    Write-Log ("load exit=" + $p2.ExitCode)
}
else {
    Write-Log "loading skipped because extraction failed"
}
