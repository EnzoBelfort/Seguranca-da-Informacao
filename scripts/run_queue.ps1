# Fila de experimentos (Windows). Treina e avalia cada config em sequência; retoma se interrompido.
# Uso: .\scripts\run_queue.ps1                      (fila completa, por prioridade)
#      .\scripts\run_queue.ps1 -Configs e1_rgb,e1_ela
# Logs: runs\<config>.log
param(
  [string[]]$Configs = @("e1_rgb", "e1_ela", "e1_rgb_ela", "e1_rgb_ela_srm", "e4_shortcut_rgb_ela", "e1_srm", "e1_rgb_srm"),
  [string]$Python = ".venv\Scripts\python.exe",
  [double]$MaxMinutes = 45
)
New-Item -ItemType Directory -Force runs | Out-Null
# Impede a suspensão do Windows enquanto a fila roda (não altera o plano de energia;
# vale só enquanto este processo estiver vivo). ES_CONTINUOUS | ES_SYSTEM_REQUIRED.
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000001")
foreach ($c in $Configs) {
  $log = "runs\$c.log"
  Write-Host "=== $c  $(Get-Date -Format HH:mm) ===" -ForegroundColor Cyan
  cmd /c "$Python -m docforensics.train --config configs\$c.yaml --max-minutes $MaxMinutes >> $log 2>&1"
  if (-not (Test-Path "runs\$c\eval\summary.csv") -and (Test-Path "runs\$c\best.pt")) {
    cmd /c "$Python -m docforensics.evaluate --run runs\$c --workers 5 >> $log 2>&1"
  }
  cmd /c "$Python -m docforensics.make_tables --runs runs --out results >> runs\make_tables.log 2>&1"
}
Write-Host "=== fila concluída $(Get-Date -Format HH:mm) ===" -ForegroundColor Green
