# Fila de experimentos (Windows). Treina e avalia cada config em sequência; retoma se interrompido.
# Uso: .\scripts\run_queue.ps1                      (fila completa, por prioridade)
#      .\scripts\run_queue.ps1 -Configs e1_rgb,e1_ela
param(
  [string[]]$Configs = @("e1_rgb", "e1_ela", "e1_rgb_ela", "e1_rgb_ela_srm", "e4_shortcut_rgb_ela", "e1_srm", "e1_rgb_srm"),
  [string]$Python = ".\.venv\Scripts\python.exe",
  [double]$MaxMinutes = 0
)
$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force runs | Out-Null
foreach ($c in $Configs) {
  $log = "runs\$c.log"
  Write-Host "=== $c ===" -ForegroundColor Cyan
  $extra = @()
  if ($MaxMinutes -gt 0) { $extra = @("--max-minutes", $MaxMinutes) }
  & $Python -m docforensics.train --config "configs\$c.yaml" @extra 2>&1 | Tee-Object -FilePath $log -Append
  if (-not (Test-Path "runs\$c\eval\summary.csv") -and (Test-Path "runs\$c\best.pt")) {
    & $Python -m docforensics.evaluate --run "runs\$c" 2>&1 | Tee-Object -FilePath $log -Append
  }
}
& $Python -m docforensics.make_tables --runs runs --out results
