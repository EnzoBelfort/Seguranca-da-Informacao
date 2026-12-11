# Etapa final: v2 com SRM, recálculo do limiar de imagem dos runs antigos, análise da foto e tabelas.
# Toda saída vai para arquivos (nada depende do terminal que lançou o script).
$Python = ".venv\Scripts\python.exe"
Add-Type -Namespace Win32 -Name Power2 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power2]::SetThreadExecutionState([uint32]"0x80000001")
"inicio $(Get-Date -Format HH:mm)" | Out-File -Append runs\finish.log
& .\scripts\run_queue.ps1 -Configs v2_srm, v2_rgb_ela_srm *>> runs\finish.log
"rethreshold $(Get-Date -Format HH:mm)" | Out-File -Append runs\finish.log
cmd /c "$Python -m docforensics.rethreshold --runs runs --only e1_rgb_ela_srm,e1_rgb_srm,e1_srm,e4_shortcut_rgb_ela,v2_ela,v2_rgb,v2_rgb_ela > runs\rethreshold.log 2>&1"
"photo_fp $(Get-Date -Format HH:mm)" | Out-File -Append runs\finish.log
cmd /c "$Python -m docforensics.photo_fp --runs runs >> runs\photo_fp.log 2>&1"
cmd /c "$Python -m docforensics.make_tables --runs runs --out results >> runs\make_tables.log 2>&1"
"fim $(Get-Date -Format HH:mm)" | Out-File -Append runs\finish.log
