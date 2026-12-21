param([Parameter(Mandatory=$true)][ValidateSet('P','F')][string]$Protocol)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
$run = Join-Path $root "runs/g18_team/$Protocol"
$null = New-Item -ItemType Directory -Path $run -Force
$gate = [IO.File]::Open((Join-Path $run 'launcher.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $launch = Join-Path $run 'launcher.json'
    if (Test-Path -LiteralPath $launch) {
        $old = Get-Content -LiteralPath $launch -Raw | ConvertFrom-Json
        $active = Get-Process -Id $old.pid -ErrorAction SilentlyContinue
        if ($active -and $active.StartTime.ToUniversalTime().Ticks.ToString() -eq $old.start_ticks) {
            Get-Content -LiteralPath $launch
            return
        }
    }
    if (Test-Path -LiteralPath (Join-Path $run 'COMPLETED.json')) { return }
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmssfff'
    $stdout = Join-Path $run "team.$stamp.log"
    $stderr = Join-Path $run "team.$stamp.errors.log"
    $argsList = @('-X','utf8','-B','-u','-m','src.plantseg.g18_team','--protocol',$Protocol,'--mode','train')
    $worker = Start-Process -FilePath $python -ArgumentList $argsList -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    @{pid=$worker.Id; start_ticks=$worker.StartTime.ToUniversalTime().Ticks.ToString(); stdout=$stdout;
      stderr=$stderr; status=(Join-Path $run 'status.json')} |
        ConvertTo-Json | Set-Content -LiteralPath "$launch.tmp" -Encoding UTF8
    Move-Item -LiteralPath "$launch.tmp" -Destination $launch -Force
    Get-Content -LiteralPath $launch
} finally {
    $gate.Dispose()
}
