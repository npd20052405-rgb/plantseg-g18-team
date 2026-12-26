param([ValidateSet('Menu','DryRun','Start','Published','FairSOTA','Assemble','Collect','Status','Pack')][string]$Action='Menu',
      [ValidateSet('P','F')][string]$Role='P',
      [ValidateSet('S06','S04','S03','F01_EoMT','F02_SAM2_UNeXT','F03_FocalTransNet','F04_MK_UNet','F05_UGA_UNet','F06_Hyperbolic_UNet')][string]$Model='F01_EoMT',
      [string]$CheckPython)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$python = Join-Path $root '.venv/Scripts/python.exe'

function Check-Exit {
    if ($LASTEXITCODE -ne 0) { throw "Lệnh thất bại (mã $LASTEXITCODE). Xem thông báo phía trên." }
}

function Initialize-Team {
    if ($Action -eq 'DryRun' -and $CheckPython) {
        $script:python = (Resolve-Path -LiteralPath $CheckPython).Path
        return
    }
    if (-not (Test-Path -LiteralPath $python)) {
        py -3.11 -m venv .venv
        Check-Exit
    }
    $ready = Join-Path $root '.venv/team-platform-installed'
    if (-not (Test-Path -LiteralPath $ready)) {
        & $python -m pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118
        Check-Exit
        & $python -m pip install -r requirements.txt -r team-requirements.txt
        Check-Exit
        Set-Content -LiteralPath $ready -Value 'team-platform-v1' -Encoding ASCII
    }
}

function Start-Independent([string]$Name, [string[]]$Arguments) {
    $folder = Join-Path $root "runs/team_platform/launchers/$Name"
    $null = New-Item -ItemType Directory -Path $folder -Force
    $gate = [IO.File]::Open((Join-Path $folder 'launch.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    try {
        $record = Join-Path $folder 'launcher.json'
        if (Test-Path -LiteralPath $record) {
            $old = Get-Content -LiteralPath $record -Raw | ConvertFrom-Json
            $active = Get-Process -Id $old.pid -ErrorAction SilentlyContinue
            if ($active -and $active.StartTime.ToUniversalTime().Ticks.ToString() -eq $old.start_ticks) {
                Get-Content -LiteralPath $record
                return
            }
        }
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmssfff'
        $stdout = Join-Path $folder "$stamp.stdout.log"
        $stderr = Join-Path $folder "$stamp.stderr.log"
        $process = Start-Process -FilePath $python -WorkingDirectory $root -ArgumentList $Arguments -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        @{pid=$process.Id;start_ticks=$process.StartTime.ToUniversalTime().Ticks.ToString();stdout=$stdout;stderr=$stderr} |
            ConvertTo-Json | Set-Content -LiteralPath "$record.tmp" -Encoding UTF8
        Move-Item -LiteralPath "$record.tmp" -Destination $record -Force
        Get-Content -LiteralPath $record
    } finally { $gate.Dispose() }
}

function Test-Nvidia {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    Check-Exit
    $disk = Get-Item -LiteralPath $root
    if ($disk.PSDrive.Free -lt 12GB) { throw 'Cần ít nhất 12 GiB còn trống để chuẩn bị lượt huấn luyện.' }
}
function Start-Local([string]$memberRole) {
    if (-not (Test-Path -LiteralPath (Join-Path $root '.git'))) { throw 'Can Git clone (khong dung ZIP) de luu commit trong receipt. Xem docs/01_QUICK_START.md.' }
    Test-Nvidia
    Initialize-Team
    & (Join-Path $PSScriptRoot 'fetch_g18_team_assets.ps1')
    if ($memberRole -eq 'P') {
        Start-Independent 'fair-sota-P' @('-X','utf8','-B','-u','-m','src.plantseg.team_toan_queue')
        return
    }
    Start-Independent 'fair-sota-F' @('-X','utf8','-B','-u','-m','src.plantseg.team_thinh_queue')
}

switch ($Action) {
    'DryRun' { Initialize-Team; & $python -X utf8 -B -m src.plantseg.team_platform dry-run; Check-Exit }
    'Start' { Start-Local $Role }
    'Published' {
        Test-Nvidia
        Initialize-Team
        if ($Model -eq 'S04') { & $python -m pip install -r team-hyperbolic-requirements.txt; Check-Exit }
        & (Join-Path $PSScriptRoot 'fetch_g18_team_assets.ps1')
        Start-Independent $Model @('-X','utf8','-B','-u','-m','src.plantseg.team_published',$Model,'--role',$Role)
    }
    'FairSOTA' {
        Test-Nvidia
        Initialize-Team
        if ($Model -eq 'F06_Hyperbolic_UNet') { & $python -m pip install -r team-hyperbolic-requirements.txt; Check-Exit }
        & (Join-Path $PSScriptRoot 'fetch_g18_team_assets.ps1')
        Start-Independent $Model @('-X','utf8','-B','-u','-m','src.plantseg.team_fair_sota',$Model,'--role',$Role)
    }
    'Assemble' {
        Test-Nvidia
        Initialize-Team
        & (Join-Path $PSScriptRoot 'fetch_g18_team_assets.ps1')
        Start-Independent 'assemble' @('-X','utf8','-B','-u','-m','src.plantseg.team_platform','assemble')
    }
    'Collect' { Initialize-Team; & $python -X utf8 -B -m src.plantseg.team_platform collect; Check-Exit }
    'Status' { Initialize-Team; & $python -X utf8 -B -m src.plantseg.team_platform status; Check-Exit }
    'Pack' { Initialize-Team; & $python -X utf8 -B -m src.plantseg.team_platform pack --role $Role; Check-Exit }
    'Menu' {
        do {
            Write-Host "`nPLANTSEG TEAM EXPERIMENT PLATFORM"
            Write-Host '1. Nguyễn Viết Trường Toàn — 3 SOTA 2025 (F01_EoMT, F02_SAM2_UNeXT, F03_FocalTransNet)'
            Write-Host '2. Võ Bạch Kim Thịnh — 3 SOTA 2025-2026 (F04_MK_UNet, F05_UGA_UNet, F06_Hyperbolic_UNet)'
            Write-Host '3. Kiểm tra môi trường (CPU)'
            Write-Host '4. Xem tiến độ'
            Write-Host '5. Tiếp tục huấn luyện'
            Write-Host '6. Kiểm tra và đóng gói kết quả'
            Write-Host '7. Hướng dẫn bàn giao Google Drive'
            Write-Host '0. Thoát'
            $choice = Read-Host 'Chọn'
            try {
                switch ($choice) {
                    '1' { Start-Local 'P' }
                    '2' { Start-Local 'F' }
                    '3' { Test-Nvidia; Initialize-Team; & $python -X utf8 -B -m src.plantseg.team_platform dry-run; Check-Exit }
                    '4' { Initialize-Team; & $python -X utf8 -B -m src.plantseg.team_platform status; Check-Exit }
                    '5' {
                        switch (Read-Host 'Nhập 1 (Toàn) hoặc 2 (Thịnh)') {
                            '1' { Start-Local 'P' }
                            '2' { Start-Local 'F' }
                            default { Write-Host 'Chỉ nhập 1 hoặc 2.' }
                        }
                    }
                    '6' {
                        Initialize-Team
                        & $python -X utf8 -B -m src.plantseg.team_platform pack --role P
                        Check-Exit
                        & $python -X utf8 -B -m src.plantseg.team_platform pack --role F
                        Check-Exit
                    }
                    '7' { Get-Content -Encoding UTF8 -LiteralPath 'docs/04_HUONG_DAN_BAN_GIAO.md' }
                }
            } catch { Write-Warning $_.Exception.Message }
        } until ($choice -eq '0')
    }
}
