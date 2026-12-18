# Nirnay Speak — One-Click Local Launcher (Windows PowerShell)
# Starts FastAPI backend (backend/) with automatic port fallback (8000 -> 8001 -> 8002)
# and React + Vite frontend (frontend/) wired to that backend via VITE_BACKEND_URL.

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RootDir "backend"
$FrontendDir = Join-Path $RootDir "frontend"

function Test-PortFree {
    param([int]$Port)
    $listener = $null
    try {
        $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, $Port)
        $listener.Start()
        return $true
    } catch {
        return $false
    } finally {
        if ($listener -ne $null) {
            try { $listener.Stop() } catch {}
        }
    }
}

$CandidatePorts = @(8000, 8001, 8002)
$SelectedPort = $null

foreach ($port in $CandidatePorts) {
    if (Test-PortFree -Port $port) {
        $SelectedPort = $port
        break
    } else {
        Write-Host "Port $port is unavailable (in use or excluded by Windows); trying next..." -ForegroundColor Yellow
    }
}

if ($null -eq $SelectedPort) {
    Write-Error "Could not find a free backend port among $($CandidatePorts -join ', ')."
    exit 1
}

$BackendUrl = "http://127.0.0.1:$SelectedPort"

Write-Host ""
Write-Host "=== Launching Nirnay Speak ===" -ForegroundColor Cyan
Write-Host "Starting FastAPI backend on $BackendUrl ..." -ForegroundColor Green

$BackendCmd = "Set-Location '$BackendDir'; python -m uvicorn app.main:app --host 127.0.0.1 --port $SelectedPort --reload"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $BackendCmd | Out-Null

Write-Host "Starting React + Vite frontend on http://localhost:5173 (proxying /api -> $BackendUrl) ..." -ForegroundColor Green

$FrontendCmd = "Set-Location '$FrontendDir'; `$env:VITE_BACKEND_URL='$BackendUrl'; npm run dev"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $FrontendCmd | Out-Null

Write-Host ""
Write-Host "Nirnay Speak is starting in two terminal windows:" -ForegroundColor Cyan
Write-Host "  Frontend:         http://localhost:5173" -ForegroundColor White
Write-Host "  Backend API Docs: $BackendUrl/docs" -ForegroundColor White
Write-Host "  Health Check:     $BackendUrl/api/health" -ForegroundColor White
Write-Host ""
Write-Host "Tip: Ensure MongoDB is running locally (mongodb://127.0.0.1:27017/nidaan_speaks)" -ForegroundColor DarkGray
Write-Host "     and backend/.env contains GROQ_API_KEY and JWT_SECRET_KEY." -ForegroundColor DarkGray
