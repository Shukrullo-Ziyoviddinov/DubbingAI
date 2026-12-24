$ErrorActionPreference = 'SilentlyContinue'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$serverDir = Join-Path $root 'server'
$pythonExe = Join-Path $serverDir '.venv\Scripts\python.exe'
$url = 'http://127.0.0.1:8000/'
$healthUrl = 'http://127.0.0.1:8000/api/health'

function Test-ServerReady {
    try {
        $resp = Invoke-WebRequest -Uri $healthUrl -TimeoutSec 2 -UseBasicParsing
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

if (-not (Test-ServerReady)) {
    Start-Process -FilePath $pythonExe -ArgumentList 'main.py' -WorkingDirectory $serverDir -WindowStyle Minimized
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 500
        if (Test-ServerReady) { break }
    }
}

Start-Process $url
