@echo off
setlocal
cd /d "%~dp0server"

if not exist ".venv\Scripts\python.exe" (
    echo [XATO] server\.venv topilmadi. Avval virtual muhitni yarating.
    pause
    exit /b 1
)

echo AI Dubbing serveri ishga tushirilmoqda...
start "AI Dubbing Backend" /min cmd /c ".\.venv\Scripts\python.exe main.py"

:: Server tayyor bo'lishini kutish
set /a tries=0
:wait_loop
timeout /t 1 /nobreak >nul
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if %errorlevel%==0 goto open_app
set /a tries+=1
if %tries% lss 20 goto wait_loop

:open_app
:: Alohida ilova oynasida (Edge --app) ochish, bo'lmasa standart brauzerda
where msedge >nul 2>&1
if %errorlevel%==0 (
    start "" msedge --app=http://127.0.0.1:8000
) else (
    start "" http://127.0.0.1:8000
)
endlocal
