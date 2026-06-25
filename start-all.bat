@echo off
REM ════════════════════════════════════════════════════════════════
REM  Steam Game Recommender — Local Development Startup
REM ════════════════════════════════════════════════════════════════
REM  Pokreće ML Engine (Python Flask) i Backend (Java Spring Boot)
REM  u dva odvojena prozora. MySQL se očekuje da već radi.
REM ════════════════════════════════════════════════════════════════

SETLOCAL ENABLEDELAYEDEXPANSION
set JAVA_TOOL_OPTIONS=-Dfile.encoding=UTF-8

set ROOT_DIR=%~dp0
set ML_DIR=%ROOT_DIR%ml-engine
set BACKEND_DIR=%ROOT_DIR%backend

echo.
echo ╔═══════════════════════════════════════════════════════════╗
echo ║     Steam Game Recommender — Starting Services...       ║
echo ╚═══════════════════════════════════════════════════════════╝
echo.

REM ── Prerequisites check ──────────────────────────────────────
where python >nul 2>&1
if !ERRORLEVEL! neq 0 (
    echo [ERROR] Python not found in PATH. Install Python 3.11+.
    exit /b 1
)

REM ── Auto-create .env from .env.example if missing ───────────
if not exist "%ML_DIR%\.env" (
    if exist "%ML_DIR%\.env.example" (
        copy "%ML_DIR%\.env.example" "%ML_DIR%\.env" >nul
        echo [INFO] Created ml-engine\.env from .env.example
    )
)

if not exist "%BACKEND_DIR%\.env" (
    if exist "%BACKEND_DIR%\.env.example" (
        copy "%BACKEND_DIR%\.env.example" "%BACKEND_DIR%\.env" >nul
        echo [INFO] Created backend\.env from .env.example
    )
)

REM ── Load .env files ──────────────────────────────────────────
REM NOTE: This for-loop only works for simple KEY=VALUE lines
REM       (no quotes, no spaces around =, no inline comments).
REM       FINDSTR preskače komentare (#) i prazne linije.
if exist "%ML_DIR%\.env" (
    for /F "usebackq tokens=1* delims==" %%A in (`FINDSTR /R /V "^[# ]" "%ML_DIR%\.env"`) do (
        if not "%%A"=="" set "%%A=%%B"
    )
)

if exist "%BACKEND_DIR%\.env" (
    for /F "usebackq tokens=1* delims==" %%A in (`FINDSTR /R /V "^[# ]" "%BACKEND_DIR%\.env"`) do (
        if not "%%A"=="" set "%%A=%%B"
    )
)

REM ── Validate required variables ─────────────────────────────
if "%STEAM_API_KEY%"=="your_steam_api_key_here" (
    echo [WARN] STEAM_API_KEY not configured in ml-engine\.env
)
if "%STEAM_API_KEY%"=="" (
    echo [WARN] STEAM_API_KEY is empty — Steam features will not work
)

REM ── 1. Start ML Engine (Python Flask) ───────────────────────
echo [1/2] Starting Python ML Engine...
start "ML-Engine" cmd /c "title Steam ML Engine && cd /d "%ML_DIR%" && python app.py"

REM Wait for ML Engine to start
echo [INFO] Waiting for ML Engine (port 5000)...
:wait_ml
timeout /t 2 /nobreak >nul
netstat -an 2>nul | find ":5000 " >nul
if !ERRORLEVEL! neq 0 (
    set /a tries+=1
    if !tries! lss 20 goto wait_ml
    echo [WARN] ML Engine not detected on port 5000 — continuing anyway...
)

REM ── 2. Start Java Backend ────────────────────────────────────
echo [2/2] Starting Java Spring Boot Backend...
start "Backend" cmd /c "title Steam Backend && cd /d "%BACKEND_DIR%" && set JAVA_TOOL_OPTIONS=-Dfile.encoding=UTF-8 && .\mvnw.cmd spring-boot:run"

echo.
echo ╔═══════════════════════════════════════════════════════════╗
echo ║   Services starting in separate windows:                ║
echo ║   ML Engine : http://localhost:5000                      ║
echo ║   Backend   : http://localhost:8080                      ║
echo ╚═══════════════════════════════════════════════════════════╝
echo.

ENDLOCAL
