@echo off
REM ════════════════════════════════════════════════════════════════
REM  Steam Game Recommender — ML Engine (Python Flask)
REM ════════════════════════════════════════════════════════════════
REM  Pokreće Flask API sa env varijablama iz .env fajla.
REM ════════════════════════════════════════════════════════════════

SETLOCAL

REM Učitaj .env fajl (ako postoji)
IF EXIST "%~dp0.env" (
    FOR /F "usebackq tokens=1* delims==" %%A IN ("%~dp0.env") DO (
        IF NOT "%%A"=="" (
            IF NOT "%%A:~0,1"=="#" (
                SET "%%A=%%B"
            )
        )
    )
)

echo [INFO] Starting Python ML Engine on %BASE_URL%...
cd /d "%~dp0"
python app.py

ENDLOCAL
