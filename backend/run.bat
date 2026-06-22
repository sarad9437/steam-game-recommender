@echo off
REM ════════════════════════════════════════════════════════════════
REM  Steam Game Recommender — Backend (Java Spring Boot)
REM ════════════════════════════════════════════════════════════════
REM  Pokreće Spring Boot aplikaciju sa env varijablama iz .env fajla.
REM  Prvo se uvjeriti da je .env kreiran (kopirano iz .env.example).
REM ════════════════════════════════════════════════════════════════

SETLOCAL

REM Učitaj .env fajl (ako postoji) - setuje varijable u proces env
REM Koristi FINDSTR da preskoči komentare (#) i prazne linije
IF EXIST "%~dp0.env" (
    FOR /F "usebackq tokens=1* delims==" %%A IN (`FINDSTR /R /V "^[# ]" "%~dp0.env"`) DO (
        IF NOT "%%A"=="" (
            SET "%%A=%%B"
        )
    )
)

echo [INFO] Starting Spring Boot backend...
echo [INFO] ML Engine URL: %ML_ENGINE_URL%
echo [INFO] Server Port: %SERVER_PORT%
if not "%GOOGLE_CLIENT_ID%"=="" (
    echo [INFO] Google OAuth: ENABLED
) else (
    echo [WARN] Google OAuth: DISABLED ^(GOOGLE_CLIENT_ID not set^)
)

mvnw.cmd spring-boot:run -f "%~dp0pom.xml"

ENDLOCAL
