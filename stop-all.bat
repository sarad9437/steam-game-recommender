@echo off
REM ════════════════════════════════════════════════════════════════
REM  Steam Game Recommender — Stop All Services
REM ════════════════════════════════════════════════════════════════

echo Stopping all services...
taskkill /FI "WINDOWTITLE eq Steam ML Engine" /F 2>nul
taskkill /FI "WINDOWTITLE eq Steam Backend" /F 2>nul
echo Done.
