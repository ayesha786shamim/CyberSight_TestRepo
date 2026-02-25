@echo off
cd /d "%~dp0"
echo Starting CyberSight API on http://localhost:8000
echo Open in browser: http://localhost:8000/api/documentation
echo.
python main.py
pause
