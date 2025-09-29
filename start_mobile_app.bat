@echo off
echo Starting AI Soil Analysis App for Mobile Access...
echo.
echo Your app will be accessible at:
echo Frontend: http://172.32.34.8:3000
echo Backend: http://172.32.34.8:8000
echo.
echo Share this link with others: http://172.32.34.8:3000
echo.

REM Start Backend
echo Starting Backend Server...
start "Backend Server" cmd /k "cd /d "%~dp0" && set GEMINI_API_KEY=AIzaSyCInp5gMGW9ylflqUWfj6-v17tfeJBXKTA && python app.py"

REM Wait a moment for backend to start
timeout /t 3 /nobreak >nul

REM Start Frontend
echo Starting Frontend Server...
start "Frontend Server" cmd /k "cd /d "%~dp0\frontend" && npm run dev -- --hostname 0.0.0.0 --port 3000"

echo.
echo Both servers are starting...
echo Once both are running, you can access the app from your phone at:
echo http://172.32.34.8:3000
echo.
echo Press any key to exit this window (servers will continue running)
pause >nul
