@echo off
echo Deploying Backend to Railway...
echo.

REM Install Railway CLI
echo Installing Railway CLI...
npm install -g @railway/cli

REM Login to Railway
echo Logging into Railway...
railway login

REM Deploy to Railway
echo Deploying to Railway...
railway up

echo.
echo Backend deployed to Railway!
echo Copy the URL and update frontend/src/lib/api.ts
echo.
pause
