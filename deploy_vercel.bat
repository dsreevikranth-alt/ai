@echo off
echo Deploying Frontend to Vercel...
echo.

REM Install Vercel CLI
echo Installing Vercel CLI...
npm install -g vercel

REM Navigate to frontend directory
cd frontend

REM Deploy to Vercel
echo Deploying to Vercel...
vercel --prod

echo.
echo Frontend deployed to Vercel!
echo Your app is now accessible from anywhere!
echo.
pause
