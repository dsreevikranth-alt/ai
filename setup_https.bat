@echo off
echo Setting up HTTPS for Safari mobile camera access...
echo.

echo Step 1: Install mkcert (if not already installed)
echo Please run: winget install FiloSottile.mkcert
echo Or download from: https://github.com/FiloSottile/mkcert/releases
echo.

echo Step 2: Create local CA
echo mkcert -install
echo.

echo Step 3: Generate certificates
echo mkcert localhost 172.32.34.8
echo.

echo Step 4: Update start_mobile_app.bat to use HTTPS
echo The app will then be accessible at: https://172.32.34.8:3000
echo.

pause
