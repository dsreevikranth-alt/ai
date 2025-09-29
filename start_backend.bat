@echo off
set GEMINI_API_KEY=AIzaSyCInp5gMGW9ylflqUWfj6-v17tfeJBXKTA
echo Starting Backend Server...
echo Gemini API Key set successfully
python -m uvicorn app:app --reload --host 0.0.0.0 --port 8000
pause
