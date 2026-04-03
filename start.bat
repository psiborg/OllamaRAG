@echo off
setlocal

set PORT=8020
set URL=http://localhost:%PORT%

echo.
echo  Ollama RAG
echo  Starting server on %URL%
echo.

:: Start the server in a new window so this window can open the browser
start "Ollama RAG Server" cmd /k "cd /d %~dp0 && python server.py --port %PORT%"

:: Wait a moment for the server to start accepting connections
timeout /t 5 /nobreak >nul

:: Open the browser
start "" "%URL%"

endlocal
