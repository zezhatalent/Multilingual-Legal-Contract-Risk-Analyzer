@echo off
setlocal

cd /d "%~dp0"
echo ===================================================
echo  Multilingual Legal Contract Risk Analyzer
choose echo Project 10 - Environment Setup
echo ===================================================
echo.

if not exist venv (
    echo [1/3] Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo.
        echo Failed to create the virtual environment.
        echo Make sure Python 3.12 is installed and added to PATH.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Virtual environment already exists.
)

call venv\Scripts\activate.bat

echo.
echo [2/3] Installing dependencies (this can take several minutes)...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Dependency installation failed. Check your internet connection.
    pause
    exit /b 1
)

echo.
echo [3/3] Preparing the real dataset...
call venv\Scripts\activate.bat
python -c "import numpy, pandas, sklearn, torch, fastapi, uvicorn, pydantic, pydantic-settings, streamlit, matplotlib, networkx, docx, cryptography, requests, scipy, joblib, PIL; print('All required packages verified')"

echo.
echo ===================================================
echo  Setup complete! Launch the app with start.bat
echo ===================================================
pause

echo Starting backend...
call venv\Scripts\activate.bat
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000 > backend.log 2>&1
pause

echo Stopping backend...
call venv\Scripts\activate.bat
python -c "from server.app import app; import uvicorn; import signal; import sys; import time;" 2>nul
