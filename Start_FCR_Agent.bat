@echo off
setlocal
cd /d "%~dp0src\fcr_agent"

echo ========================================
echo   FCR-DecisionLLM Agent
echo ========================================
echo.

if exist "__pycache__" (
    rmdir /s /q "__pycache__"
)
if exist ".streamlit_runtime" (
    rmdir /s /q ".streamlit_runtime"
)

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8501" ^| findstr "LISTENING"') do (
    echo Closing existing process on port 8501 (PID: %%a^) ...
    taskkill /f /pid %%a >nul 2^>^&1
)

python --version >nul 2>&1
if errorlevel 1 (
    echo Python was not found on this computer.
    echo Please install Python 3.10 or later, then run this launcher again.
    echo.
    pause
    exit /b 1
)

echo Checking required Python packages...
python -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo Streamlit is not installed in the current Python environment.
    echo Installing required packages from requirements.txt...
    echo.
    cd /d "%~dp0"
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Automatic dependency installation failed.
        echo Please run the following command manually in this folder:
        echo   python -m pip install -r requirements.txt
        echo.
        pause
        exit /b 1
    )
    echo.
    echo Required packages were installed successfully.
    echo.
    cd /d "%~dp0src\fcr_agent"
)

echo Launching FCR-DecisionLLM on http://localhost:8501/
echo Please wait while the local web service starts...
echo.
streamlit run app.py --server.headless true
echo.
echo FCR-DecisionLLM has stopped or exited.
pause
