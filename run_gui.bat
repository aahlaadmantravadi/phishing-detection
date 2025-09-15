@echo off
echo =================================================================
echo              Phishing Website Detector - GUI Version
echo =================================================================
echo.
echo This will start the Web GUI for the Phishing Website Detector.
echo A browser window will open automatically when the server starts.
echo.
echo If this is your first time running:
echo  1. Make sure you've run 'python setup.py' to install dependencies
echo  2. Allow a few seconds for the browser to open
echo  3. If the browser doesn't open, go to: http://localhost:9696
echo.
echo When you're finished, close this window or press Ctrl+C to stop.
echo =================================================================
echo.
echo Starting server...

REM Try to use python command if available
python --version >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    python app_gui.py
    goto :end
)

REM Try with python3 if python command not found
python3 --version >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    python3 app_gui.py
    goto :end
)

REM Try with py command if both python and python3 not found
py --version >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    py app_gui.py
    goto :end
)

echo ERROR: Python not found. Please install Python and try again.
pause

:end
