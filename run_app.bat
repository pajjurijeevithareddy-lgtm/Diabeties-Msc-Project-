@echo off
rem Starts the diabetes self-check app. Double-click this file.
cd /d "%~dp0"
echo Installing the needed packages (first time only, this can take a few minutes)...
python -m pip install -q -r requirements.txt
echo.
echo Checking the model file for this computer...
python rebuild_model.py
echo.
echo Starting the app. Your browser will open at http://localhost:8501
echo Keep this window open while you use the app. Close it to stop the app.
echo.
python -m streamlit run app.py --server.port 8501 --server.headless false
pause
