@echo off
REM CiMFlow Studio launcher. Run it from a terminal where Python and the requirements are installed,
REM or double-click it if that python is on your PATH.
cd /d "%~dp0"
python -m streamlit run app.py
