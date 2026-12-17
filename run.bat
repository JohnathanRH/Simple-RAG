@echo off

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py %*
) else (
    echo No virtual environment found in .venv - see the README for setup.
    python main.py %*
)
