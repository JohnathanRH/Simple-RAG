@echo off
REM Starts the RAG chat with the project virtual environment.
REM Any arguments are passed straight through, e.g. run.bat --corpus data/shinchan.txt

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py %*
) else (
    echo No virtual environment found in .venv - see the README for setup.
    python main.py %*
)
