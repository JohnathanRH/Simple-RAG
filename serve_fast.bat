@echo off

set LLAMA_SERVER=%USERPROFILE%\.lmstudio\extensions\backends\llama.cpp-win-x86_64-avx2-2.87.0\llama-server.exe
set MODEL=%USERPROFILE%\.lmstudio\models\lmstudio-community\Qwen3.5-2B-GGUF\Qwen3.5-2B-Q4_K_M.gguf

"%LLAMA_SERVER%" --model "%MODEL%" --host 127.0.0.1 --port 1235 --threads 4 --ctx-size 4096 --parallel 1 --n-gpu-layers 0
