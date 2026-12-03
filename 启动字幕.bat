@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo 首次运行：正在创建环境并安装依赖，需要几分钟……
    py -3.12 -m venv .venv || python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo 安装失败 & pause & exit /b 1)
)
start "" ".venv\Scripts\pythonw.exe" app.py
