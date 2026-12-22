@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\spriteforge.exe" (
  echo Rode instalar.bat primeiro.
  pause
  exit /b 1
)
".venv\Scripts\spriteforge.exe" serve --open
pause
