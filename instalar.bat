@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY="
for %%V in (3.13 3.12 3.11) do (
  if not defined PY py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
)
if not defined PY (
  python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo Python 3.11 ou mais novo nao foi encontrado.
  echo Instale em https://www.python.org/downloads/ e rode este arquivo de novo.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv || goto :failed
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :failed
".venv\Scripts\python.exe" -m pip install -e ".[cards]" || goto :failed
".venv\Scripts\spriteforge.exe" doctor || goto :failed
echo.
echo Pronto. Abra iniciar.bat para usar.
pause
exit /b 0

:failed
echo A instalacao falhou. A mensagem acima diz o motivo.
pause
exit /b 1
