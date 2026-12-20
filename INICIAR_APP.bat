@echo off
setlocal
cd /d "%~dp0"
title ACA 1 - Retencion a 90 dias
if exist ".venv\Scripts\python.exe" goto instalar
py -3.12 -V >nul 2>&1
if errorlevel 1 goto sinpy
py -3.12 -m venv .venv
if errorlevel 1 goto problema
goto instalar
:sinpy
python -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
if errorlevel 1 goto faltapython
python -m venv .venv
if errorlevel 1 goto problema
:instalar
if exist ".venv\aca_requisitos.txt" (
  fc /b "requirements.txt" ".venv\aca_requisitos.txt" >nul 2>&1
  if not errorlevel 1 goto iniciar
)
echo Preparando las dependencias de Python. La primera instalacion necesita Internet.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto problema
copy /y "requirements.txt" ".venv\aca_requisitos.txt" >nul
:iniciar
echo Para cerrar la aplicacion, presiona Ctrl+C en esta ventana.
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.headless false
if errorlevel 1 goto problema
exit /b 0
:faltapython
echo Se requiere Python 3.12 de 64 bits. Consulta README.md.
pause
exit /b 1
:problema
echo No se pudo completar el inicio. Revisa el error anterior y consulta README.md.
pause
exit /b 1
