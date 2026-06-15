@echo off
setlocal

cd /d "%~dp0"

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  echo Python venv not found: "%PYTHON_EXE%"
  exit /b 1
)

set "DATA_PATH=%~dp0data\raw\data.csv"
if not exist "%DATA_PATH%" (
  echo Dataset not found: "%DATA_PATH%"
  exit /b 1
)

"%PYTHON_EXE%" train_fl_gru.py ^
  --data "%DATA_PATH%" ^
  --target pulse_pressure ^
  --seq-len 12 ^
  --clients 8 ^
  --rounds 10 ^
  --local-epochs 1 ^
  --batch-size 128 ^
  --lr 0.001 ^
  --hidden-size 32 ^
  --num-layers 1 ^
  --threshold-rmse 2.0 ^
  --epsilon 0.0 ^
  --sensitivity 1.0 ^
  --save-model models\fl_gru.pt

endlocal
