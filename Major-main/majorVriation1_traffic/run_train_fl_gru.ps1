$ErrorActionPreference = 'Stop'

Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Python venv not found at: $python"
}

$dataPath = Join-Path $PSScriptRoot "data\raw\data.csv"
if (-not (Test-Path $dataPath)) {
    throw "Dataset not found at: $dataPath"
}

& $python train_fl_gru.py `
  --data $dataPath `
  --target pulse_pressure `
  --seq-len 12 `
  --clients 8 `
  --rounds 10 `
  --local-epochs 1 `
  --batch-size 128 `
  --lr 0.001 `
  --hidden-size 32 `
  --num-layers 1 `
  --threshold-rmse 2.0 `
  --epsilon 0.0 `
  --sensitivity 1.0 `
  --save-model models\fl_gru.pt
