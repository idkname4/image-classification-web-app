@echo off
setlocal
set DATA_DIR=%1
set RAW_DIR=%2
set EPOCHS=%3
if "%EPOCHS%"=="" set EPOCHS=5
set BATCH=%4
if "%BATCH%"=="" set BATCH=32
set LR=%5
if "%LR%"=="" set LR=0.001
set WD=%6
if "%WD%"=="" set WD=0.0001
set FREEZE=%7

if /I "%FREEZE%"=="freeze" (
  set FREEZE_FLAG=--freeze_backbone
) else (
  set FREEZE_FLAG=
)

if not "%RAW_DIR%"=="" (
  echo Training from raw root "%RAW_DIR%" (auto split val)...
  python -m src.train --raw_dir %RAW_DIR% --epochs %EPOCHS% --batch_size %BATCH% --lr %LR% --weight_decay %WD% %FREEZE_FLAG%
) else (
  if "%DATA_DIR%"=="" (
    set DATA_DIR=data
  )
  echo Training with data at "%DATA_DIR%"...
  python -m src.train --data_dir %DATA_DIR% --epochs %EPOCHS% --batch_size %BATCH% --lr %LR% --weight_decay %WD% %FREEZE_FLAG%
)

