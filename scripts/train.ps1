Param(
  [string]$DataDir = "",
  [string]$RawDir = "",
  [int]$Epochs = 5,
  [int]$BatchSize = 32,
  [double]$Lr = 1e-3,
  [double]$WeightDecay = 1e-4,
  [switch]$FreezeBackbone
)

if ($DataDir -eq "" -and $RawDir -eq "") {
  Write-Host "Provide -DataDir (with train/val) or -RawDir (single root with class subfolders)"
  exit 1
}

if ($RawDir -ne "") {
  Write-Host "Training from raw root '$RawDir' (auto split val)..."
  python -m src.train --raw_dir "$RawDir" --epochs $Epochs --batch_size $BatchSize --lr $Lr --weight_decay $WeightDecay $(if ($FreezeBackbone) {"--freeze_backbone"} else {""})
} else {
  Write-Host "Training with data at '$DataDir'..."
  python -m src.train --data_dir "$DataDir" --epochs $Epochs --batch_size $BatchSize --lr $Lr --weight_decay $WeightDecay $(if ($FreezeBackbone) {"--freeze_backbone"} else {""})
}

