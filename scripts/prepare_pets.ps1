Param(
  [string]$SourceDir = "PetImages",
  [double]$ValSplit = 0.2
)

if (-Not (Test-Path $SourceDir)) {
  Write-Error "Source directory '$SourceDir' not found. Expected subfolders: cat, dog"
  exit 1
}

$classes = @("cat", "dog")
$destTrain = "data/train"
$destVal = "data/val"

New-Item -ItemType Directory -Force $destTrain, $destVal | Out-Null

foreach ($c in $classes) {
  $src = Join-Path $SourceDir $c
  if (-Not (Test-Path $src)) { Write-Error "Missing class folder: $src"; exit 1 }

  $dstTrain = Join-Path $destTrain $c
  $dstVal = Join-Path $destVal $c
  New-Item -ItemType Directory -Force $dstTrain, $dstVal | Out-Null

  $files = Get-ChildItem -Path $src -Recurse -File -Include *.jpg, *.jpeg, *.png | Sort-Object Name
  if ($files.Count -eq 0) { Write-Error "No images found in $src"; exit 1 }

  $valCount = [math]::Max([int]([double]$files.Count * $ValSplit), 1)
  $trainCount = $files.Count - $valCount

  $trainFiles = $files[0..($trainCount-1)]
  $valFiles = $files[$trainCount..($files.Count-1)]

  foreach ($f in $trainFiles) { Copy-Item $f.FullName -Destination (Join-Path $dstTrain $f.Name) -Force }
  foreach ($f in $valFiles) { Copy-Item $f.FullName -Destination (Join-Path $dstVal $f.Name) -Force }

  Write-Host ("{0}: {1} train, {2} val" -f $c, $trainFiles.Count, $valFiles.Count)
}

Write-Host "Prepared dataset under 'data/train' and 'data/val'"

