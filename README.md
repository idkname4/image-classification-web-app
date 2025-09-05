# Image Classification Web App

Interactive image classification demo using a pretrained ResNet50 in Streamlit. Roadmap includes transfer learning on a custom dataset and Grad-CAM visualizations.

## Quickstart

1. Create a virtual environment (recommended)
   - Windows (PowerShell):
     - `python -m venv .venv`
     - `.\\.venv\Scripts\Activate.ps1`
   - Windows (CMD):
     - `python -m venv .venv`
     - `.venv\Scripts\activate.bat`
   - macOS/Linux: `python -m venv .venv && source .venv/bin/activate`

2. Install dependencies
   - `pip install -r requirements.txt`

3. Run the app
   - `streamlit run app/streamlit_app.py`

The app downloads pretrained weights on the first run (cached by PyTorch). CPU works fine; if you have a GPU with CUDA, it will be used automatically.

## Project Structure

```
app/
  streamlit_app.py   # Streamlit UI
src/
  model.py           # Pretrained ImageNet classifier
  data.py            # Dataloaders for transfer learning
  train.py           # Training script (ResNet50 transfer learning)
  inference.py       # Inference helper for fine-tuned model
```

## Next Steps

- Fine-tune (transfer learning) on a target dataset
- Add Grad-CAM for explainability

## Transfer Learning

Expected dataset layout (ImageFolder):

```
data/
  train/
    class_a/ image1.jpg ...
    class_b/ ...
  val/
    class_a/ ...
    class_b/ ...
```

Prepare directly from your pet images folder (with `PetImages/Cat` and `PetImages/Dog`):

```
./scripts/prepare_pets.ps1 -SourceDir PetImages -ValSplit 0.2
```

Train:

```
# PowerShell (either from prepared data or directly from raw root)
./scripts/train.ps1 -DataDir data -Epochs 5 -BatchSize 32 -Lr 1e-3 -FreezeBackbone
./scripts/train.ps1 -RawDir PetImages -Epochs 5 -BatchSize 32 -Lr 1e-3 -FreezeBackbone

# CMD (DataDir or RawDir)
scripts\train.cmd data "" 5 32 0.001 0.0001 freeze
scripts\train.cmd "" PetImages 5 32 0.001 0.0001 freeze

# Bash (DataDir or RawDir)
bash scripts/train.sh data "" 5 32 1e-3 1e-4 freeze
bash scripts/train.sh "" PetImages 5 32 1e-3 1e-4 freeze
```

Artifacts are saved to `artifacts/` including `best_model.pt` and `idx_to_class.json`.

