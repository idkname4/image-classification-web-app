from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torchvision import models


class TransferLearningClassifier:
    """Load fine-tuned ResNet50 with class mapping and perform inference."""

    def __init__(self, artifacts_dir: str | Path, device: str | None = None) -> None:
        artifacts_dir = Path(artifacts_dir)
        with (artifacts_dir / "idx_to_class.json").open("r", encoding="utf-8") as f:
            self.idx_to_class: Dict[int, str] = {int(k): v for k, v in json.load(f).items()}

        weights = models.ResNet50_Weights.IMAGENET1K_V2
        self.preprocess = weights.transforms()

        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, len(self.idx_to_class))

        ckpt = torch.load(artifacts_dir / "best_model.pt", map_location="cpu")
        model.load_state_dict(ckpt)

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(resolved_device)
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image, topk: int = 5) -> List[Tuple[str, float]]:
        x = self.preprocess(image).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = logits.softmax(dim=1)[0]
        k = min(topk, logits.shape[1])
        top_probs, top_idx = probs.topk(k)
        return [(self.idx_to_class[i], float(p)) for p, i in zip(top_probs, top_idx)]


