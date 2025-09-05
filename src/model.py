from typing import List, Tuple

import torch
from PIL import Image
from torchvision import models


class ImageNetClassifier:
    """Pretrained ResNet50 classifier with ImageNet-1K labels."""

    def __init__(self, device: str | None = None) -> None:
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        self.model = models.resnet50(weights=weights)
        self.model.eval()

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(resolved_device)
        self.model.to(self.device)

        # Use torchvision-provided preprocessing tied to the chosen weights
        self.preprocess = weights.transforms()
        self.categories: list[str] = list(weights.meta["categories"])  # type: ignore[index]

    @torch.inference_mode()
    def predict(self, image: Image.Image, topk: int = 5) -> List[Tuple[str, float]]:
        """Return top-k (label, probability) predictions for a PIL image."""
        input_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        logits = self.model(input_tensor)
        probabilities = logits.softmax(dim=1)[0]
        top_probs, top_indices = probabilities.topk(topk)

        results: List[Tuple[str, float]] = []
        for rank, class_index in enumerate(top_indices.tolist()):
            label = self.categories[class_index]
            probability = float(top_probs[rank])
            results.append((label, probability))
        return results


