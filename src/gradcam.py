from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _to_numpy_image(tensor: torch.Tensor) -> np.ndarray:
    # tensor: (1, 3, H, W) or (3, H, W)
    if tensor.dim() == 4:
        tensor = tensor[0]
    tensor = tensor.detach().cpu().float()
    tensor = (tensor - tensor.min()) / (tensor.max().clamp(min=1e-6))
    np_img = tensor.permute(1, 2, 0).numpy()  # HWC, [0,1]
    return np_img


@dataclass
class GradCAMResult:
    heatmap: Image.Image
    overlay: Image.Image


class GradCAM:
    """Minimal Grad-CAM for ResNet-like models.

    target_layer_name: e.g., "layer4" for ResNet50.
    """

    def __init__(self, model: torch.nn.Module, target_layer_name: str = "layer4") -> None:
        self.model = model
        self.model.eval()
        self.target_layer_name = target_layer_name
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self.hook_handles: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _get_target_layer(self) -> torch.nn.Module:
        module = self.model
        for name in self.target_layer_name.split('.'):
            module = getattr(module, name)
        return module

    def _register_hooks(self) -> None:
        target_layer = self._get_target_layer()

        def forward_hook(module, input, output):  # noqa: ANN001, D401
            self.activations = output

        def backward_hook(module, grad_input, grad_output):  # noqa: ANN001, D401
            self.gradients = grad_output[0]

        self.hook_handles.append(target_layer.register_forward_hook(forward_hook))
        self.hook_handles.append(target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        for h in self.hook_handles:
            h.remove()
        self.hook_handles.clear()

    @torch.enable_grad()
    def generate(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> torch.Tensor:
        """Return CAM heatmap resized to input spatial size (H, W)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        score = logits[:, target_class]
        score.backward(retain_graph=True)

        assert self.activations is not None and self.gradients is not None
        grads = self.gradients  # (N, C, H, W)
        acts = self.activations  # (N, C, H, W)

        weights = grads.mean(dim=(2, 3), keepdim=True)  # (N, C, 1, 1)
        cam = (weights * acts).sum(dim=1, keepdim=True)  # (N, 1, H, W)
        cam = F.relu(cam)

        # Normalize per image
        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        cam = (cam - cam_min) / cam_max

        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        return cam[0, 0]  # (H, W)

    @staticmethod
    def to_images(cam: torch.Tensor, input_tensor: torch.Tensor, alpha: float = 0.5) -> GradCAMResult:
        """Convert CAM and input into heatmap and overlay PIL images."""
        cam_np = cam.detach().cpu().numpy()
        cam_color = _apply_colormap(cam_np)
        img_np = (_to_numpy_image(input_tensor) * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_np)
        heatmap_pil = Image.fromarray(cam_color)
        overlay = Image.blend(img_pil.convert("RGBA"), heatmap_pil.convert("RGBA"), alpha=alpha)
        return GradCAMResult(heatmap=heatmap_pil, overlay=overlay)


def _apply_colormap(gray: np.ndarray) -> np.ndarray:
    # gray: (H, W) in [0, 1]
    gray = np.clip(gray, 0.0, 1.0)
    cmap = _jet_colormap()
    idx = (gray * (len(cmap) - 1)).astype(np.int32)
    colored = np.take(cmap, idx, axis=0)
    return (colored * 255).astype(np.uint8)


def _jet_colormap(steps: int = 256) -> np.ndarray:
    x = np.linspace(0, 1, steps)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], axis=1)


