"""Kaggle ResNet50 inference with the same pixels and head as the baseline Colab."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import resnet50

from src.config import MODEL_PATH, CLASSES, CLASS_DISPLAY_NAMES

DIGEST = "c017c73618f75867476d9d2035b817e30bd44bf98d35d39f41d15e2d0100219c"


def resize(rgb):
    """Reproduce Colab's 8-bit INTER_LINEAR rounding on ARM and x86.

    Native OpenCV on the development Mac differed from 278 of 288 pixel
    hashes. These fixed-point weights reproduce all 288 archived hashes.
    """
    def axis(n):
        pos = ((np.arange(224) + .5) * (n / 224) - .5).astype("float32")
        idx = np.floor(pos).astype(np.int32)
        weight = np.rint((pos - idx) * 2048).astype(np.int32)
        return idx.clip(0, n-1), (idx+1).clip(0, n-1), weight

    x0, x1, u = axis(rgb.shape[1])
    y0, y1, v = axis(rgb.shape[0])
    u = u[None, :, None]
    v = v[:, None, None]
    rows = (rgb[:, x0] * (2048-u) + rgb[:, x1] * u) >> 4
    top = (rows[y0] * (2048-v)) >> 16
    bottom = (rows[y1] * v) >> 16
    return ((top + bottom + 2) >> 2).astype("uint8")


class ModelService:
    def __init__(self, model_path=MODEL_PATH, device="cpu"):
        path = Path(model_path)
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != DIGEST:
                raise ValueError("Unexpected classification checkpoint")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["classes"] != CLASSES or ck["image_size"] != 224:
            raise ValueError("Incompatible class order or image size")
        self.device = device or "cpu"
        self.temperature = float(ck["temperature"])
        self.mean = torch.tensor(ck["mean"])[:, None, None]
        self.std = torch.tensor(ck["std"])[:, None, None]
        self.model = resnet50(weights=None)
        self.model.fc = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(.4), nn.Linear(512, 4))
        self.model.load_state_dict({k.removeprefix("backbone."): v for k,v in ck["model_state_dict"].items()})
        self.model.to(self.device).eval().requires_grad_(False)

    def tensor(self, rgb):
        x = torch.from_numpy(resize(rgb)).permute(2, 0, 1).float() / 255
        return (x - self.mean) / self.std

    def analyze(self, rgb):
        x = self.tensor(rgb).unsqueeze(0).to(self.device)
        # Differentiate only the final spatial activations. No hooks or shared gradients.
        for layer in list(self.model.children())[:-2]:
            x = layer(x)
        with torch.enable_grad():
            maps = x.detach().requires_grad_()
            logits = self.model.fc(maps.mean((2, 3)))[0]
            index = int(logits.argmax())
            heat = None
            if CLASSES[index] != "normal":
                grad = torch.autograd.grad(logits[index], maps)[0]
                heat = (grad.mean((2, 3), keepdim=True) * maps.detach()).sum(1)[0].relu().cpu().numpy()
        probs = (logits.detach() / self.temperature).softmax(0).cpu().numpy()
        label = CLASSES[index]
        scores = {CLASS_DISPLAY_NAMES[k]: float(v) for k,v in zip(CLASSES, probs)}
        top, second = sorted(scores.values(), reverse=True)[:2]
        prediction = dict(model="ResNet50", predicted_class=label, predicted_label=CLASS_DISPLAY_NAMES[label],
                          confidence=top, probabilities=scores, margin=top-second,
                          entropy=float(-(probs * np.log(probs + 1e-10)).sum()),
                          has_heat=bool(heat is not None and heat.max() > 0), raw_logits=logits.detach().cpu().tolist())
        if not prediction["has_heat"]:
            return prediction, None
        heat = cv2.resize(heat, (rgb.shape[1], rgb.shape[0]))
        heat /= max(float(heat.max()), 1e-12)
        colors = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_INFERNO)[:, :, ::-1]
        alpha = .62 * heat[:, :, None]
        overlay = np.uint8(rgb * (1-alpha) + colors * alpha)
        return prediction, overlay

    def predict(self, image_path):
        with Image.open(image_path) as image:
            return self.analyze(np.array(image.convert("RGB")))[0]

    def get_gradcam(self, image_path, save_path=None):
        with Image.open(image_path) as image:
            overlay = self.analyze(np.array(image.convert("RGB")))[1]
        if save_path and overlay is not None:
            Image.fromarray(overlay).save(save_path)
        return overlay
