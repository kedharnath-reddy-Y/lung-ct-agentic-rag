"""
============================================================================
 MODEL_SERVICE.PY — ResNet-50 Model Inference Service
============================================================================
 Wraps the trained Phase 1 ResNet-50 model as a reusable service.
 This is the ONLY file that touches PyTorch directly — all agents
 call this service instead of loading the model themselves.

 Usage:
    from src.model_service import ModelService
    service = ModelService()
    result = service.predict("path/to/ct_scan.png")
============================================================================
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image

import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.config import (
    CLASSES, CLASS_TO_IDX, NUM_CLASSES,
    IMAGE_SIZE, MODEL_PATH,
)


# ─────────────────────────────────────────────────────────────────────────────
# 🧠 MODEL ARCHITECTURE (exact copy from Phase 1 notebook)
# ─────────────────────────────────────────────────────────────────────────────
class LungCancerResNet50(nn.Module):
    """
    ResNet-50 Transfer Learning Architecture.
    Matches the v2 notebook architecture exactly:
      - Backbone: ResNet-50 (IMAGENET1K_V2 pretrained)
      - Head: Linear(2048→512) → ReLU → Dropout(0.4) → Linear(512→4)
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        from torchvision.models import resnet50, ResNet50_Weights

        # Load backbone (weights not needed — we'll load our checkpoint)
        self.backbone = resnet50(weights=None)

        # Custom classification head (must match training architecture)
        in_features = self.backbone.fc.in_features  # 2048
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# ─────────────────────────────────────────────────────────────────────────────
# 🖼️ IMAGE PREPROCESSING (must match training eval_transform)
# ─────────────────────────────────────────────────────────────────────────────
eval_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(
        mean=[0.485, 0.456, 0.406],  # ImageNet normalization
        std=[0.229, 0.224, 0.225],
    ),
    ToTensorV2(),
])


# ─────────────────────────────────────────────────────────────────────────────
# 🔧 MODEL SERVICE CLASS
# ─────────────────────────────────────────────────────────────────────────────
class ModelService:
    """
    Standalone inference service for the trained lung cancer classifier.

    Loads the model once, then provides:
      - predict(image_path) → structured diagnostic dictionary
      - predict_tensor(tensor) → same, but from a preprocessed tensor
      - get_gradcam(image_path) → Grad-CAM heatmap overlay
    """

    def __init__(self, model_path: str | Path = MODEL_PATH, device: str = None):
        """
        Load the trained model from checkpoint.

        Args:
            model_path: Path to the saved .pth checkpoint file.
            device: "cuda", "mps", or "cpu". Auto-detected if None.
        """
        # ── Detect hardware ──────────────────────────────────────────────
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        # ── Load model ───────────────────────────────────────────────────
        self.model = LungCancerResNet50(num_classes=NUM_CLASSES)

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)

        # Handle both dict checkpoints and raw state_dicts
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            if list(checkpoint.get("classes", CLASSES)) != CLASSES:
                raise ValueError("Checkpoint class order does not match the app.")
            self.model.load_state_dict(checkpoint["model_state_dict"])
            # Extract calibration temperature if saved
            self.temperature = checkpoint.get("temperature", 1.0)
            self.metadata = {
                k: v for k, v in checkpoint.items()
                if k != "model_state_dict"
            }
        else:
            self.model.load_state_dict(checkpoint)
            self.temperature = 1.0
            self.metadata = {}

        self.model.to(self.device)
        self.model.eval()

        print(f"✅ ModelService initialized on {self.device.upper()}")
        print(f"   Checkpoint: {Path(model_path).name}")
        print(f"   Temperature: {self.temperature:.4f}")

    # ─────────────────────────────────────────────────────────────────────
    # 🔍 CORE PREDICTION
    # ─────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def predict(self, image_path: str | Path, temperature: float = None) -> dict:
        """
        Run inference on a single CT scan image.

        Args:
            image_path: Path to the CT scan image file.
            temperature: Calibration temperature (uses saved value if None).

        Returns:
            Dictionary with:
              - predicted_class: raw class name (e.g., "adenocarcinoma")
              - predicted_label: display name (e.g., "Adenocarcinoma")
              - confidence: probability of the predicted class (0.0 - 1.0)
              - probabilities: dict of all class probabilities
              - entropy: Shannon entropy of the distribution
              - margin: gap between top-1 and top-2 probabilities
              - uncertainty_flag: True if the model is unsure
              - raw_logits: raw model output (for downstream agents)
        """
        temp = temperature or self.temperature

        # ── Load and preprocess image ────────────────────────────────────
        pil_img = Image.open(image_path).convert("RGB")
        img_np  = np.array(pil_img)
        tensor  = eval_transform(image=img_np)["image"].unsqueeze(0).to(self.device)

        # ── Forward pass ─────────────────────────────────────────────────
        logits = self.model(tensor)                          # [1, 4]
        scaled_logits = logits / max(temp, 1e-4)
        probs = torch.softmax(scaled_logits, dim=1)[0]      # [4]

        # ── Extract metrics ──────────────────────────────────────────────
        probs_np    = probs.cpu().numpy()
        pred_idx    = int(probs.argmax())
        confidence  = float(probs_np[pred_idx])

        # Sort probabilities descending to get margin
        sorted_probs = np.sort(probs_np)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1])

        # Shannon entropy: H = -Σ p*log(p)
        entropy = float(-np.sum(probs_np * np.log(probs_np + 1e-10)))

        # ── Build result ─────────────────────────────────────────────────
        return {
            "predicted_class":  CLASSES[pred_idx],
            "predicted_label":  CLASSES[pred_idx].replace(".", " ").title(),
            "confidence":       round(confidence, 4),
            "probabilities":    {
                c.replace(".", " ").title(): round(float(p), 4)
                for c, p in zip(CLASSES, probs_np)
            },
            "entropy":          round(entropy, 4),
            "margin":           round(margin, 4),
            "uncertainty_flag": confidence < 0.60,
            "raw_logits":       logits[0].cpu().tolist(),
        }

    # ─────────────────────────────────────────────────────────────────────
    # 🔥 GRAD-CAM GENERATION
    # ─────────────────────────────────────────────────────────────────────
    def get_gradcam(
        self,
        image_path: str | Path,
        save_path: str | Path = None,
    ) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap overlay for the predicted class.

        Args:
            image_path: Path to the CT scan image.
            save_path: Optional path to save the overlay image.

        Returns:
            RGB numpy array of the Grad-CAM overlay (H, W, 3).
        """
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        # Load image
        pil_img = Image.open(image_path).convert("RGB")
        img_np  = np.array(pil_img)
        norm_rgb = img_np.astype(np.float32) / 255.0

        # Preprocess
        tensor = eval_transform(image=img_np)["image"].unsqueeze(0).to(self.device)

        # Get prediction
        with torch.no_grad():
            logits = self.model(tensor)
            pred_idx = int(logits.argmax(dim=1)[0])

        # Generate Grad-CAM
        target_layer = [self.model.backbone.layer4[-1]]
        targets = [ClassifierOutputTarget(pred_idx)]
        with GradCAM(model=self.model, target_layers=target_layer) as cam:
            heatmap = cam(input_tensor=tensor, targets=targets)[0]
        grayscale_cam = np.asarray(Image.fromarray(heatmap).resize(pil_img.size, Image.Resampling.BILINEAR))

        # Create overlay
        overlay = show_cam_on_image(norm_rgb, grayscale_cam, use_rgb=True)

        # Save if requested
        if save_path:
            Image.fromarray(overlay).save(save_path)

        return overlay


# ─────────────────────────────────────────────────────────────────────────────
# Quick test when run directly
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    service = ModelService()
    print(f"\n📋 Model metadata: {service.metadata}")
