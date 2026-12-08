import torch
import torch.nn as nn

try:
    from torchvision.models.video import Swin3D_T_Weights, swin3d_t
except Exception:  # pragma: no cover - import failure is reported at runtime.
    Swin3D_T_Weights = None
    swin3d_t = None


class VideoSwinClassifier(nn.Module):
    """Video Swin Transformer classifier for BdSLW102 recognition."""

    def __init__(self, num_classes=102, pretrained=False, weights=None, freeze_backbone=False):
        super().__init__()
        self.num_classes = int(num_classes)

        if swin3d_t is None:
            raise ImportError(
                "torchvision Video Swin is unavailable. Install a torchvision build "
                "that includes torchvision.models.video.swin3d_t."
            )

        if pretrained and weights is None:
            self.backbone = swin3d_t(weights=Swin3D_T_Weights.DEFAULT)
        elif pretrained and weights is not None:
            self.backbone = swin3d_t(weights=None)
            state = torch.load(weights, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            self._load_state_dict_robust(self.backbone, state)
        else:
            self.backbone = swin3d_t(weights=None)

        if hasattr(self.backbone, "head"):
            in_features = self.backbone.head.in_features
            self.backbone.head = nn.Linear(in_features, self.num_classes)
        elif hasattr(self.backbone, "fc"):
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(in_features, self.num_classes)
        else:
            raise AttributeError("Unsupported Swin3D model structure.")

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            if hasattr(self.backbone, "head"):
                self.backbone.head.requires_grad_(True)
            elif hasattr(self.backbone, "fc"):
                self.backbone.fc.requires_grad_(True)

    def _load_state_dict_robust(self, model, state_dict):
        cleaned = {}
        for key, value in state_dict.items():
            if key.startswith("module."):
                key = key[7:]
            if key.startswith("backbone."):
                key = key[9:]
            if key.startswith("model."):
                key = key[6:]
            cleaned[key] = value
        model.load_state_dict(cleaned, strict=False)

    def forward(self, x):
        return self.backbone(x)
