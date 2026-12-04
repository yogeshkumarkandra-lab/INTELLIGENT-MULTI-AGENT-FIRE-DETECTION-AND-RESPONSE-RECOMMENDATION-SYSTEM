
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from gpu_lock import GPU_INFERENCE_LOCK


CLASSES = [
    "Artificial_Fire",
    "Fire",
    "No_Fire",
    "Safe_Fire",
    "Smoke"
]

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fire_model.pth"


if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")


IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


def load_model(model_path=MODEL_PATH, device=DEVICE):
    """Load the trained five-class MobileNetV2 model."""

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(CLASSES)
    )

    try:
        state_dict = torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        state_dict = torch.load(
            model_path,
            map_location=device
        )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print(f"MobileNetV2 loaded successfully on {device}.")

    return model


def predict_image(image, model, device=DEVICE):
    """Predict the class and confidence of a PIL image."""

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    image_tensor = IMAGE_TRANSFORM(
        image.convert("RGB")
    ).unsqueeze(0)

    with GPU_INFERENCE_LOCK:

        image_tensor = image_tensor.to(device)

        with torch.inference_mode():
            outputs = model(image_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted_index = torch.max(
                probabilities,
                dim=1
            )

        if device.type == "mps":
            torch.mps.synchronize()

        predicted_class = CLASSES[
            predicted_index.item()
        ]

        confidence_value = confidence.item()

    return predicted_class, confidence_value
