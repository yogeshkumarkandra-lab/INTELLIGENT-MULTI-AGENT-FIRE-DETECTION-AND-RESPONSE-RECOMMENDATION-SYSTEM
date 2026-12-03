
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# Five classes used during model training
CLASSES = [
    "Artificial_Fire",
    "Fire",
    "No_Fire",
    "Safe_Fire",
    "Smoke"
]

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Trained model checkpoint
MODEL_PATH = BASE_DIR / "fire_model.pth"

# Device configuration
# Device configuration
if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

# Image preprocessing
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


def load_model(model_path=MODEL_PATH, device=DEVICE):
    """
    Load the trained MobileNetV2 model.
    """

    model = models.mobilenet_v2(weights=None)

    # Change final layer to support five classes
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(CLASSES)
    )

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    try:
        state_dict = torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        # Compatibility with older PyTorch versions
        state_dict = torch.load(
            model_path,
            map_location=device
        )

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    print("MobileNetV2 model loaded successfully.")

    return model


def predict_image(image, model, device=DEVICE):
    """
    Predict the class and confidence of an input image.

    Returns:
        predicted_class: Predicted class name
        confidence: Prediction confidence between 0 and 1
    """

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    # Convert image to RGB
    image = image.convert("RGB")

    # Preprocess image
    image_tensor = IMAGE_TRANSFORM(image)
    image_tensor = image_tensor.unsqueeze(0).to(device)

    # Perform prediction
    with torch.inference_mode():
        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = CLASSES[predicted_index.item()]
    confidence_value = confidence.item()

    return predicted_class, confidence_value
