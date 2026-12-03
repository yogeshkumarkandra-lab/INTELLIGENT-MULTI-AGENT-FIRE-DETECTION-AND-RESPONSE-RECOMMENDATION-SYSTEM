import cv2
import torch
from torchvision import models, transforms
from PIL import Image

# -----------------------------
# 1. Class names
# -----------------------------
classes = ['Artificial_Fire', 'Fire', 'Safe_Fire', 'Smoke']

# -----------------------------
# 2. Load MobileNetV2
# -----------------------------
model = models.mobilenet_v2(weights=None)

# Change final layer to 4 classes
model.classifier[1] = torch.nn.Linear(
    model.classifier[1].in_features,
    4
)

# Load our trained model
model.load_state_dict(torch.load("fire_model.pth", map_location="cpu"))

# Evaluation mode
model.eval()

# -----------------------------
# 3. Image preprocessing
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# -----------------------------
# 4. Start camera
# -----------------------------
cap = cv2.VideoCapture(0)

print("Camera started")
print("Press Q to quit")

while True:

    # Read camera frame
    ret, frame = cap.read()

    if not ret:
        print("Camera not working")
        break

    # Convert OpenCV image to PIL image
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb_frame)

    # Apply preprocessing
    image = transform(image)

    # Add batch dimension
    image = image.unsqueeze(0)

    # -----------------------------
    # 5. Prediction
    # -----------------------------
    with torch.no_grad():

        output = model(image)

        # Convert output to probabilities
        probabilities = torch.softmax(output, dim=1)

        # Get highest probability
        confidence, predicted = torch.max(probabilities, 1)

    # Get class name
    class_name = classes[predicted.item()]

    confidence_value = confidence.item()

    # -----------------------------
    # 6. Confidence threshold
    # -----------------------------
    if confidence_value < 0.60:
        result = "UNCERTAIN"
    else:
        result = class_name

    # -----------------------------
    # 7. Display result
    # -----------------------------
    text = result + " : " + str(round(confidence_value * 100, 2)) + "%"

    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Show camera
    cv2.imshow("AI Fire Detection", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------
# 8. Close camera
# -----------------------------
cap.release()
cv2.destroyAllWindows()

print("Camera stopped")