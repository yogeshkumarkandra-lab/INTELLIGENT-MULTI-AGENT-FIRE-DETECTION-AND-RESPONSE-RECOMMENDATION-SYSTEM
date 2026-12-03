import torch
from torchvision import datasets, transforms, models
from torch import nn

# --------------------------------
# 1. Prepare the images
# --------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Load the dataset
dataset = datasets.ImageFolder(
    "dataset/Classes",
    transform=transform
)

# --------------------------------
# 2. Split the dataset
# --------------------------------

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

# Use the same split method as training
train_data, test_data = torch.utils.data.random_split(
    dataset,
    [train_size, test_size]
)

# --------------------------------
# 3. Create test loader
# --------------------------------

test_loader = torch.utils.data.DataLoader(
    test_data,
    batch_size=16,
    shuffle=False
)

# --------------------------------
# 4. Load MobileNetV2
# --------------------------------

model = models.mobilenet_v2(weights=None)

# Change final layer to 4 classes
model.classifier[1] = nn.Linear(
    model.last_channel,
    4
)

# Load our trained model
model.load_state_dict(
    torch.load("fire_model.pth", map_location="cpu")
)

# Evaluation mode
model.eval()

# --------------------------------
# 5. Test the model
# --------------------------------

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        # Get predicted class
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()


# --------------------------------
# 6. Calculate accuracy
# --------------------------------

accuracy = 100 * correct / total

print("--------------------------------")
print("Total test images:", total)
print("Correct predictions:", correct)
print("Testing Accuracy:", accuracy, "%")
print("--------------------------------")
