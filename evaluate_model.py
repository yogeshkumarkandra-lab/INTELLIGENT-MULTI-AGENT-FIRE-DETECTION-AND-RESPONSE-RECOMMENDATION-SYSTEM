import torch
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# Load dataset

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(
    "dataset/Classes",
    transform=transform
)

print("Classes:", dataset.classes)
print("Total images:", len(dataset))


# Create the same 80/20 split

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

generator = torch.Generator().manual_seed(42)

train_dataset, test_dataset = random_split(
    dataset,
    [train_size, test_size],
    generator=generator
)

print("Testing images:", len(test_dataset))


# Create test loader

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)


# Load trained model

model = models.mobilenet_v2(weights=None)

model.classifier[1] = torch.nn.Linear(
    model.classifier[1].in_features,
    5
)

model.load_state_dict(
    torch.load("fire_model.pth", map_location="cpu")
)

model.eval()


# Test the model

actual = []
predicted = []

with torch.no_grad():

    for images, labels in test_loader:

        output = model(images)

        _, predictions = torch.max(output, 1)

        actual.extend(labels.numpy())
        predicted.extend(predictions.numpy())


# Calculate metrics

accuracy = accuracy_score(actual, predicted)

precision = precision_score(
    actual,
    predicted,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    actual,
    predicted,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    actual,
    predicted,
    average="weighted",
    zero_division=0
)


# Display results

print()
print("================================")
print("     HELD-OUT MODEL EVALUATION")
print("================================")

print("Accuracy  :", round(accuracy * 100, 2), "%")
print("Precision :", round(precision * 100, 2), "%")
print("Recall    :", round(recall * 100, 2), "%")
print("F1 Score  :", round(f1 * 100, 2), "%")

print("================================")


# Confusion matrix

print()
print("Confusion Matrix:")

cm = confusion_matrix(
    actual,
    predicted
)

print(cm)