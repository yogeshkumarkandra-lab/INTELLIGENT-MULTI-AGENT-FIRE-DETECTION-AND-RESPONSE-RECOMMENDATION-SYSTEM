import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split


# --------------------------------
# Image transformation
# --------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# --------------------------------
# Load dataset
# --------------------------------

dataset = datasets.ImageFolder(
    "dataset/Classes",
    transform=transform
)

print("Classes:", dataset.classes)
print("Total images:", len(dataset))


# --------------------------------
# Train/Test split
# --------------------------------

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

seed = 42

random_generator = torch.Generator().manual_seed(seed)

train_data, test_data = random_split(
    dataset,
    [train_size, test_size],
    generator=random_generator
)

print("Training images:", len(train_data))
print("Testing images:", len(test_data))


# --------------------------------
# Data loaders
# --------------------------------

train_loader = DataLoader(
    train_data,
    batch_size=16,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=16,
    shuffle=False
)


# --------------------------------
# Load MobileNetV2
# --------------------------------

model = models.mobilenet_v2(weights="DEFAULT")


# Freeze feature extractor

for parameter in model.features.parameters():
    parameter.requires_grad = False


# --------------------------------
# Change classifier to 5 classes
# --------------------------------

model.classifier[1] = torch.nn.Linear(
    model.classifier[1].in_features,
    5
)


# --------------------------------
# Loss and optimizer
# --------------------------------

criterion = torch.nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.classifier[1].parameters(),
    lr=0.001
)


# --------------------------------
# Training
# --------------------------------

epochs = 5

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        "Epoch:",
        epoch + 1,
        "/",
        epochs,
        "Loss:",
        total_loss
    )


# --------------------------------
# Save model
# --------------------------------

torch.save(
    model.state_dict(),
    "fire_model.pth"
)

print()
print("================================")
print("Training completed!")
print("Model saved as fire_model.pth")
print("================================")