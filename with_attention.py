import os
import random
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ======================
# SETTINGS
# ======================

DATA_DIR = r"D:\Final year\neural_assighment_2\problem_5\ReducedMNIST"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

BATCH_SIZE = 64
EPOCHS = 10
LR = 0.001

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)

if DEVICE == "cuda":
    torch.cuda.manual_seed(SEED)


# ======================
# SPATIAL ATTENTION BLOCK
# ======================

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()

        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels=2,
            out_channels=1,
            kernel_size=kernel_size,
            padding=padding
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        attention_input = torch.cat([avg_out, max_out], dim=1)
        attention_map = self.sigmoid(self.conv(attention_input))

        return x * attention_map


# ======================
# LENET-5 WITH SPATIAL ATTENTION
# ======================

class LeNet5WithAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.pool = nn.AvgPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)

        self.attention = SpatialAttention(kernel_size=7)

        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(torch.tanh(self.conv1(x)))
        x = self.pool(torch.tanh(self.conv2(x)))

        x = self.attention(x)

        x = x.view(x.size(0), -1)

        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)

        return x


# ======================
# DATA LOADERS
# ======================

def get_data_loaders():
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])

    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, test_loader, len(train_dataset), len(test_dataset)


# ======================
# TRAIN MODEL
# ======================

def train_model(model, train_loader, model_name):
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    num_batches = len(train_loader)

    print("\n" + "=" * 70)
    print(f"Training {model_name}")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LR}")
    print(f"Batches per epoch: {num_batches}")

    start_time = time.time()

    final_train_acc = 0.0
    final_loss = 0.0

    for epoch in range(EPOCHS):
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        final_loss = running_loss / num_batches
        final_train_acc = 100 * correct / total

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {final_loss:.4f} "
            f"Train Accuracy: {final_train_acc:.2f}%"
        )

    training_time = time.time() - start_time

    print(f"Training Time: {training_time:.2f} seconds")

    return model, final_train_acc, final_loss, training_time


# ======================
# TEST MODEL
# ======================

def test_model(model, test_loader):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    error_rate = 100 - accuracy

    return accuracy, error_rate


# ======================
# MAIN
# ======================

def main():
    print("Starting Problem 3 Part A: ReducedMNIST Attention Experiment")
    print(f"Using device: {DEVICE}")

    train_loader, test_loader, train_size, test_size = get_data_loaders()

    print(f"Training samples: {train_size}")
    print(f"Testing samples: {test_size}")

    model_name = "LeNet-5 + Spatial Attention"
    model = LeNet5WithAttention()

    trained_model, train_acc, train_loss, training_time = train_model(
        model,
        train_loader,
        model_name
    )

    test_accuracy, error_rate = test_model(
        trained_model,
        test_loader
    )

    print(f"\nTesting {model_name}")
    print(f"Test Accuracy: {test_accuracy:.2f}%")
    print(f"Error Rate: {error_rate:.2f}%")


if __name__ == "__main__":
    main()
