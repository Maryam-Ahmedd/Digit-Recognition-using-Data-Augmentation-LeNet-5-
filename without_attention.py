import os
import random
import shutil

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF
from torch.utils.data import DataLoader
from PIL import Image
import pandas as pd


# ======================
# SETTINGS
# ======================

DATA_DIR = r"D:\Final year\neural_assighment_2\problem_5\ReducedMNIST"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

# All generated experiment folders will be saved here
WORK_DIR = r"D:\Final year\neural_assighment_2\problem_5\runs"

# CSV only
RESULTS_CSV = r"D:\Final year\neural_assighment_2\problem_5\augmentation_results.csv"

DIGITS = list(range(10))
REAL_COUNTS = [350, 750, 1000]
GENERATED_COUNTS = [0, 1000, 1500, 2000]

BATCH_SIZE = 64
EPOCHS = 5
LR = 0.001

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)


# ======================
# LENET-5 MODEL
# ======================

class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.pool = nn.AvgPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)

        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(torch.tanh(self.conv1(x)))
        x = self.pool(torch.tanh(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)
        return x


# ======================
# FIXED HIERARCHICAL SELECTION
# 350 is included in 750
# 750 is included in 1000
# ======================

def create_fixed_digit_selection():
    digit_selection = {}

    print("\nCreating fixed image selections...")
    print("Rule: 350 subset of 750 subset of 1000")

    for digit in DIGITS:
        digit_dir = os.path.join(TRAIN_DIR, str(digit))

        images = [
            f for f in os.listdir(digit_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        ]

        images = sorted(images)
        random.shuffle(images)

        if len(images) < 1000:
            raise ValueError(
                f"Digit {digit} has only {len(images)} images, but 1000 are required."
            )

        selected_1000 = images[:1000]

        digit_selection[digit] = {
            350: selected_1000[:350],
            750: selected_1000[:750],
            1000: selected_1000[:1000]
        }

        print(
            f"Digit {digit}: selected 1000 fixed images "
            f"(350 inside 750 inside 1000)"
        )

    return digit_selection


# ======================
# AUGMENTATION FUNCTION
# ======================

def augment_image(img):
    # Rotation right/left
    angle = random.choice([-15, -10, -5, 5, 10, 15])

    # Random movement
    translate_x = random.randint(-3, 3)
    translate_y = random.randint(-3, 3)

    img = TF.rotate(img, angle)

    img = TF.affine(
        img,
        angle=0,
        translate=(translate_x, translate_y),
        scale=random.uniform(0.9, 1.1),
        shear=random.uniform(-8, 8)
    )

    # Add white/random noise
    tensor = TF.to_tensor(img)
    noise = torch.randn_like(tensor) * 0.08
    tensor = torch.clamp(tensor + noise, 0, 1)

    return TF.to_pil_image(tensor)


# ======================
# PREPARE EXPERIMENT DATA
# ======================

def prepare_experiment(real_count, generated_count, digit_selection):
    exp_name = f"{real_count}_real_{generated_count}_generated"
    exp_dir = os.path.join(WORK_DIR, exp_name)

    if os.path.exists(exp_dir):
        shutil.rmtree(exp_dir)

    os.makedirs(exp_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print(f"Preparing experiment: {exp_name}")
    print("=" * 70)

    total_real = 0
    total_generated = 0

    for digit in DIGITS:
        src_digit_dir = os.path.join(TRAIN_DIR, str(digit))
        dst_digit_dir = os.path.join(exp_dir, str(digit))

        os.makedirs(dst_digit_dir, exist_ok=True)

        selected = digit_selection[digit][real_count]

        # Copy real images
        for i, img_name in enumerate(selected):
            src_path = os.path.join(src_digit_dir, img_name)
            dst_path = os.path.join(dst_digit_dir, f"real_{i}_{img_name}")
            shutil.copy(src_path, dst_path)

        total_real += real_count

        # Generate augmented images
        if generated_count > 0:
            for i in range(generated_count):
                base_img_name = random.choice(selected)
                base_img_path = os.path.join(src_digit_dir, base_img_name)

                img = Image.open(base_img_path).convert("L")
                aug_img = augment_image(img)

                aug_path = os.path.join(dst_digit_dir, f"aug_{i}.png")
                aug_img.save(aug_path)

            total_generated += generated_count

        print(
            f"Digit {digit}: "
            f"{real_count} real + {generated_count} generated = "
            f"{real_count + generated_count} images"
        )

    print(f"\nTotal real images used: {total_real}")
    print(f"Total generated images used: {total_generated}")
    print(f"Total training images: {total_real + total_generated}")

    return exp_dir, total_real, total_generated


# ======================
# TRAIN MODEL
# ======================

def train_model(train_path):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])

    train_dataset = datasets.ImageFolder(train_path, transform=transform)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = LeNet5().to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    num_batches = len(train_loader)

    print("\nTraining LeNet-5...")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Batches per epoch: {num_batches}")
    print(f"Epochs: {EPOCHS}")

    final_train_acc = 0.0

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

        final_train_acc = 100 * correct / total
        avg_loss = running_loss / num_batches

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {avg_loss:.4f} "
            f"Train Accuracy: {final_train_acc:.2f}%"
        )

    return model, final_train_acc


# ======================
# TEST MODEL
# ======================

def test_model(model):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])

    test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model.eval()

    correct = 0
    total = 0

    print("\nTesting model...")
    print(f"Testing samples: {len(test_dataset)}")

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

    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"Error Rate: {error_rate:.2f}%")

    return accuracy, error_rate, total


# ======================
# SAVE CSV ONLY
# ======================

def save_results_csv(results):
    df = pd.DataFrame(results)
    df.to_csv(RESULTS_CSV, index=False)

    print(f"\nResults CSV saved to: {RESULTS_CSV}")


# ======================
# PRINT ASSIGNMENT STYLE TABLE IN TERMINAL
# Accuracy only in crossed cells
# ======================

def print_assignment_accuracy_table(results):
    print("\n" + "=" * 80)
    print("ASSIGNMENT STYLE ACCURACY TABLE")
    print("=" * 80)

    table = {}

    for r in results:
        real = r["Real Data per Digit"]
        gen = r["Generated Examples per Digit"]
        acc = r["Accuracy (%)"]
        table[(real, gen)] = acc

    col_widths = [30, 14, 14, 14]

    def border():
        print("+" + "+".join("-" * w for w in col_widths) + "+")

    def print_row(values):
        row = "|"
        for i, value in enumerate(values):
            row += str(value).center(col_widths[i]) + "|"
        print(row)

    border()
    print_row(["Generated \\ Real", "350", "750", "1000"])
    border()

    for generated_count in GENERATED_COUNTS:
        row = [generated_count]

        for real_count in REAL_COUNTS:
            acc = table.get((real_count, generated_count), "-")

            if acc == "-":
                row.append("-")
            else:
                row.append(f"{acc:.2f}%")

        print_row(row)
        border()


# ======================
# MAIN FLOW
# ======================

def main():
    print("Starting ReducedMNIST Data Augmentation Experiments")
    print(f"Using device: {DEVICE}")

    os.makedirs(WORK_DIR, exist_ok=True)

    digit_selection = create_fixed_digit_selection()

    results = []

    for real_count in REAL_COUNTS:
        for generated_count in GENERATED_COUNTS:

            exp_dir, total_real, total_generated = prepare_experiment(
                real_count,
                generated_count,
                digit_selection
            )

            model, final_train_acc = train_model(exp_dir)

            test_accuracy, error_rate, test_samples = test_model(model)

            total_per_digit = real_count + generated_count
            total_training = total_per_digit * 10

            results.append({
                "Real Data per Digit": real_count,
                "Generated Examples per Digit": generated_count,
                "Training Mixture per Digit": f"{real_count} real + {generated_count} generated",
                "Total Training Examples": total_training,
                "Test Examples": test_samples,
                "Final Train Accuracy (%)": round(final_train_acc, 2),
                "Accuracy (%)": round(test_accuracy, 2),
                "Error Rate (%)": round(error_rate, 2)
            })

    save_results_csv(results)
    print_assignment_accuracy_table(results)


if __name__ == "__main__":
    main()