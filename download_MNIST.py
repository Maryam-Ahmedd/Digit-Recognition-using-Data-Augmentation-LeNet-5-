"""
save_mnist_to_folder.py

Download MNIST and save as images in folders.
"""

from tensorflow.keras.datasets import mnist
from pathlib import Path
import cv2


# =========================
# PATH
# =========================

BASE_PATH = r"D:\Final year\neural_assighment_2\mnist"


def save_dataset(images, labels, split_name):
    base = Path(BASE_PATH) / split_name

    for i in range(len(images)):
        label = labels[i]
        img = images[i]

        folder = base / str(label)
        folder.mkdir(parents=True, exist_ok=True)

        filename = folder / f"{i}.png"

        cv2.imwrite(str(filename), img)


def main():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    print("Saving training data...")
    save_dataset(x_train, y_train, "train")

    print("Saving test data...")
    save_dataset(x_test, y_test, "test")

    print("\nDone saving MNIST dataset.")
    print(f"Location: {BASE_PATH}")


if __name__ == "__main__":
    main()