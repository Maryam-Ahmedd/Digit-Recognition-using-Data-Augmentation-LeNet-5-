"""
create_reduced_mnist_folder.py

Creates ReducedMNIST from full MNIST image folders.

Input structure:
    mnist/
        train/
            0/
            1/
            ...
            9/
        test/
            0/
            1/
            ...
            9/

Output structure:
    problem_5/
        ReducedMNIST/
            train/
                0/ ... 9/
            test/
                0/ ... 9/
"""

from pathlib import Path
import shutil
import random


# =========================
# EDIT THESE PATHS
# =========================

FULL_MNIST_FOLDER = r"D:\Final year\neural_assighment_2\mnist"

OUTPUT_FOLDER = r"D:\Final year\neural_assighment_2\problem_5\ReducedMNIST"


# =========================
# SETTINGS
# =========================

TRAIN_SAMPLES_PER_DIGIT = 1000
TEST_SAMPLES_PER_DIGIT = 200
SEED = 42


def copy_samples(split_name: str, samples_per_digit: int) -> None:
    input_split_folder = Path(FULL_MNIST_FOLDER) / split_name
    output_split_folder = Path(OUTPUT_FOLDER) / split_name

    for digit in range(10):
        digit = str(digit)

        input_digit_folder = input_split_folder / digit
        output_digit_folder = output_split_folder / digit

        output_digit_folder.mkdir(parents=True, exist_ok=True)

        image_files = list(input_digit_folder.glob("*.png"))

        if len(image_files) < samples_per_digit:
            raise ValueError(
                f"Not enough images for digit {digit} in {split_name}. "
                f"Found {len(image_files)}, need {samples_per_digit}."
            )

        selected_files = random.sample(image_files, samples_per_digit)

        for index, image_path in enumerate(selected_files):
            new_name = f"{digit}_{index}.png"
            shutil.copy2(image_path, output_digit_folder / new_name)


def main() -> None:
    random.seed(SEED)

    full_mnist_path = Path(FULL_MNIST_FOLDER)

    if not full_mnist_path.exists():
        print(f"ERROR: Full MNIST folder does not exist:\n{full_mnist_path}")
        return

    output_path = Path(OUTPUT_FOLDER)

    if output_path.exists():
        print(f"WARNING: Output folder already exists:\n{output_path}")
        print("Delete it first if you want to recreate ReducedMNIST from scratch.")
        return

    copy_samples("train", TRAIN_SAMPLES_PER_DIGIT)
    copy_samples("test", TEST_SAMPLES_PER_DIGIT)

    print("\nReducedMNIST created successfully.")
    print(f"Train: {TRAIN_SAMPLES_PER_DIGIT} images per digit")
    print(f"Test: {TEST_SAMPLES_PER_DIGIT} images per digit")
    print(f"Output folder: {output_path}")


if __name__ == "__main__":
    main()