

import os
import json
import copy
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


# --------------------------------------------------
# Configuration
# --------------------------------------------------

CLASSES = ["Earthquake", "Fire", "Flood", "Normal"]

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.1

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# Data transformations
# --------------------------------------------------

def get_transforms():
    return {
        "train": transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ]),
        "val": transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    }


# --------------------------------------------------
# Load datasets
# --------------------------------------------------

def load_data(data_dir):

    transforms_dict = get_transforms()

    train_dataset = datasets.ImageFolder(
        os.path.join(data_dir, "train"),
        transform=transforms_dict["train"]
    )

    val_dataset = datasets.ImageFolder(
        os.path.join(data_dir, "val"),
        transform=transforms_dict["val"]
    )

    if train_dataset.classes != CLASSES:
        raise ValueError(
            f"Unexpected training classes: {train_dataset.classes}"
        )

    if val_dataset.classes != CLASSES:
        raise ValueError(
            f"Unexpected validation classes: {val_dataset.classes}"
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader


# --------------------------------------------------
# Build MobileNetV2
# --------------------------------------------------

def build_model():

    weights = models.MobileNet_V2_Weights.DEFAULT

    model = models.mobilenet_v2(weights=weights)

    # Freeze pretrained feature extractor
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace classifier
    model.classifier = nn.Sequential(
        nn.Dropout(p=DROPOUT_RATE),
        nn.Linear(model.last_channel, len(CLASSES))
    )

    return model.to(DEVICE)


# --------------------------------------------------
# Train and validate one epoch
# --------------------------------------------------

def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None

    model.train() if training else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


# --------------------------------------------------
# Main training function
# --------------------------------------------------

def train(data_dir, output_dir):

    os.makedirs(output_dir, exist_ok=True)

    print("Device:", DEVICE)
    print("Loading datasets...")

    train_loader, val_loader = load_data(data_dir)

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    model = build_model()

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.classifier.parameters(),
        lr=LEARNING_RATE
    )

    best_val_accuracy = 0.0
    best_model_state = None

    history = []

    for epoch in range(EPOCHS):

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        if val_acc > best_val_accuracy:

            best_val_accuracy = val_acc
            best_model_state = copy.deepcopy(model.state_dict())

            checkpoint = {
                "model_state_dict": best_model_state,
                "architecture": "MobileNetV2",
                "num_classes": len(CLASSES),
                "class_names": CLASSES,
                "image_size": IMAGE_SIZE,
                "dropout_rate": DROPOUT_RATE,
                "learning_rate": LEARNING_RATE,
                "best_val_accuracy": best_val_accuracy
            }

            torch.save(
                checkpoint,
                os.path.join(output_dir, "mobilenetv2_best_model.pth")
            )

            print("Best model checkpoint saved.")

    with open(
        os.path.join(output_dir, "training_history.json"),
        "w"
    ) as f:
        json.dump(history, f, indent=4)

    print("\nTraining complete.")
    print("Best validation accuracy:", round(best_val_accuracy, 4))
    print("Model saved to:", output_dir)


# --------------------------------------------------
# Entry point
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="models"
    )

    args = parser.parse_args()

    train(args.data_dir, args.output_dir)


print("Training script created!")
