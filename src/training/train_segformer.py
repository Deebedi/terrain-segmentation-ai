import os
import random
from collections import Counter

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


# -------- CONFIG --------
BASE = "data/combined"
IMG_DIR = os.path.join(BASE, "images")
LBL_DIR = os.path.join(BASE, "labels")
TRAIN_LIST_PATH = os.path.join(BASE, "train.lst")
VAL_LIST_PATH = os.path.join(BASE, "val.lst")
MODEL_SAVE_PATH = "models/best_model.pth"

NUM_CLASSES = 7
IMG_SIZE = 256
BATCH_SIZE = 4
VAL_BATCH_SIZE = 8
EPOCHS = 40
LR = 6e-5
CLASS_WEIGHT_SAMPLE_SIZE = 500

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


# -------- PATH CHECKS --------
required_paths = [IMG_DIR, LBL_DIR, TRAIN_LIST_PATH, VAL_LIST_PATH]
for path in required_paths:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required path not found: {path}")

os.makedirs("models", exist_ok=True)


# -------- AUTO CLASS WEIGHTS --------
print("Computing class weights from data...")

all_label_files = [
    f for f in os.listdir(LBL_DIR)
    if f.lower().endswith(".png")
]

if not all_label_files:
    raise ValueError(f"No label files found in {LBL_DIR}")

sample_files = random.sample(
    all_label_files,
    min(CLASS_WEIGHT_SAMPLE_SIZE, len(all_label_files))
)

class_counts = Counter()

for fname in sample_files:
    label_path = os.path.join(LBL_DIR, fname)
    arr = np.array(Image.open(label_path))

    for c in range(NUM_CLASSES):
        class_counts[c] += int(np.sum(arr == c))

total = sum(class_counts.values())
weights = [
    total / (NUM_CLASSES * max(class_counts[c], 1))
    for c in range(NUM_CLASSES)
]
CLASS_WEIGHTS = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

print("Class weights:", [f"{w:.2f}" for w in weights])


# -------- DATASET --------
class OutdoorDataset(Dataset):
    def __init__(self, lst_file, img_dir, lbl_dir, processor):
        with open(lst_file, "r") as f:
            self.files = [line.strip() for line in f if line.strip()]

        if not self.files:
            raise ValueError(f"No filenames found in {lst_file}")

        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.processor = processor

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]

        img_path = os.path.join(self.img_dir, fname)
        if not os.path.exists(img_path):
            img_path = os.path.join(
                self.img_dir, fname.replace(".png", ".jpg"))

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found for {fname}")

        lbl_fname = fname if fname.endswith(
            ".png") else fname.replace(".jpg", ".png")
        lbl_path = os.path.join(self.lbl_dir, lbl_fname)

        if not os.path.exists(lbl_path):
            raise FileNotFoundError(f"Label not found for {fname}")

        image = Image.open(img_path).convert("RGB")
        label = Image.open(lbl_path).resize(
            (IMG_SIZE, IMG_SIZE), Image.NEAREST)
        label = np.array(label)

        encoded = self.processor(images=image, return_tensors="pt")
        pixel_values = encoded["pixel_values"].squeeze(0)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return pixel_values, label_tensor


# -------- MODEL / PROCESSOR --------
processor = SegformerImageProcessor.from_pretrained(
    "nvidia/mit-b2",
    do_reduce_labels=False,
    size={"height": IMG_SIZE, "width": IMG_SIZE}
)

model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/mit-b2",
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
)
model = model.to(DEVICE)


# -------- LOSS, OPTIMIZER, SCHEDULER --------
criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)
optimizer = optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


# -------- DATALOADERS --------
train_ds = OutdoorDataset(TRAIN_LIST_PATH, IMG_DIR, LBL_DIR, processor)
val_ds = OutdoorDataset(VAL_LIST_PATH, IMG_DIR, LBL_DIR, processor)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_ds,
    batch_size=VAL_BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# -------- EVAL FUNCTION --------
def evaluate(loader):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for i, (pixels, labels) in enumerate(loader):
            pixels = pixels.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(pixel_values=pixels)
            logits = outputs.logits
            upsampled = torch.nn.functional.interpolate(
                logits,
                size=(IMG_SIZE, IMG_SIZE),
                mode="bilinear",
                align_corners=False
            )

            loss = criterion(upsampled, labels)
            total_loss += loss.item()

            if i % 50 == 0:
                print(f"  Val step {i}/{len(loader)}")

    return total_loss / len(loader)


# -------- TRAINING --------
best_val_loss = float("inf")

if __name__ == "__main__":
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for i, (pixels, labels) in enumerate(train_loader):
            pixels = pixels.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(pixel_values=pixels)
            logits = outputs.logits
            upsampled = torch.nn.functional.interpolate(
                logits,
                size=(IMG_SIZE, IMG_SIZE),
                mode="bilinear",
                align_corners=False
            )

            loss = criterion(upsampled, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if i % 50 == 0:
                print(
                    f"Epoch {epoch + 1} | "
                    f"Step {i}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        avg_train_loss = total_loss / len(train_loader)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print("Running validation...")
            val_loss = evaluate(val_loader)

            print(
                f"\nEpoch {epoch + 1} | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"LR: {current_lr:.2e}\n"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), MODEL_SAVE_PATH)
                print(f"Saved best model to {MODEL_SAVE_PATH}")
        else:
            print(
                f"\nEpoch {epoch + 1} | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"LR: {current_lr:.2e}\n"
            )

    print("Training complete!")
