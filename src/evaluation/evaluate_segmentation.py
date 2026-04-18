import os
import numpy as np
from PIL import Image
import torch
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

BASE = "data/combined"
MODEL_PATH = "models/best_model.pth"
TEST_LIST_PATH = os.path.join(BASE, "test.lst")

NUM_CLASSES = 7
IMG_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["void", "dirt/ground", "grass/veg",
               "tree", "water/mud", "sky", "obstacle"]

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

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

if not os.path.exists(TEST_LIST_PATH):
    raise FileNotFoundError(f"Test list not found at {TEST_LIST_PATH}")

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)

model = model.to(DEVICE)
model.eval()

with open(TEST_LIST_PATH, "r") as f:
    test_files = [l.strip() for l in f.readlines()]

intersection = np.zeros(NUM_CLASSES)
union = np.zeros(NUM_CLASSES)

for i, fname in enumerate(test_files):
    img_path = os.path.join(BASE, "images", fname)
    if not os.path.exists(img_path):
        img_path = img_path.replace(".png", ".jpg")

    lbl_fname = fname if fname.endswith(
        ".png") else fname.replace(".jpg", ".png")
    lbl_path = os.path.join(BASE, "labels", lbl_fname)

    image = Image.open(img_path).convert("RGB")
    label = np.array(Image.open(lbl_path).resize(
        (IMG_SIZE, IMG_SIZE), Image.NEAREST))

    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(pixel_values=inputs["pixel_values"].to(DEVICE))
        upsampled = torch.nn.functional.interpolate(
            outputs.logits,
            size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear",
            align_corners=False
        )
        pred = upsampled.argmax(dim=1).squeeze().cpu().numpy()

    for c in range(NUM_CLASSES):
        pred_c = pred == c
        label_c = label == c
        intersection[c] += np.logical_and(pred_c, label_c).sum()
        union[c] += np.logical_or(pred_c, label_c).sum()

    if i % 200 == 0:
        print(f"Progress: {i}/{len(test_files)}")

iou_per_class = intersection / (union + 1e-6)
miou = np.mean(iou_per_class)

print("\n--- Per Class IoU ---")
for c, name in enumerate(CLASS_NAMES):
    print(f"  {name:15s}: {iou_per_class[c]:.3f}")
print(f"\n🎯 mIoU: {miou:.3f}")
