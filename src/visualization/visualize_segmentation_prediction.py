import os
from matplotlib.patches import Patch
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

BASE = "data/combined"
MODEL_PATH = "models/best_model.pth"
TEST_LIST_PATH = os.path.join(BASE, "test.lst")

NUM_CLASSES = 7
IMG_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["void", "dirt/ground", "grass/veg",
               "tree", "water/mud", "sky", "obstacle"]

COLORS = [
    [0, 0, 0],          # void
    [139, 69, 19],      # dirt/ground
    [0, 200, 0],        # grass/veg
    [0, 100, 0],        # tree
    [0, 0, 255],        # water/mud
    [135, 206, 235],    # sky
    [255, 0, 0]         # obstacle
]

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

if not os.path.exists(TEST_LIST_PATH):
    raise FileNotFoundError(f"Test list not found at {TEST_LIST_PATH}")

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

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)
model = model.to(DEVICE)
model.eval()

with open(TEST_LIST_PATH, "r") as f:
    test_files = [line.strip() for line in f if line.strip()]

if not test_files:
    raise ValueError("test.lst is empty")

img_name = test_files[0]
img_path = os.path.join(BASE, "images", img_name)

if not os.path.exists(img_path):
    img_path = img_path.replace(".png", ".jpg")

if not os.path.exists(img_path):
    raise FileNotFoundError(f"Test image not found for {img_name}")

image = Image.open(img_path).convert("RGB")
inputs = processor(images=image, return_tensors="pt")
pixel_values = inputs["pixel_values"].to(DEVICE)

with torch.no_grad():
    outputs = model(pixel_values=pixel_values)

logits = outputs.logits
upsampled = torch.nn.functional.interpolate(
    logits,
    size=(IMG_SIZE, IMG_SIZE),
    mode="bilinear",
    align_corners=False
)
pred = upsampled.argmax(dim=1).squeeze().cpu().numpy()

color_mask = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
for class_id, color in enumerate(COLORS):
    color_mask[pred == class_id] = color

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.imshow(image.resize((IMG_SIZE, IMG_SIZE)))
ax1.set_title("Input Image")
ax1.axis("off")

ax2.imshow(color_mask)
ax2.set_title("Predicted Segmentation")
ax2.axis("off")

legend = [
    Patch(color=[c / 255 for c in COLORS[i]], label=CLASS_NAMES[i])
    for i in range(NUM_CLASSES)
]
ax2.legend(handles=legend, loc="lower right", fontsize=8)

plt.tight_layout()
plt.show()
