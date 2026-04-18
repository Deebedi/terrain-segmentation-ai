import cv2
import torch
import numpy as np
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

BASE = "data\combined"
NUM_CLASSES = 7
IMG_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

CLASS_COLORS = np.array([
    [0,   0,   0],  # void - black
    [139, 69,  19],  # dirt/ground - brown
    [0,   200, 0],  # grass/veg - bright green
    [0,   100, 0],  # tree - dark green
    [0,   0,   255],  # water/mud - blue
    [135, 206, 235],  # sky - light blue
    [255, 0,   0],  # obstacle - red
], dtype=np.uint8)

CLASS_NAMES = ["void", "dirt/ground", "grass/veg",
               "tree", "water/mud", "sky", "obstacle"]

# load model
processor = SegformerImageProcessor.from_pretrained(
    "nvidia/mit-b2", do_reduce_labels=False,
    size={"height": IMG_SIZE, "width": IMG_SIZE}
)
model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/mit-b2", num_labels=NUM_CLASSES, ignore_mismatched_sizes=True
)
MODEL_PATH = "models/best_model.pth"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)

model = model.to(DEVICE)
model.eval()

# open webcam
cap = cv2.VideoCapture(0)
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # convert frame to PIL and run model
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)

    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(pixel_values=inputs["pixel_values"].to(DEVICE))
        upsampled = torch.nn.functional.interpolate(
            outputs.logits, size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear", align_corners=False
        )
        pred = upsampled.argmax(dim=1).squeeze().cpu().numpy()

    # colorize prediction
    color_mask = CLASS_COLORS[pred]
    color_mask_bgr = cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR)

    # resize both to same height for side by side
    frame_resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    combined = np.hstack([frame_resized, color_mask_bgr])

    # add legend
    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        bgr = (int(color[2]), int(color[1]), int(color[0]))
        cv2.rectangle(combined, (IMG_SIZE + 5, 10 + i*25),
                      (IMG_SIZE + 20, 25 + i*25), bgr, -1)
        cv2.putText(combined, name, (IMG_SIZE + 25, 23 + i*25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Outdoor Segmentation - Live", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
