import os
import shutil

BASE = "data"
OUT_IMG = os.path.join(BASE, "combined", "images")
OUT_LBL = os.path.join(BASE, "combined", "labels")

RELLIS_IMG_BASE = os.path.join(
    BASE, "Rellis", "Rellis_3D_pylon_camera_node", "Rellis-3D"
)
RELLIS_LBL_BASE = os.path.join(
    BASE, "Rellis", "Rellis_3D_pylon_camera_node_label_id", "Rellis-3D"
)

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_LBL, exist_ok=True)

if not os.path.exists(RELLIS_IMG_BASE):
    raise FileNotFoundError(
        f"RELLIS image directory not found: {RELLIS_IMG_BASE}")

if not os.path.exists(RELLIS_LBL_BASE):
    raise FileNotFoundError(
        f"RELLIS label directory not found: {RELLIS_LBL_BASE}")

copied = 0
skipped = 0

for seq in os.listdir(RELLIS_IMG_BASE):
    img_dir = os.path.join(RELLIS_IMG_BASE, seq, "pylon_camera_node")
    lbl_dir = os.path.join(RELLIS_LBL_BASE, seq, "pylon_camera_node_label_id")

    if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
        continue

    for file in os.listdir(img_dir):
        if not file.endswith(".jpg"):
            continue

        stem = file.replace(".jpg", "")
        lbl_file = stem + ".png"

        img_path = os.path.join(img_dir, file)
        lbl_path = os.path.join(lbl_dir, lbl_file)

        if os.path.exists(lbl_path):
            new_stem = f"rellis_{seq}_{stem}"
            shutil.copy(img_path, os.path.join(OUT_IMG, new_stem + ".jpg"))
            shutil.copy(lbl_path, os.path.join(OUT_LBL, new_stem + ".png"))
            copied += 1

            if copied % 100 == 0:
                print(f"Copied so far: {copied}")
        else:
            skipped += 1

print(f"Copied: {copied} | Skipped (no label): {skipped}")
