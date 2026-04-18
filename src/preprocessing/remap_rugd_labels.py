import os
import numpy as np
from PIL import Image

LBL_DIR = "data/combined/labels"

RUGD_COLOR_TO_UNIFIED = {
    (0, 0, 0):       0,  # void
    (108, 64, 20):   1,  # dirt
    (255, 229, 204): 1,  # sand -> dirt
    (0, 102, 0):     2,  # grass
    (0, 255, 0):     3,  # tree
    (0, 153, 153):   6,  # pole -> obstacle
    (0, 128, 255):   4,  # water
    (0, 0, 255):     5,  # sky
    (255, 255, 0):   6,  # vehicle -> obstacle
    (255, 0, 127):   6,  # object -> obstacle
    (64, 255, 191):  1,  # asphalt -> dirt/ground
    (255, 128, 0):   6,  # building -> obstacle
    (255, 0, 0):     6,  # log -> obstacle
    (153, 76, 0):    6,  # person -> obstacle
    (102, 102, 0):   6,  # fence -> obstacle
    (128, 0, 255):   2,  # bush -> vegetation
    (255, 0, 255):   1,  # concrete -> ground
    (255, 153, 204): 6,  # barrier -> obstacle
    (0, 204, 153):   4,  # puddle -> water
    (204, 153, 255): 4,  # mud -> water
    (170, 170, 170): 6,  # rubble -> obstacle
}

RELLIS_REMAP = {
    0:  0,  # void
    1:  2,  # grass
    3:  3,  # tree
    4:  5,  # sky
    5:  2,  # bush -> vegetation
    6:  1,  # concrete -> ground
    7:  6,  # obstacle
    9:  1,  # dirt
    15: 4,  # water
    17: 1,  # asphalt -> ground
    18: 4,  # mud -> water
    19: 6,  # vehicle -> obstacle
    33: 6,  # person -> obstacle
    36: 6,  # object -> obstacle
}

# get original RUGD labels from source
RUGD_SRC = "data/RugD/RUGD_annotations/RUGD_annotations"
files = [f for f in os.listdir(LBL_DIR) if f.startswith("rugd")]
print(f"Fixing {len(files)} RUGD labels...")

for i, fname in enumerate(files):
    # fname looks like rugd_creek_creek_00001.png
    # source file is at RUGD_SRC/creek/creek_00001.png
    parts = fname.replace("rugd_", "").replace(".png", "").split("_")
    scene = parts[0]
    orig_name = "_".join(parts[1:]) + ".png"
    src_path = os.path.join(RUGD_SRC, scene, orig_name)

    if not os.path.exists(src_path):
        print(f"  Missing: {src_path}")
        continue

    rgb = np.array(Image.open(src_path).convert("RGB"))
    class_map = np.zeros(rgb.shape[:2], dtype=np.uint8)

    for color, class_id in RUGD_COLOR_TO_UNIFIED.items():
        mask = np.all(rgb == color, axis=2)
        class_map[mask] = class_id

    Image.fromarray(class_map).save(os.path.join(LBL_DIR, fname))

    if i % 500 == 0:
        print(f"  Done: {i}/{len(files)}")

print("DONE ✅")
