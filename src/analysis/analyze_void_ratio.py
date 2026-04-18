import os
import numpy as np
from PIL import Image
import random

LBL_DIR = "data/combined/labels"
files = random.sample(os.listdir(LBL_DIR), 200)

void_total = 0
all_total = 0

for fname in files:
    arr = np.array(Image.open(os.path.join(LBL_DIR, fname)))
    void_total += np.sum(arr == 0)
    all_total += arr.size

print(f"Void pixels: {100 * void_total / all_total:.1f}%")
print(f"Non-void pixels: {100 * (1 - void_total/all_total):.1f}%")
