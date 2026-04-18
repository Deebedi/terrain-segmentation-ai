import os
import numpy as np
from PIL import Image
import random

LBL_DIR = "data\combined\labels"
files = [f for f in os.listdir(LBL_DIR) if f.startswith("rugd")]
sample = random.sample(files, 10)

for fname in sample:
    arr = np.array(Image.open(os.path.join(LBL_DIR, fname)))
    unique, counts = np.unique(arr, return_counts=True)
    total = arr.size
    breakdown = {int(u): f"{100*c/total:.0f}%" for u, c in zip(unique, counts)}
    print(f"{fname[:35]} -> {breakdown}")
