import os
import numpy as np
from collections import Counter

BASE_DIR = "/home/lenovo/707-Drone/zjh/NEON_Hyperspectral-main/final_data_2020/RMNP/filtering/auto"

taxa_counter = Counter()
total = 0

for plot in os.listdir(BASE_DIR):
    plot_dir = os.path.join(BASE_DIR, plot)
    if not os.path.isdir(plot_dir):
        continue

    for fname in os.listdir(plot_dir):
        if not fname.endswith(".npz"):
            continue

        fpath = os.path.join(plot_dir, fname)
        data = np.load(fpath, allow_pickle=True)
        taxa = str(data["taxa"])
        taxa_counter[taxa] += 1
        total += 1

print("Total samples:", total)
print("Per-taxa counts:")
for k, v in taxa_counter.most_common():
    print(f"{k:6s} : {v}")
