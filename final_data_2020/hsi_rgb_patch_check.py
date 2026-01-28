import os
import h5py
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
from rasterio.windows import Window

# =========================
# 基本配置（你只关心这里）
# =========================
BASE_DIR = "final_data_2020/RMNP"
CSV_PATH = os.path.join(BASE_DIR, "RMNP_woody_vegetation.csv")
HS_DIR = os.path.join(BASE_DIR, "HS")
RGB_DIR = os.path.join(BASE_DIR, "RGB")
OUT_DIR = "patch_check_outputs"

PATCH_SIZE = 32      # 半径 -> 64x64
NUM_SAMPLES = 5      # 输出几张图

os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# 工具函数
# =========================

def find_covering_rgb(rgb_dir, x, y):
    for fn in os.listdir(rgb_dir):
        if not fn.endswith(".tif"):
            continue
        path = os.path.join(rgb_dir, fn)
        try:
            with rasterio.open(path) as ds:
                if ds.bounds.left <= x <= ds.bounds.right and \
                   ds.bounds.bottom <= y <= ds.bounds.top:
                    return path
        except:
            continue
    return None


def extract_rgb_patch(rgb_path, x, y):
    with rasterio.open(rgb_path) as ds:
        row, col = ds.index(x, y)
        window = Window(
            col - PATCH_SIZE, row - PATCH_SIZE,
            PATCH_SIZE * 2, PATCH_SIZE * 2
        )
        patch = ds.read([1, 2, 3], window=window)
        patch = np.transpose(patch, (1, 2, 0))
        patch = np.clip(patch / 255.0, 0, 1)
        return patch


def decode_map_info(ds):
    v = ds[()]
    if isinstance(v, bytes):
        s = v.decode("utf-8")
        return [x.strip() for x in s.split(",")]
    if isinstance(v, str):
        return [x.strip() for x in v.split(",")]
    out = []
    for item in v:
        if isinstance(item, bytes):
            out.append(item.decode("utf-8"))
        else:
            out.append(str(item))
    if len(out) == 1 and "," in out[0]:
        return [x.strip() for x in out[0].split(",")]
    return out


def find_first_3d_dataset(h5file, root):
    found = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim == 3:
            found.append((name, obj))

    h5file[root].visititems(visitor)

    if not found:
        return None

    found.sort(key=lambda x: ("Reflectance_Data" not in x[0], len(x[0])))
    return found[0][1]


def extract_hsi_patch(hsi_path, x, y):
    with h5py.File(hsi_path, "r") as f:
        site = "RMNP" if "RMNP" in f else list(f.keys())[0]

        cube = find_first_3d_dataset(f, f"{site}/Reflectance")
        if cube is None:
            raise RuntimeError("未找到 3D HSI 数据集")

        map_info_ds = f[f"{site}/Reflectance/Metadata/Coordinate_System/Map_Info"]
        map_info = decode_map_info(map_info_ds)

        ul_x = float(map_info[3])
        ul_y = float(map_info[4])
        px  = float(map_info[5])
        py  = float(map_info[6])

        col = int((x - ul_x) / px)
        row = int((ul_y - y) / py)

        r0, r1 = row - PATCH_SIZE, row + PATCH_SIZE
        c0, c1 = col - PATCH_SIZE, col + PATCH_SIZE

        if r0 < 0 or c0 < 0 or r1 > cube.shape[0] or c1 > cube.shape[1]:
            raise ValueError("Patch 越界")

        patch = cube[r0:r1, c0:c1, :]

        b = patch.shape[2]
        band_b = min(20, b - 1)
        band_g = min(35, b - 1)
        band_r = min(50, b - 1)

        rgb = np.stack(
            [patch[:, :, band_r], patch[:, :, band_g], patch[:, :, band_b]],
            axis=-1
        ).astype(np.float32)

        rgb -= np.nanmin(rgb)
        rgb /= (np.nanmax(rgb) + 1e-6)

        return rgb


# =========================
# 主流程
# =========================

def main():
    df = pd.read_csv(CSV_PATH).sample(frac=1, random_state=0).reset_index(drop=True)

    saved = 0
    for idx, row in df.iterrows():
        x = row["easting_tree"]
        y = row["northing_tree"]
        taxon = row["taxonID"]

        rgb_file = find_covering_rgb(RGB_DIR, x, y)
        if rgb_file is None:
            continue

        hsi_files = [f for f in os.listdir(HS_DIR) if f.endswith(".h5")]
        if not hsi_files:
            print("没有 HSI 文件")
            return

        hsi_file = os.path.join(HS_DIR, hsi_files[0])

        try:
            hsi_rgb = extract_hsi_patch(hsi_file, x, y)
            rgb = extract_rgb_patch(rgb_file, x, y)
        except Exception as e:
            print(f"[跳过] tree {idx}: {e}")
            continue

        fig, axs = plt.subplots(1, 2, figsize=(8, 4))
        axs[0].imshow(hsi_rgb)
        axs[0].set_title("HSI pseudo-RGB")
        axs[0].axis("off")

        axs[1].imshow(rgb)
        axs[1].set_title("True RGB")
        axs[1].axis("off")

        plt.suptitle(f"Tree {idx} | {taxon}")
        out = os.path.join(OUT_DIR, f"tree_{saved}.png")
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        plt.close()

        print(f"[OK] saved {out}")

        saved += 1
        if saved >= NUM_SAMPLES:
            break


if __name__ == "__main__":
    main()
