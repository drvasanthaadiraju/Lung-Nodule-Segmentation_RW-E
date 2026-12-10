"""Largest nodule slice for four patients: CT, ground truth, RW-T, and RW-E."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from classical_compare import CT_ROOT, MASK_ROOT, crop_bounds, load_ct, read_mask
from rw_methods import outer_lung_seeds, segment_patient
from try_background_seeds import PATIENTS

OUT = Path(r"D:\PROJECTS\2026-27\LUNG CANCER_RW-E_SEGMENTATION\results\figures")


def slice_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = int(np.logical_and(pred, gt).sum())
    denom = int(pred.sum() + gt.sum())
    return 2 * inter / denom if denom else 0.0


def tint(gray: np.ndarray, mask: np.ndarray, color: tuple[float, float, float]) -> np.ndarray:
    rgb = np.dstack([gray, gray, gray])
    for channel, value in enumerate(color):
        rgb[..., channel] = np.where(mask, 0.55 * rgb[..., channel] + 0.45 * value, rgb[..., channel])
    return rgb


def main() -> None:
    warnings.filterwarnings("ignore", message="The probability range is outside")
    fig, axes = plt.subplots(len(PATIENTS), 4, figsize=(12.5, 3.1 * len(PATIENTS)), dpi=120)
    titles = ("CT", "Ground truth", "RW-T", "RW-E")
    for row, patient in enumerate(PATIENTS):
        gt = read_mask(MASK_ROOT / f"{patient}.nii.gz")
        volume, spacing = load_ct(CT_ROOT / patient)
        print(f"{patient} segmenting", flush=True)
        rw_t_volume, rw_e_volume, shared = segment_patient(volume, gt, spacing)
        z = int(np.argmax(gt.sum(axis=(1, 2))))
        yy, xx = np.nonzero(gt[z])
        cy, cx = int(round(yy.mean())), int(round(xx.mean()))
        half_y = int(round(100.0 / spacing[1]))
        half_x = int(round(100.0 / spacing[2]))
        y0, y1 = max(0, cy - half_y), min(gt.shape[1], cy + half_y)
        x0, x1 = max(0, cx - half_x), min(gt.shape[2], cx + half_x)
        gray = np.clip((volume[z, y0:y1, x0:x1] + 1350.0) / 1500.0, 0, 1)
        gt_c = gt[z, y0:y1, x0:x1]
        rwt_c = rw_t_volume[z, y0:y1, x0:x1]
        rwe_c = rw_e_volume[z, y0:y1, x0:x1]
        rwt_dice = slice_dice(rwt_c, gt_c)
        rwe_dice = slice_dice(rwe_c, gt_c)
        seeds = outer_lung_seeds(volume[z, y0:y1, x0:x1], (cy - y0, cx - x0), (spacing[1], spacing[2]))
        print(f"  slice {z}  RW-T Dice {rwt_dice:.3f}  RW-E Dice {rwe_dice:.3f}", flush=True)
        images = (
            np.dstack([gray, gray, gray]),
            tint(gray, gt_c, (0.15, 0.85, 0.25)),
            tint(gray, rwt_c, (0.95, 0.25, 0.15)),
            tint(gray, rwe_c, (0.20, 0.45, 0.95)),
        )
        for col, image in enumerate(images):
            ax = axes[row, col]
            ax.imshow(image, origin="upper")
            if col >= 2 and gt_c.any():
                ax.contour(gt_c.astype(float), levels=[0.5], colors=["#7CFF6B"], linewidths=0.9)
            if col == 0:
                ax.plot(cx - x0, cy - y0, "+", color="#ffe14a", markersize=9, markeredgewidth=1.5)
                for sy, sx in seeds:
                    ax.plot(sx, sy, "o", color="#4aa3ff", markersize=3)
            if col == 3:
                ax.plot(shared[1] - x0, shared[0] - y0, "x", color="#ffe14a", markersize=7, markeredgewidth=1.4)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col])
            if col == 0:
                ax.set_ylabel(f"{patient}\nslice {z}", fontsize=8)
            if col == 2:
                ax.set_xlabel(f"Dice {rwt_dice:.3f}", fontsize=8)
            if col == 3:
                ax.set_xlabel(f"Dice {rwe_dice:.3f}", fontsize=8)
    fig.suptitle(
        "Blue dots are the RW-T lung clicks. Yellow + is the slice click. Yellow x is the shared RW-E click. Green line is the ground truth."
    )
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "background_lung_ring.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
