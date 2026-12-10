"""Save CT slices for one patient with ground truth, RW-T, and RW-E overlaid."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from classical_compare import CT_ROOT, MASK_ROOT, read_mask, load_ct, slice_seed
from rw_methods import segment_patient

PATIENT = "R0204"
OUT = Path(r"D:\PROJECTS\2026-27\LUNG CANCER_RW-E_SEGMENTATION\results\figures")
# Lung window, width 1500 HU, level -600 HU.
WINDOW_LOW = -1350.0
WINDOW_HIGH = 150.0


def lung_gray(hu: np.ndarray) -> np.ndarray:
    return np.clip((hu - WINDOW_LOW) / (WINDOW_HIGH - WINDOW_LOW), 0.0, 1.0)


def tint(gray: np.ndarray, mask: np.ndarray, color: tuple[float, float, float], alpha: float) -> np.ndarray:
    rgb = np.dstack([gray, gray, gray])
    paint = mask.astype(bool)
    for channel, value in enumerate(color):
        rgb[..., channel] = np.where(paint, (1.0 - alpha) * rgb[..., channel] + alpha * value, rgb[..., channel])
    return rgb


def chosen_slices(gt: np.ndarray) -> list[int]:
    areas = gt.sum(axis=(1, 2))
    positive = np.flatnonzero(areas > 0)
    largest = int(np.argmax(areas))
    keep = positive[areas[positive] >= 0.25 * areas.max()]
    picks = sorted({int(keep[0]), largest, int(keep[-1])})
    return picks


def main() -> None:
    warnings.filterwarnings("ignore", message="The probability range is outside")
    gt = read_mask(MASK_ROOT / f"{PATIENT}.nii.gz")
    volume, spacing = load_ct(CT_ROOT / PATIENT)
    print(f"{PATIENT} CT {volume.shape} spacing {tuple(round(v, 3) for v in spacing)}", flush=True)
    rw_t_volume, rw_e_volume, shared = segment_patient(volume, gt, spacing)
    print(f"shared seed row {shared[0]} col {shared[1]}", flush=True)

    zz, yy, xx = np.nonzero(gt)
    cy, cx = int(round(yy.mean())), int(round(xx.mean()))
    half_y = int(round(100.0 / spacing[1]))
    half_x = int(round(100.0 / spacing[2]))
    y0, y1 = max(0, cy - half_y), min(gt.shape[1], cy + half_y)
    x0, x1 = max(0, cx - half_x), min(gt.shape[2], cx + half_x)

    slices = chosen_slices(gt)
    fig, axes = plt.subplots(len(slices), 4, figsize=(14, 3.6 * len(slices)), dpi=130)
    if len(slices) == 1:
        axes = np.array([axes])
    titles = ("CT", "Ground truth", "RW-T", "RW-E")
    for row, z in enumerate(slices):
        gray = lung_gray(volume[z, y0:y1, x0:x1])
        gt_crop = gt[z, y0:y1, x0:x1]
        rwt = rw_t_volume[z, y0:y1, x0:x1]
        rwe = rw_e_volume[z, y0:y1, x0:x1]
        panels = (
            np.dstack([gray, gray, gray]),
            tint(gray, gt_crop, (0.15, 0.85, 0.25), 0.45),
            tint(gray, rwt, (0.95, 0.25, 0.15), 0.40),
            tint(gray, rwe, (0.20, 0.45, 0.95), 0.40),
        )
        seed = slice_seed(gt[z], (cy, cx))
        for col, (panel, title) in enumerate(zip(panels, titles)):
            ax = axes[row, col]
            ax.imshow(panel, origin="upper")
            if col >= 2 and gt_crop.any():
                ax.contour(gt_crop.astype(float), levels=[0.5], colors=["#7CFF6B"], linewidths=1.1)
            if col == 0:
                ax.plot(seed[1] - x0, seed[0] - y0, marker="+", color="#ffe14a", markersize=10, markeredgewidth=1.6)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=12)
            if col == 0:
                ax.set_ylabel(f"slice {z}", fontsize=11)
        inter = int(np.logical_and(rwt, gt_crop).sum())
        denom = int(rwt.sum() + gt_crop.sum())
        dice = (2 * inter / denom) if denom else 0.0
        axes[row, 2].set_xlabel(f"slice Dice {dice:.3f}", fontsize=9)

    fig.legend(
        handles=[
            Patch(facecolor=(0.15, 0.85, 0.25), label="Ground truth"),
            Patch(facecolor=(0.95, 0.25, 0.15), label="RW-T"),
            Patch(facecolor=(0.20, 0.45, 0.95), label="RW-E"),
            plt.Line2D([0], [0], color="#7CFF6B", lw=1.4, label="Ground-truth outline"),
            plt.Line2D([0], [0], color="#ffe14a", marker="+", lw=0, markersize=8, label="Foreground click"),
        ],
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        f"{PATIENT}: lung window around the nodule. Green outline on RW-T and RW-E is the ground truth.",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{PATIENT}_rw_vs_groundtruth.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
