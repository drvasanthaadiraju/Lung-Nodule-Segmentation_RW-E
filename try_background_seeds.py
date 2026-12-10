"""Compare background-click placements on the largest nodule slice.

The foreground click stays the ground-truth centroid. Each strategy changes
only the background click. Dice is reported against the ground truth; the
selection score does not look at the ground truth.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, label

from classical_compare import CT_ROOT, MASK_ROOT, WINDOW_RADIUS_MM, crop_bounds, load_ct, read_mask, slice_seed
from rw_methods import auto_contrast, background_seed, PROB_THRESHOLD
from skimage.segmentation import random_walker

PATIENTS = ("QIN-LSC-0009", "R0004", "R0144", "R0204")
OUT = Path(r"D:\PROJECTS\2026-27\LUNG CANCER_RW-E_SEGMENTATION\results\figures")
BETA = 30.0


def walk(hu: np.ndarray, foreground: tuple[int, int], backgrounds: list[tuple[int, int]]) -> np.ndarray:
    data = auto_contrast(hu)
    markers = np.zeros(hu.shape, dtype=np.int32)
    markers[foreground] = 1
    for y, x in backgrounds:
        if (y, x) != foreground and 0 <= y < hu.shape[0] and 0 <= x < hu.shape[1]:
            markers[y, x] = 2
    if not np.any(markers == 2):
        markers[0, 0] = 2
    probabilities = random_walker(data, markers, beta=BETA, mode="cg_j", return_full_prob=True)
    return np.clip(probabilities[0], 0.0, 1.0) >= PROB_THRESHOLD


def ray_exits(hu: np.ndarray, foreground: tuple[int, int], spacing_yx: tuple[float, float], n_angles: int = 16) -> list[tuple[int, int]]:
    """First aerated-lung pixel beyond the soft-tissue nodule, one per direction."""
    sy, sx = spacing_yx
    height, width = hu.shape
    exits = []
    for k in range(n_angles):
        angle = 2.0 * np.pi * k / n_angles
        seen_soft = False
        lung_run = 0
        found = None
        for dist in np.arange(3.0, 65.0, 1.0):
            y = int(round(foreground[0] + np.sin(angle) * dist / sy))
            x = int(round(foreground[1] + np.cos(angle) * dist / sx))
            if y < 0 or y >= height or x < 0 or x >= width:
                break
            value = float(hu[y, x])
            if value > -200.0:
                seen_soft = True
                lung_run = 0
            if value < -500.0:
                lung_run += 1
            else:
                lung_run = 0
            if seen_soft and lung_run >= 3:
                found = (y, x)
                break
        if found is not None:
            exits.append(found)
    return exits


def closest(foreground: tuple[int, int], points: list[tuple[int, int]]) -> tuple[int, int]:
    return min(points, key=lambda p: (p[0] - foreground[0]) ** 2 + (p[1] - foreground[1]) ** 2)


def nodule_score(mask: np.ndarray, hu: np.ndarray, foreground: tuple[int, int]) -> float:
    """Prefer a compact region that contains the click and is brighter than its rim.

    Flooded windows and tiny specks score as failures. The ground truth is not used.
    """
    labels, _ = label(mask)
    component_id = labels[foreground]
    if component_id == 0:
        return -1e9
    component = labels == component_id
    area = int(component.sum())
    if area < 30 or area > 0.35 * component.size:
        return -1e9
    border = np.concatenate([component[0], component[-1], component[:, 0], component[:, -1]])
    if border.mean() > 0.25:
        return -1e9
    rim = binary_dilation(component, iterations=3) & ~component
    if int(rim.sum()) < 10:
        return -1e9
    return float(hu[component].mean() - hu[rim].mean())


def dice(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    inter = int(np.logical_and(pred, gt).sum())
    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())
    denom = pred_sum + gt_sum
    score = (2.0 * inter / denom) if denom else 0.0
    sens = inter / gt_sum if gt_sum else 0.0
    prec = inter / pred_sum if pred_sum else 0.0
    return score, sens, prec


def strategies(crop: np.ndarray, foreground: tuple[int, int], spacing_yx: tuple[float, float]) -> dict[str, list[tuple[int, int]]]:
    exits = ray_exits(crop, foreground, spacing_yx)
    named: dict[str, list[tuple[int, int]]] = {
        "air_near": [background_seed(crop, foreground)],
    }
    if exits:
        named["closest_exit"] = [closest(foreground, exits)]
        named["all_exits"] = exits
    return named


def tint(gray: np.ndarray, mask: np.ndarray, color: tuple[float, float, float]) -> np.ndarray:
    rgb = np.dstack([gray, gray, gray])
    for channel, value in enumerate(color):
        rgb[..., channel] = np.where(mask, 0.55 * rgb[..., channel] + 0.45 * value, rgb[..., channel])
    return rgb


def main() -> None:
    warnings.filterwarnings("ignore", message="The probability range is outside")
    records = []
    panels = []
    for patient in PATIENTS:
        gt = read_mask(MASK_ROOT / f"{patient}.nii.gz")
        volume, spacing = load_ct(CT_ROOT / patient)
        areas = gt.sum(axis=(1, 2))
        z = int(np.argmax(areas))
        radius = max(8, int(round(WINDOW_RADIUS_MM / spacing[2])))
        foreground = slice_seed(gt[z], (int(gt.shape[1] // 2), int(gt.shape[2] // 2)))
        y0, y1, x0, x1 = crop_bounds(gt.shape[1], gt.shape[2], foreground[0], foreground[1], radius)
        crop = volume[z, y0:y1, x0:x1]
        local_fg = (foreground[0] - y0, foreground[1] - x0)
        gt_crop = gt[z, y0:y1, x0:x1]
        named = strategies(crop, local_fg, (spacing[1], spacing[2]))
        masks = {}
        scores = {}
        for name, seeds in named.items():
            mask = walk(crop, local_fg, seeds)
            masks[name] = mask
            score, sens, prec = dice(mask, gt_crop)
            quality = nodule_score(mask, crop, local_fg)
            scores[name] = quality
            records.append((patient, z, name, len(seeds), score, sens, prec, int(mask.sum()), quality))
            print(
                f"{patient} slice {z} {name:14} seeds {len(seeds):2}  "
                f"Dice {score:.3f}  sens {sens:.3f}  prec {prec:.3f}  "
                f"px {int(mask.sum()):6}  score {quality:.1f}",
                flush=True,
            )
        finite = {name: value for name, value in scores.items() if value > -1e8}
        chosen = max(finite, key=finite.get) if finite else "air_near"
        print(f"  chosen by contrast score: {chosen}", flush=True)
        gray = np.clip((crop + 1350.0) / 1500.0, 0.0, 1.0)
        show = ["air_near", "closest_exit", "all_exits"]
        panels.append((patient, z, gray, gt_crop, local_fg, masks, show, chosen))

    print("\npatient slice strategy seeds dice sens prec pixels score")
    for row in records:
        print(" ".join(str(item) for item in row))

    fig, axes = plt.subplots(len(panels), 4, figsize=(12, 3.1 * len(panels)), dpi=120)
    for row, (patient, z, gray, gt_crop, local_fg, masks, show, chosen) in enumerate(panels):
        columns = [("Ground truth", gt_crop, (0.15, 0.85, 0.25))]
        for name in show:
            if name in masks:
                columns.append((name, masks[name], (0.95, 0.25, 0.15)))
        while len(columns) < 4:
            columns.append(("", np.zeros_like(gt_crop), (0, 0, 0)))
        for col, (title, mask, color) in enumerate(columns):
            ax = axes[row, col]
            ax.imshow(tint(gray, mask, color), origin="upper")
            if col > 0 and gt_crop.any():
                ax.contour(gt_crop.astype(float), levels=[0.5], colors=["#7CFF6B"], linewidths=0.9)
            ax.plot(local_fg[1], local_fg[0], "+", color="#ffe14a", markersize=8, markeredgewidth=1.4)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(f"{patient}\nslice {z}", fontsize=8)
            if title in masks or title == "Ground truth":
                if title != "Ground truth" and title in masks:
                    score, _, _ = dice(masks[title], gt_crop)
                    mark = "  selected" if title == chosen else ""
                    ax.set_xlabel(f"Dice {score:.3f}{mark}", fontsize=8)
    fig.suptitle("Background click comparison. Green line is the ground truth. Yellow cross is the foreground click.")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "background_seed_comparison.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
