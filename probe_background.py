"""Find a background-seed setting whose mask follows the nodule on one slice."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.ndimage import binary_dilation, label

from classical_compare import CT_ROOT, MASK_ROOT, WINDOW_RADIUS_MM, crop_bounds, load_ct, read_mask, slice_seed
from rw_methods import auto_contrast
from skimage.segmentation import random_walker
from try_background_seeds import PATIENTS, ray_exits

BETAS = (10.0, 30.0, 90.0)
THRESHOLDS = (0.15, 0.25, 0.35, 0.5, 0.65)


def distances(foreground: tuple[int, int], points: list[tuple[int, int]], spacing_yx: tuple[float, float]) -> list[float]:
    sy, sx = spacing_yx
    return [
        float(np.hypot((y - foreground[0]) * sy, (x - foreground[1]) * sx))
        for y, x in points
    ]


def push(foreground: tuple[int, int], point: tuple[int, int], spacing_yx: tuple[float, float], extra_mm: float) -> tuple[int, int]:
    sy, sx = spacing_yx
    dist = max(distances(foreground, [point], spacing_yx)[0], 1.0)
    scale = (dist + extra_mm) / dist
    y = int(round(foreground[0] + (point[0] - foreground[0]) * scale))
    x = int(round(foreground[1] + (point[1] - foreground[1]) * scale))
    return y, x


def probabilities(hu: np.ndarray, foreground: tuple[int, int], backgrounds: list[tuple[int, int]], beta: float) -> np.ndarray:
    data = auto_contrast(hu)
    markers = np.zeros(hu.shape, dtype=np.int32)
    markers[foreground] = 1
    for y, x in backgrounds:
        if (y, x) != foreground and 0 <= y < hu.shape[0] and 0 <= x < hu.shape[1]:
            markers[y, x] = 2
    if not np.any(markers == 2):
        markers[0, 0] = 2
    return np.clip(
        random_walker(data, markers, beta=beta, mode="cg_j", return_full_prob=True)[0],
        0.0,
        1.0,
    )


def dice_of(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float, int]:
    inter = int(np.logical_and(pred, gt).sum())
    ps, gs = int(pred.sum()), int(gt.sum())
    score = (2.0 * inter / (ps + gs)) if (ps + gs) else 0.0
    return score, (inter / gs if gs else 0.0), (inter / ps if ps else 0.0), ps


def contrast_of(mask: np.ndarray, hu: np.ndarray, foreground: tuple[int, int]) -> float:
    labels, _ = label(mask)
    component_id = labels[foreground]
    if component_id == 0:
        return -1e9
    component = labels == component_id
    area = int(component.sum())
    if area < 30 or area > 0.45 * component.size:
        return -1e9
    border = np.concatenate([component[0], component[-1], component[:, 0], component[:, -1]])
    if float(border.mean()) > 0.2:
        return -1e9
    rim = binary_dilation(component, iterations=4) & ~component
    if int(rim.sum()) < 10:
        return -1e9
    return float(hu[component].mean() - hu[rim].mean())


def main() -> None:
    warnings.filterwarnings("ignore", message="The probability range is outside")
    for patient in PATIENTS:
        gt = read_mask(MASK_ROOT / f"{patient}.nii.gz")
        volume, spacing = load_ct(CT_ROOT / patient)
        z = int(np.argmax(gt.sum(axis=(1, 2))))
        radius = max(8, int(round(WINDOW_RADIUS_MM / spacing[2])))
        foreground = slice_seed(gt[z], (0, 0))
        y0, y1, x0, x1 = crop_bounds(gt.shape[1], gt.shape[2], foreground[0], foreground[1], radius)
        crop = volume[z, y0:y1, x0:x1]
        local_fg = (foreground[0] - y0, foreground[1] - x0)
        gt_crop = gt[z, y0:y1, x0:x1]
        spacing_yx = (spacing[1], spacing[2])
        exits = ray_exits(crop, local_fg, spacing_yx)
        dist = distances(local_fg, exits, spacing_yx) if exits else []
        dist_txt = "none" if not dist else f"min {min(dist):.0f} med {float(np.median(dist)):.0f} max {max(dist):.0f} n {len(dist)}"
        print(f"\n{patient} slice {z} gt_px {int(gt_crop.sum())} exit_mm {dist_txt}", flush=True)
        if not exits:
            continue
        pushed = []
        for point in exits:
            y, x = push(local_fg, point, spacing_yx, 12.0)
            if 0 <= y < crop.shape[0] and 0 <= x < crop.shape[1]:
                pushed.append((y, x))
        setups = {
            "exits": exits,
            "exits_plus12": pushed or exits,
            "four_far": sorted(exits, key=lambda p: distances(local_fg, [p], spacing_yx)[0])[-4:],
        }
        for setup, seeds in setups.items():
            for beta in BETAS:
                prob = probabilities(crop, local_fg, seeds, beta)
                inside = prob[gt_crop]
                outside = prob[~gt_crop]
                best = (-1.0, 0.0, 0.0, 0.0, 0)
                blind_best = (-1e9, 0.0, 0.0, 0.0, 0.0, 0)
                for threshold in THRESHOLDS:
                    mask = prob >= threshold
                    score, sens, prec, pixels = dice_of(mask, gt_crop)
                    if score > best[0]:
                        best = (score, threshold, sens, prec, pixels)
                    quality = contrast_of(mask, crop, local_fg)
                    if quality > blind_best[0]:
                        blind_best = (quality, score, threshold, sens, prec, pixels)
                print(
                    f"  {setup:12} beta {beta:4.0f}  "
                    f"P(in) {np.median(inside):.2f}/{inside.mean():.2f}  "
                    f"P(out) {np.median(outside):.2f}  "
                    f"bestDice {best[0]:.3f} at t {best[1]:.2f} sens {best[2]:.2f} prec {best[3]:.2f} px {best[4]}  "
                    f"blind t {blind_best[2]:.2f} dice {blind_best[1]:.3f} contrast {blind_best[0]:.0f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
