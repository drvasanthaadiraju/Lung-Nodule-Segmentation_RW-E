"""RW-T and RW-E, following the manuscript pseudocode and flowchart.

RW-T
    One foreground click inside the nodule and one background click in the
    exterior of the lung. Random walk, then a threshold on the foreground
    probability. The manuscript never names the threshold; 0.5 is used.

RW-E
    1. Run RW-T on every nodule slice.
    2. Ensemble = intersection of those masks, the common region described
       in the paper. If the strict intersection is empty, the pixels that
       belong to the largest number of slices are used.
    3. Draw one foreground click inside that common region.
    4. Run RW-T again on every nodule slice with that same click.

The original manual clicks were lost. On the first pass the foreground click
is the ground-truth centroid of that slice. The background clicks are a ring
in aerated lung 12 mm outside the nodule: one distant air pixel flooded the
window, and the ring is the placement that follows the nodule edge. The
threshold is chosen from that edge, because 0.5 kept only the click.
Contrast is a 1st-to-99th percentile stretch, in place of the unnamed
ITK-SNAP auto-contrast setting.
"""

from __future__ import annotations

import argparse
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, label
from skimage.segmentation import random_walker

from classical_compare import (
    CT_ROOT,
    MASK_ROOT,
    OUT_DIR,
    WINDOW_RADIUS_MM,
    crop_bounds,
    load_ct,
    metrics,
    read_mask,
    slice_seed,
    summarise,
)

PROB_THRESHOLD = 0.5
AIR_HU = -700.0
RNG_SEED = 0
# One air pixel leaves the walk almost uniform. A ring of lung clicks just
# outside the nodule makes the probability fall across the nodule edge, and
# that edge sits near 0.15 rather than at 0.5. Beta 90 keeps the cut on the
# intensity edge; beta 30 was the single-air-seed setting.
SEED_BETA = 90.0
EXIT_EXTRA_MM = 12.0
N_RAYS = 16
THRESHOLD_GRID = (0.65, 0.50, 0.35, 0.25, 0.15)


def auto_contrast(hu: np.ndarray) -> np.ndarray:
    low, high = np.percentile(hu, [1, 99])
    if high <= low:
        high = low + 1.0
    scaled = (hu.astype(np.float64) - low) / (high - low)
    return np.clip(scaled, 0.0, 1.0)


def background_seed(hu: np.ndarray, foreground: tuple[int, int]) -> tuple[int, int]:
    """One click in the uninfected lung, the outer seed in the RW-T paper.

    The nearest air pixel at least 10 pixels from the nodule click is used.
    A pixel on the window border is used when the window contains no air.
    """
    yy, xx = np.ogrid[: hu.shape[0], : hu.shape[1]]
    distance = (yy - foreground[0]) ** 2 + (xx - foreground[1]) ** 2
    air = (hu < AIR_HU) & (distance >= 10 ** 2)
    ys, xs = np.nonzero(air)
    if len(ys) == 0:
        if foreground != (0, 0):
            return 0, 0
        return hu.shape[0] - 1, hu.shape[1] - 1
    nearest = int(np.argmin((ys - foreground[0]) ** 2 + (xs - foreground[1]) ** 2))
    return int(ys[nearest]), int(xs[nearest])


def ray_exits(
    hu: np.ndarray, foreground: tuple[int, int], spacing_yx: tuple[float, float], n_angles: int = N_RAYS
) -> list[tuple[int, int]]:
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
            lung_run = lung_run + 1 if value < -500.0 else 0
            if seen_soft and lung_run >= 3:
                found = (y, x)
                break
        if found is not None:
            exits.append(found)
    return exits


def _push_seed(
    foreground: tuple[int, int],
    point: tuple[int, int],
    spacing_yx: tuple[float, float],
    extra_mm: float,
    shape: tuple[int, int],
) -> tuple[int, int] | None:
    sy, sx = spacing_yx
    dist = max(float(np.hypot((point[0] - foreground[0]) * sy, (point[1] - foreground[1]) * sx)), 1.0)
    scale = (dist + extra_mm) / dist
    y = int(round(foreground[0] + (point[0] - foreground[0]) * scale))
    x = int(round(foreground[1] + (point[1] - foreground[1]) * scale))
    y = min(max(y, 0), shape[0] - 1)
    x = min(max(x, 0), shape[1] - 1)
    if (y, x) == foreground:
        return None
    return y, x


def outer_lung_seeds(
    hu: np.ndarray, foreground: tuple[int, int], spacing_yx: tuple[float, float]
) -> list[tuple[int, int]]:
    """Background clicks in aerated lung, 12 mm beyond the nodule edge.

    Sixteen rays leave the foreground click. Each seed is the lung pixel just
    outside the soft-tissue nodule, stepped further into the lung so the click
    is not sitting on the boundary itself.
    """
    seeds = []
    for exit_point in ray_exits(hu, foreground, spacing_yx):
        pushed = _push_seed(foreground, exit_point, spacing_yx, EXIT_EXTRA_MM, hu.shape)
        if pushed is not None:
            seeds.append(pushed)
    if seeds:
        return list(dict.fromkeys(seeds))
    return [background_seed(hu, foreground)]


def _seed_component(mask: np.ndarray, foreground: tuple[int, int]) -> np.ndarray:
    labels, _ = label(mask, structure=np.ones((3, 3), dtype=int))
    component_id = int(labels[foreground])
    if component_id == 0:
        return np.zeros(mask.shape, dtype=bool)
    return labels == component_id


def _region_contrast(mask: np.ndarray, hu: np.ndarray, foreground: tuple[int, int]) -> float:
    """How much brighter the click's region is than the lung on its rim.

    Flooded windows and empty results score as failures. The ground-truth
    mask is not used.
    """
    component = _seed_component(mask, foreground)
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


def rw_t_slice(
    hu: np.ndarray, foreground: tuple[int, int], radius: int, spacing_yx: tuple[float, float]
) -> np.ndarray:
    """RW-T on a fixed window around the foreground click, pasted back onto the slice.

    The window is 140 mm across. Solving the random walk on the whole 512x512
    slice is the same algorithm, but it is too slow for the 40-patient run.
    """
    y0, y1, x0, x1 = crop_bounds(hu.shape[0], hu.shape[1], foreground[0], foreground[1], radius)
    crop = hu[y0:y1, x0:x1]
    local_foreground = (foreground[0] - y0, foreground[1] - x0)
    backgrounds = outer_lung_seeds(crop, local_foreground, spacing_yx)
    local = rw_t(crop, local_foreground, backgrounds)
    full = np.zeros(hu.shape, dtype=bool)
    full[y0:y1, x0:x1] = local
    return full


def rw_t(
    hu: np.ndarray, foreground: tuple[int, int], backgrounds: list[tuple[int, int]]
) -> np.ndarray:
    """Random walk, then the threshold whose region matches the nodule edge.

    Several background clicks sit in the lung outside the nodule. The
    threshold is the one whose region contains the foreground click, stays
    inside the window, and is brightest relative to the lung on its rim.
    """
    data = auto_contrast(hu)
    markers = np.zeros(hu.shape, dtype=np.int32)
    markers[foreground] = 1
    for y, x in backgrounds:
        if (y, x) != foreground and 0 <= y < hu.shape[0] and 0 <= x < hu.shape[1]:
            markers[y, x] = 2
    if not np.any(markers == 2):
        markers[0, 0] = 2
    probabilities = random_walker(data, markers, beta=SEED_BETA, mode="cg_j", return_full_prob=True)
    foreground_prob = np.clip(probabilities[0], 0.0, 1.0)
    best_mask = _seed_component(foreground_prob >= 0.15, foreground)
    best_score = -1e9
    for threshold in THRESHOLD_GRID:
        mask = foreground_prob >= threshold
        score = _region_contrast(mask, hu, foreground)
        # A lower threshold is kept only when the rim contrast actually rises.
        # That stops a small gain in area from leaking into the chest wall.
        if score > best_score + 20.0:
            best_score = score
            best_mask = _seed_component(mask, foreground)
    return best_mask


def common_region(masks: list[np.ndarray]) -> np.ndarray:
    count = np.zeros(masks[0].shape, dtype=np.uint16)
    for mask in masks:
        count += mask.astype(np.uint16)
    common = count == len(masks)
    if not common.any():
        common = count == count.max()
    return common


def common_foreground(common: np.ndarray) -> tuple[int, int]:
    ys, xs = np.nonzero(common)
    rng = np.random.default_rng(RNG_SEED)
    k = int(rng.integers(0, len(ys)))
    return int(ys[k]), int(xs[k])


def segment_patient(
    volume: np.ndarray, gt: np.ndarray, spacing: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    nodule_slices = [z for z in range(volume.shape[0]) if gt[z].any()]
    if not nodule_slices:
        raise ValueError("ground truth has no nodule voxels")
    radius = max(8, int(round(WINDOW_RADIUS_MM / spacing[2])))
    spacing_yx = (spacing[1], spacing[2])
    zz, yy, xx = np.nonzero(gt)
    fallback = (int(round(yy.mean())), int(round(xx.mean())))
    rw_t_volume = np.zeros_like(gt)
    first_masks = []
    for z in nodule_slices:
        foreground = slice_seed(gt[z], fallback)
        mask = rw_t_slice(volume[z], foreground, radius, spacing_yx)
        rw_t_volume[z] = mask
        first_masks.append(mask)

    common = common_region(first_masks)
    shared_foreground = common_foreground(common)
    rw_e_volume = np.zeros_like(gt)
    for z in nodule_slices:
        rw_e_volume[z] = rw_t_slice(volume[z], shared_foreground, radius, spacing_yx)
    return rw_t_volume, rw_e_volume, shared_foreground


def main() -> None:
    warnings.filterwarnings("ignore", message="The probability range is outside")
    parser = argparse.ArgumentParser()
    parser.add_argument("--patients", nargs="*", default=None)
    parser.add_argument("--resume", action="store_true", help="Skip patients already saved in rw_metrics.csv")
    args = parser.parse_args()
    mask_paths = sorted(MASK_ROOT.glob("*.nii.gz"))
    if args.patients:
        wanted = set(args.patients)
        mask_paths = [path for path in mask_paths if path.name.replace(".nii.gz", "") in wanted]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    detail_path = OUT_DIR / "rw_metrics.csv"
    summary_path = OUT_DIR / "rw_summary.csv"
    if args.resume and detail_path.exists():
        previous = pd.read_csv(detail_path)
        finished = set(
            previous.loc[
                previous["status"].eq("ok") & previous["method"].eq("RW-E"),
                "patient_id",
            ].astype(str)
        )
        rows = previous.to_dict("records")
        mask_paths = [
            path for path in mask_paths if path.name.replace(".nii.gz", "") not in finished
        ]
        print(f"Resuming: {len(finished)} patients already saved, {len(mask_paths)} left", flush=True)

    def save_tables() -> None:
        detail = pd.DataFrame(rows)
        detail.to_csv(detail_path, index=False)
        ok = detail[detail["status"] == "ok"] if "status" in detail.columns else detail
        summary = summarise(ok) if len(ok) else pd.DataFrame()
        summary.to_csv(summary_path, index=False)

    for index, mask_path in enumerate(mask_paths, start=1):
        patient_id = mask_path.name.replace(".nii.gz", "")
        print(f"[{index}/{len(mask_paths)}] {patient_id}", flush=True)
        try:
            gt = read_mask(mask_path)
            volume, spacing = load_ct(CT_ROOT / patient_id)
            if volume.shape != gt.shape:
                print(f"  shape mismatch CT {volume.shape} mask {gt.shape}", flush=True)
                rows.append({"patient_id": patient_id, "method": "load", "status": "shape mismatch"})
                save_tables()
                continue
            rw_t_volume, rw_e_volume, shared = segment_patient(volume, gt, spacing)
            for method, pred in (("RW-T", rw_t_volume), ("RW-E", rw_e_volume)):
                row = metrics(pred, gt, spacing)
                row.update(
                    {
                        "patient_id": patient_id,
                        "method": method,
                        "status": "ok",
                        "common_seed_row": shared[0],
                        "common_seed_col": shared[1],
                    }
                )
                rows.append(row)
                print(
                    f"  {method:5} Dice {row['dice']:.3f}  IoU {row['iou']:.3f}  "
                    f"HD95 {row['hd95_mm']:.2f} mm",
                    flush=True,
                )
            overlap = metrics(rw_e_volume, rw_t_volume, spacing)
            rows.append(
                {
                    "patient_id": patient_id,
                    "method": "RW-E_vs_RW-T",
                    "status": "ok",
                    "dice": overlap["dice"],
                    "iou": overlap["iou"],
                    "hd95_mm": overlap["hd95_mm"],
                    "common_seed_row": shared[0],
                    "common_seed_col": shared[1],
                }
            )
            print(f"  overlap RW-E vs RW-T Dice {overlap['dice']:.3f}", flush=True)
        except Exception:
            traceback.print_exc()
            rows.append({"patient_id": patient_id, "method": "load", "status": "failed"})
        save_tables()

    save_tables()
    detail = pd.DataFrame(rows)
    ok = detail[detail["status"] == "ok"] if len(detail) else detail
    summary = summarise(ok) if len(ok) else pd.DataFrame()
    print(f"Wrote {detail_path}")
    print(f"Wrote {summary_path}")
    if len(summary):
        show = [column for column in ("method", "n", "dice_mean", "dice_std", "dice_median", "iou_mean", "sensitivity_mean", "precision_mean", "hd95_mm_mean") if column in summary.columns]
        print(summary[show].to_string(index=False))


if __name__ == "__main__":
    main()
