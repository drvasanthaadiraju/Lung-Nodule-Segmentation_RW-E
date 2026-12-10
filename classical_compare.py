"""Classical segmentation baselines against the LUAD-CT-Survival masks.

The ground-truth masks are the radiologist-seeded region-growing annotations.
Each method is semi-automatic: the foreground click is the ground-truth centroid
on that slice, because the original manual clicks were lost. The click is the
only information taken from the mask. The search window is a fixed 140 mm box
around the click, not a box fitted to the ground-truth boundary.

Methods
    region_growing, random_walker, level_set, grabcut
Metrics against the ground-truth volume
    Dice, IoU, sensitivity, precision, specificity, HD95, ASSD, volume error
"""

from __future__ import annotations

import argparse
import gzip
import os
import struct
import traceback
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from scipy import stats
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.segmentation import (
    inverse_gaussian_gradient,
    morphological_geodesic_active_contour,
    random_walker,
)

try:
    import cv2
except ImportError:
    cv2 = None

CT_ROOT = Path(
    r"C:\Users\SWEETHEART\Desktop\LungCT-Diagnosis"
    r"\segmented images_40_LUAD_CT"
    r"\manifest-XPO5ERSG3664343990046636094\QIN LUNG CT"
)
MASK_ROOT = Path(
    r"D:\PROJECTS\2026-27\LUNG CANCER_RW-E_SEGMENTATION\segmentation_annotations"
)
OUT_DIR = Path(
    r"D:\PROJECTS\2026-27\LUNG CANCER_RW-E_SEGMENTATION\results"
)

# Fixed for every patient. Lengths are millimetres.
WINDOW_RADIUS_MM = 70.0
SLAB_HALF_MM = 55.0
GROW_TOLERANCE_HU = 120.0
AIR_HU = -400.0
# Beta is lower than Grady's 130 because these slices are scaled to [0, 1].
# At 130 the solver reports probabilities outside [0, 1].
RW_BETA = 30.0
LEVELSET_ITERS = 50
LEVELSET_BALLOON = 1
INIT_RADIUS_PX = 6
GRABCUT_ITERS = 5


def read_mask(path: Path) -> np.ndarray:
    """Read a binary NIfTI mask as a (z, y, x) boolean array."""
    raw = gzip.open(path, "rb").read()
    dim = struct.unpack_from("<8h", raw, 40)
    nx, ny, nz = int(dim[1]), int(dim[2]), int(dim[3])
    datatype, bitpix = struct.unpack_from("<hh", raw, 70)
    vox = int(struct.unpack_from("<f", raw, 108)[0])
    if not (datatype == 2 and bitpix == 8):
        raise ValueError(f"{path.name}: expected uint8 NIfTI, got datatype {datatype}")
    count = nx * ny * nz
    arr = np.frombuffer(raw[vox : vox + count], dtype=np.uint8).reshape((nx, ny, nz), order="F")
    # This orientation puts mask voxels inside the body on these scans.
    return np.transpose(arr, (2, 1, 0)) > 0


def load_ct(patient_dir: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load one CT series as HU, sorted from foot to head. Spacing is (z, y, x) mm."""
    files = [
        os.path.join(dp, name)
        for dp, _, names in os.walk(patient_dir)
        for name in names
        if name.lower().endswith(".dcm")
    ]
    if not files:
        raise FileNotFoundError(patient_dir)
    headers = []
    for path in files:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        headers.append((str(getattr(ds, "SeriesInstanceUID", "")), path))
    series_ids = {sid for sid, _ in headers}
    chosen = max(series_ids, key=lambda sid: sum(s == sid for s, _ in headers))
    chosen_files = [path for sid, path in headers if sid == chosen]

    slices = []
    for path in chosen_files:
        ds = pydicom.dcmread(path)
        z = float(ds.ImagePositionPatient[2])
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu = ds.pixel_array.astype(np.float32) * slope + intercept
        sy, sx = [float(v) for v in ds.PixelSpacing]
        slices.append((z, hu, sy, sx))
    slices.sort(key=lambda item: item[0])
    volume = np.stack([item[1] for item in slices], axis=0)
    zpos = np.array([item[0] for item in slices], dtype=np.float64)
    sz = float(np.median(np.diff(zpos))) if len(zpos) > 1 else 1.0
    sy = float(np.median([item[2] for item in slices]))
    sx = float(np.median([item[3] for item in slices]))
    return volume, (sz, sy, sx)


def centroid_voxel(mask: np.ndarray) -> tuple[int, int, int]:
    zz, yy, xx = np.nonzero(mask)
    if len(zz) == 0:
        raise ValueError("empty ground-truth mask")
    cz, cy, cx = zz.mean(), yy.mean(), xx.mean()
    k = int(np.argmin((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2))
    return int(zz[k]), int(yy[k]), int(xx[k])


def slice_seed(gt_slice: np.ndarray, fallback: tuple[int, int]) -> tuple[int, int]:
    ys, xs = np.nonzero(gt_slice)
    if len(ys) == 0:
        return fallback
    cy, cx = float(ys.mean()), float(xs.mean())
    k = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    return int(ys[k]), int(xs[k])


def crop_bounds(height: int, width: int, cy: int, cx: int, radius: int) -> tuple[int, int, int, int]:
    y0 = max(0, cy - radius)
    y1 = min(height, cy + radius + 1)
    x0 = max(0, cx - radius)
    x1 = min(width, cx + radius + 1)
    return y0, y1, x0, x1


def region_growing(hu: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    height, width = hu.shape
    sy, sx = seed
    out = np.zeros((height, width), dtype=bool)
    seed_val = float(hu[sy, sx])
    if seed_val < AIR_HU:
        return out
    lo = seed_val - GROW_TOLERANCE_HU
    hi = seed_val + GROW_TOLERANCE_HU
    seen = np.zeros((height, width), dtype=bool)
    seen[sy, sx] = True
    queue = deque([(sy, sx)])
    while queue:
        y, x = queue.popleft()
        value = float(hu[y, x])
        if value < lo or value > hi or value < AIR_HU:
            continue
        out[y, x] = True
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
    return out


def run_random_walker(hu: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    markers = np.zeros(hu.shape, dtype=np.int32)
    sy, sx = seed
    markers[sy, sx] = 1
    markers[0, :] = 2
    markers[-1, :] = 2
    markers[:, 0] = 2
    markers[:, -1] = 2
    # The click has to stay foreground if it sits on the crop border.
    markers[sy, sx] = 1
    clipped = np.clip(hu, -1000.0, 400.0)
    data = (clipped - clipped.min()) / (clipped.max() - clipped.min() + 1e-6)
    labels = random_walker(data, markers, beta=RW_BETA, mode="cg_j")
    return labels == 1


def run_level_set(hu: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    sy, sx = seed
    clipped = np.clip(hu, -1000.0, 400.0)
    norm = (clipped - clipped.min()) / (clipped.max() - clipped.min() + 1e-6)
    gimage = inverse_gaussian_gradient(norm, alpha=100.0, sigma=1.0)
    yy, xx = np.ogrid[: hu.shape[0], : hu.shape[1]]
    init = (yy - sy) ** 2 + (xx - sx) ** 2 <= INIT_RADIUS_PX ** 2
    evolved = morphological_geodesic_active_contour(
        gimage,
        num_iter=LEVELSET_ITERS,
        init_level_set=init,
        smoothing=2,
        balloon=LEVELSET_BALLOON,
    )
    return evolved.astype(bool)


def run_grabcut(hu: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    if cv2 is None:
        raise RuntimeError("OpenCV is not installed")
    sy, sx = seed
    windowed = np.clip(hu, -400.0, 400.0)
    u8 = ((windowed + 400.0) / 800.0 * 255.0).astype(np.uint8)
    image = np.repeat(u8[:, :, None], 3, axis=2)
    grab_mask = np.full(hu.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    yy, xx = np.ogrid[: hu.shape[0], : hu.shape[1]]
    foreground = (yy - sy) ** 2 + (xx - sx) ** 2 <= INIT_RADIUS_PX ** 2
    grab_mask[foreground] = cv2.GC_FGD
    grab_mask[0, :] = cv2.GC_BGD
    grab_mask[-1, :] = cv2.GC_BGD
    grab_mask[:, 0] = cv2.GC_BGD
    grab_mask[:, -1] = cv2.GC_BGD
    grab_mask[foreground] = cv2.GC_FGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(image, grab_mask, None, bgd, fgd, GRABCUT_ITERS, cv2.GC_INIT_WITH_MASK)
    return (grab_mask == cv2.GC_FGD) | (grab_mask == cv2.GC_PR_FGD)


def segment_volume(volume: np.ndarray, gt: np.ndarray, spacing: tuple[float, float, float], method: str) -> np.ndarray:
    sz, sy, sx = spacing
    nz, height, width = volume.shape
    _, cy, cx = centroid_voxel(gt)
    pred = np.zeros_like(gt)
    radius = max(8, int(round(WINDOW_RADIUS_MM / sx)))
    half_z = max(1, int(round(SLAB_HALF_MM / sz)))
    cz, _, _ = centroid_voxel(gt)
    z_start = max(0, cz - half_z)
    z_stop = min(nz, cz + half_z + 1)
    runners = {
        "region_growing": region_growing,
        "random_walker": run_random_walker,
        "level_set": run_level_set,
        "grabcut": run_grabcut,
    }
    run = runners[method]
    for z in range(z_start, z_stop):
        seed = slice_seed(gt[z], (cy, cx))
        y0, y1, x0, x1 = crop_bounds(height, width, seed[0], seed[1], radius)
        crop = volume[z, y0:y1, x0:x1]
        local_seed = (seed[0] - y0, seed[1] - x0)
        local = run(crop, local_seed)
        pred[z, y0:y1, x0:x1] = local
    return pred


def surface(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    eroded = binary_erosion(mask, border_value=0)
    shell = mask & ~eroded
    if not shell.any():
        return mask
    return shell


def metrics(pred: np.ndarray, gt: np.ndarray, spacing: tuple[float, float, float]) -> dict:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(pred.size - tp - fp - fn)
    dice = (2 * tp) / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    sensitivity = tp / (tp + fn) if (tp + fn) else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    specificity = tn / (tn + fp) if (tn + fp) else 1.0
    voxel_ml = (spacing[0] * spacing[1] * spacing[2]) / 1000.0
    gt_ml = int(gt.sum()) * voxel_ml
    pred_ml = int(pred.sum()) * voxel_ml
    volume_error_ml = pred_ml - gt_ml
    volume_error_pct = (100.0 * volume_error_ml / gt_ml) if gt_ml else np.nan

    hd95 = np.nan
    assd = np.nan
    pred_shell = surface(pred)
    gt_shell = surface(gt)
    if pred_shell.any() and gt_shell.any():
        dist_to_gt = distance_transform_edt(~gt_shell, sampling=spacing)
        dist_to_pred = distance_transform_edt(~pred_shell, sampling=spacing)
        d_pred = dist_to_gt[pred_shell]
        d_gt = dist_to_pred[gt_shell]
        hd95 = float(np.percentile(np.concatenate([d_pred, d_gt]), 95))
        assd = float(0.5 * (d_pred.mean() + d_gt.mean()))

    return {
        "dice": dice,
        "iou": iou,
        "sensitivity": sensitivity,
        "precision": precision,
        "specificity": specificity,
        "hd95_mm": hd95,
        "assd_mm": assd,
        "volume_error_ml": volume_error_ml,
        "volume_error_pct": volume_error_pct,
        "pred_volume_ml": pred_ml,
        "gt_volume_ml": gt_ml,
    }


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    columns = [
        "dice",
        "iou",
        "sensitivity",
        "precision",
        "specificity",
        "hd95_mm",
        "assd_mm",
        "volume_error_ml",
        "volume_error_pct",
    ]
    for method, part in frame.groupby("method"):
        row = {"method": method, "n": len(part)}
        for column in columns:
            values = part[column].dropna().to_numpy(dtype=float)
            row[f"{column}_mean"] = float(np.mean(values)) if len(values) else np.nan
            row[f"{column}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            row[f"{column}_median"] = float(np.median(values)) if len(values) else np.nan
            if len(values):
                q1, q3 = np.percentile(values, [25, 75])
                row[f"{column}_iqr"] = float(q3 - q1)
            else:
                row[f"{column}_iqr"] = np.nan
            if column == "dice" and len(values) > 1:
                se = stats.sem(values)
                lo, hi = stats.t.interval(0.95, len(values) - 1, loc=np.mean(values), scale=se)
                row["dice_ci95_low"] = float(lo)
                row["dice_ci95_high"] = float(hi)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patients", nargs="*", default=None, help="Mask IDs, for example R0004")
    parser.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="Subset of region_growing, random_walker, level_set, grabcut",
    )
    args = parser.parse_args()

    methods = ["region_growing", "random_walker", "level_set"]
    if cv2 is not None:
        methods.append("grabcut")
    elif args.methods is None:
        print("OpenCV is not available, so GrabCut will be skipped.")
    if args.methods:
        methods = args.methods

    mask_paths = sorted(MASK_ROOT.glob("*.nii.gz"))
    if args.patients:
        wanted = set(args.patients)
        mask_paths = [path for path in mask_paths if path.name.replace(".nii.gz", "") in wanted]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    detail_path = OUT_DIR / "classical_metrics.csv"
    summary_path = OUT_DIR / "classical_summary.csv"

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
                continue
            for method in methods:
                try:
                    pred = segment_volume(volume, gt, spacing, method)
                    row = metrics(pred, gt, spacing)
                    row.update({"patient_id": patient_id, "method": method, "status": "ok"})
                except Exception as exc:
                    print(f"  {method} failed: {exc}", flush=True)
                    row = {
                        "patient_id": patient_id,
                        "method": method,
                        "status": f"failed: {exc}",
                        "dice": np.nan,
                    }
                rows.append(row)
                if row.get("status") == "ok":
                    print(
                        f"  {method:16} Dice {row['dice']:.3f}  IoU {row['iou']:.3f}  "
                        f"HD95 {row['hd95_mm']:.2f} mm",
                        flush=True,
                    )
        except Exception:
            traceback.print_exc()
            rows.append({"patient_id": patient_id, "method": "load", "status": "failed"})
        save_tables()

    detail = pd.DataFrame(rows)
    ok = detail[detail["status"] == "ok"] if "status" in detail.columns else detail
    summary = summarise(ok) if len(ok) else pd.DataFrame()
    print(f"Wrote {detail_path}")
    print(f"Wrote {summary_path}")
    if len(summary):
        show = [
            "method",
            "n",
            "dice_mean",
            "dice_std",
            "dice_median",
            "iou_mean",
            "sensitivity_mean",
            "precision_mean",
            "hd95_mm_mean",
            "assd_mm_mean",
            "volume_error_pct_mean",
        ]
        print(summary[show].to_string(index=False))


if __name__ == "__main__":
    main()
