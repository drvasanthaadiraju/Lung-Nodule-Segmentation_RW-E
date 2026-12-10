"""GrabCut and Boykov graph cut on the same 40 examinations.

Both use the fixed 140 mm window and the ground-truth centroid as the only
foreground click, matching the other classical methods. Results are written
to a new file so the earlier classical table is left unchanged.
"""

from __future__ import annotations

import traceback

import maxflow
import numpy as np
import pandas as pd

from classical_compare import (
    CT_ROOT,
    MASK_ROOT,
    OUT_DIR,
    WINDOW_RADIUS_MM,
    centroid_voxel,
    crop_bounds,
    load_ct,
    metrics,
    read_mask,
    segment_volume,
    slice_seed,
)

OUT_DETAIL = OUT_DIR / "grabcut_graphcut_metrics.csv"
OUT_SUMMARY = OUT_DIR / "grabcut_graphcut_summary.csv"
BIG = 1.0e6


def run_graphcut(hu: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """Binary graph cut. The click is foreground and the crop border is background."""
    clipped = np.clip(hu, -1000.0, 400.0)
    data = (clipped - float(clipped.min())) / (float(clipped.max()) - float(clipped.min()) + 1e-6)
    sy, sx = seed
    fg_val = float(data[sy, sx])
    border = np.concatenate([data[0, :], data[-1, :], data[:, 0], data[:, -1]])
    bg_val = float(np.median(border))
    fg_cost = (data - fg_val) ** 2
    bg_cost = (data - bg_val) ** 2
    # source set = foreground. Paying the source edge means labeling background.
    source_cap = bg_cost.copy()
    sink_cap = fg_cost.copy()
    source_cap[0, :] = 0.0
    source_cap[-1, :] = 0.0
    source_cap[:, 0] = 0.0
    source_cap[:, -1] = 0.0
    sink_cap[0, :] = BIG
    sink_cap[-1, :] = BIG
    sink_cap[:, 0] = BIG
    sink_cap[:, -1] = BIG
    source_cap[sy, sx] = BIG
    sink_cap[sy, sx] = 0.0

    graph = maxflow.Graph[float]()
    nodes = graph.add_grid_nodes(data.shape)
    graph.add_grid_tedges(nodes, source_cap, sink_cap)
    delta_h = np.abs(data[:, 1:] - data[:, :-1])
    delta_v = np.abs(data[1:, :] - data[:-1, :])
    weight_h = np.zeros_like(data)
    weight_v = np.zeros_like(data)
    weight_h[:, :-1] = np.exp(-20.0 * delta_h**2)
    weight_v[:-1, :] = np.exp(-20.0 * delta_v**2)
    graph.add_grid_edges(nodes, weight_h, np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]]), symmetric=True)
    graph.add_grid_edges(nodes, weight_v, np.array([[0, 0, 0], [0, 0, 0], [0, 1, 0]]), symmetric=True)
    graph.maxflow()
    # PyMaxflow marks the sink set as True. The click is tied to the source.
    return ~graph.get_grid_segments(nodes)


def segment_graphcut(volume: np.ndarray, gt: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    from classical_compare import SLAB_HALF_MM

    sz, _, sx = spacing
    nz, height, width = volume.shape
    _, cy, cx = centroid_voxel(gt)
    pred = np.zeros_like(gt)
    radius = max(8, int(round(WINDOW_RADIUS_MM / sx)))
    half_z = max(1, int(round(SLAB_HALF_MM / sz)))
    cz, _, _ = centroid_voxel(gt)
    for z in range(max(0, cz - half_z), min(nz, cz + half_z + 1)):
        seed = slice_seed(gt[z], (cy, cx))
        y0, y1, x0, x1 = crop_bounds(height, width, seed[0], seed[1], radius)
        local_seed = (seed[0] - y0, seed[1] - x0)
        local = run_graphcut(volume[z, y0:y1, x0:x1], local_seed)
        pred[z, y0:y1, x0:x1] = local
    return pred


def main() -> None:
    from classical_compare import summarise

    mask_paths = sorted(MASK_ROOT.glob("*.nii.gz"))
    rows: list[dict] = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT_DETAIL, index=False)
        ok = frame[frame["status"] == "ok"]
        summary = summarise(ok) if len(ok) else pd.DataFrame()
        summary.to_csv(OUT_SUMMARY, index=False)

    for index, mask_path in enumerate(mask_paths, start=1):
        patient_id = mask_path.name.replace(".nii.gz", "")
        print(f"[{index}/{len(mask_paths)}] {patient_id}", flush=True)
        try:
            gt = read_mask(mask_path)
            volume, spacing = load_ct(CT_ROOT / patient_id)
            if volume.shape != gt.shape:
                print(f"  shape mismatch CT {volume.shape} mask {gt.shape}", flush=True)
                continue
            for method, runner in (
                ("GrabCut", lambda: segment_volume(volume, gt, spacing, "grabcut")),
                ("Graph cut", lambda: segment_graphcut(volume, gt, spacing)),
            ):
                try:
                    row = metrics(runner(), gt, spacing)
                    row.update({"patient_id": patient_id, "method": method, "status": "ok"})
                    print(
                        f"  {method:12} Dice {row['dice']:.3f}  IoU {row['iou']:.3f}  "
                        f"HD95 {row['hd95_mm']:.2f} mm",
                        flush=True,
                    )
                except Exception as exc:
                    traceback.print_exc()
                    row = {"patient_id": patient_id, "method": method, "status": f"failed: {exc}", "dice": np.nan}
                rows.append(row)
        except Exception:
            traceback.print_exc()
            rows.append({"patient_id": patient_id, "method": "load", "status": "failed"})
        save()
    save()
    summary = pd.read_csv(OUT_SUMMARY)
    print(summary[["method", "n", "dice_mean", "dice_std", "iou_mean", "sensitivity_mean", "precision_mean", "hd95_mm_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
