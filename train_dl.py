"""Train U-Net, Attention U-Net, and 2D nnU-Net on the 40-patient cohort.

Each test patient is scored by a model that did not train on that patient
(5-fold cross-validation). The input is the same 140 mm window centered on
the foreground click used by RW-T, on the nodule slices only. Reported scores
are full-volume Dice, IoU, sensitivity, precision, and HD95.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import zoom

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
from dl_net import NNUnet, UNet, adam_step, bce_dice_grad, sgd_step, zero_grad

CACHE = OUT_DIR / "dl_cache"
IMAGE_SIZE = 128
BASE = 8
DEPTH = 4
EPOCHS = 20
PATIENCE = 5
BATCH = 4
HU_LOW = -1000.0
HU_HIGH = 400.0


def resize_to(image: np.ndarray, height: int, width: int, order: int) -> np.ndarray:
    if image.shape == (height, width):
        return image
    zoomed = zoom(image, (height / image.shape[0], width / image.shape[1]), order=order)
    canvas = np.zeros((height, width), dtype=zoomed.dtype)
    canvas[: min(height, zoomed.shape[0]), : min(width, zoomed.shape[1])] = zoomed[:height, :width]
    return canvas


def scale_hu(hu: np.ndarray) -> np.ndarray:
    return np.clip((hu - HU_LOW) / (HU_HIGH - HU_LOW), 0.0, 1.0).astype(np.float32)


def cache_patient(patient_id: str) -> dict:
    path = CACHE / f"{patient_id}.npz"
    if path.exists():
        return dict(np.load(path))
    gt = read_mask(MASK_ROOT / f"{patient_id}.nii.gz")
    volume, spacing = load_ct(CT_ROOT / patient_id)
    radius = max(8, int(round(WINDOW_RADIUS_MM / spacing[2])))
    zz, yy, xx = np.nonzero(gt)
    fallback = (int(round(yy.mean())), int(round(xx.mean())))
    images, masks, bounds, slices = [], [], [], []
    for z in range(gt.shape[0]):
        if not gt[z].any():
            continue
        foreground = slice_seed(gt[z], fallback)
        y0, y1, x0, x1 = crop_bounds(gt.shape[1], gt.shape[2], foreground[0], foreground[1], radius)
        image = resize_to(scale_hu(volume[z, y0:y1, x0:x1]), IMAGE_SIZE, IMAGE_SIZE, order=1)
        mask = resize_to(gt[z, y0:y1, x0:x1].astype(np.float32), IMAGE_SIZE, IMAGE_SIZE, order=0) > 0.5
        images.append(image)
        masks.append(mask.astype(np.uint8))
        bounds.append((y0, y1, x0, x1))
        slices.append(z)
    data = {
        "images": np.stack(images).astype(np.float32),
        "masks": np.stack(masks).astype(np.uint8),
        "bounds": np.asarray(bounds, dtype=np.int16),
        "slices": np.asarray(slices, dtype=np.int16),
        "spacing": np.asarray(spacing, dtype=np.float32),
        "shape": np.asarray(gt.shape, dtype=np.int16),
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return data


def make_model(name: str, rng: np.random.Generator):
    if name == "U-Net":
        return UNet(BASE, DEPTH, attention=False, rng=rng)
    if name == "Attention U-Net":
        return UNet(BASE, DEPTH, attention=True, rng=rng)
    if name == "nnU-Net":
        return NNUnet(BASE, DEPTH, rng)
    raise ValueError(name)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def apply_loss(model, logits, target: np.ndarray) -> float:
    if isinstance(logits, list):
        total = 0.0
        grads = []
        for weight, logit in zip(model.weights, logits):
            factor = target.shape[-1] // logit.shape[-1]
            coarse = target[:, :, ::factor, ::factor]
            loss, grad = bce_dice_grad(logit, coarse)
            total += float(weight) * loss
            grads.append((grad * float(weight)).astype(np.float32))
        model.backward(grads)
        return total
    loss, grad = bce_dice_grad(logits, target)
    model.backward(grad)
    return loss


def batch_from(records: list[dict], index: np.ndarray, augment: np.random.Generator | None) -> tuple[np.ndarray, np.ndarray]:
    images, masks = [], []
    for item in index:
        patient = records[int(item)]
        image = np.array(patient["image"], dtype=np.float32, copy=True)
        mask = np.array(patient["mask"], dtype=np.float32, copy=True)
        if augment is not None and augment.random() < 0.5:
            image = image[:, ::-1]
            mask = mask[:, ::-1]
        if augment is not None and augment.random() < 0.5:
            image = image[::-1]
            mask = mask[::-1]
        images.append(np.ascontiguousarray(image))
        masks.append(np.ascontiguousarray(mask))
    return np.stack(images)[:, None], np.stack(masks)[:, None]


def slice_dice(model, records: list[dict], index: np.ndarray) -> float:
    if len(index) == 0:
        return 0.0
    scores = []
    for start in range(0, len(index), BATCH):
        chosen = index[start : start + BATCH]
        images, masks = batch_from(records, chosen, None)
        logits = model.forward(images)
        if isinstance(logits, list):
            logits = logits[0]
        pred = sigmoid(logits)[:, 0] >= 0.5
        for pred_i, mask_i in zip(pred, masks[:, 0]):
            inter = float(np.logical_and(pred_i, mask_i > 0.5).sum())
            denom = float(pred_i.sum() + (mask_i > 0.5).sum())
            scores.append((2 * inter / denom) if denom else 1.0)
    return float(np.mean(scores))


def train_one(name: str, records: list[dict], train_index: np.ndarray, val_index: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    model = make_model(name, rng)
    params = model.params()
    best_score = -1.0
    best_weights = [param.data.copy() for param in params]
    stale = 0
    if name == "nnU-Net":
        velocity = [np.zeros_like(param.data) for param in params]
    else:
        moments = [(np.zeros_like(param.data), np.zeros_like(param.data)) for param in params]
    step = 0
    for epoch in range(EPOCHS):
        order = train_index.copy()
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), BATCH):
            step += 1
            images, masks = batch_from(records, order[start : start + BATCH], rng)
            zero_grad(params)
            loss = apply_loss(model, model.forward(images), masks)
            losses.append(loss)
            if name == "nnU-Net":
                lr = 0.05 * (1.0 - epoch / EPOCHS) ** 0.9
                sgd_step(params, velocity, lr)
            else:
                adam_step(params, moments, 0.05, step)
        score = slice_dice(model, records, val_index)
        print(
            f"    epoch {epoch + 1:02d} loss {np.mean(losses):.3f} val Dice {score:.3f}",
            flush=True,
        )
        if score > best_score + 1e-4:
            best_score = score
            best_weights = [param.data.copy() for param in params]
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    for param, weight in zip(params, best_weights):
        param.data[...] = weight
    return model, best_score


def predict_volume(model, data: dict) -> np.ndarray:
    shape = tuple(int(v) for v in data["shape"])
    pred = np.zeros(shape, dtype=bool)
    images = data["images"]
    for start in range(0, len(images), BATCH):
        batch = images[start : start + BATCH][:, None]
        logits = model.forward(batch.astype(np.float32))
        if isinstance(logits, list):
            logits = logits[0]
        probs = sigmoid(logits)[:, 0]
        for offset, prob in enumerate(probs):
            item = start + offset
            y0, y1, x0, x1 = [int(v) for v in data["bounds"][item]]
            mask = resize_to((prob >= 0.5).astype(np.float32), y1 - y0, x1 - x0, order=0) > 0.5
            pred[int(data["slices"][item]), y0:y1, x0:x1] = mask
    return pred


def overfit_check() -> None:
    rng = np.random.default_rng(0)
    image = np.zeros((8, 1, 64, 64), dtype=np.float32)
    target = np.zeros_like(image)
    image[:, :, 20:40, 24:48] = 1.0
    target[:, :, 20:40, 24:48] = 1.0
    model = UNet(4, 3, attention=False, rng=rng)
    params = model.params()
    moments = [(np.zeros_like(param.data), np.zeros_like(param.data)) for param in params]
    for step in range(1, 41):
        zero_grad(params)
        loss, grad = bce_dice_grad(model.forward(image), target)
        model.backward(grad)
        adam_step(params, moments, 0.05, step)
    pred = sigmoid(model.forward(image)) >= 0.5
    inter = float(np.logical_and(pred, target > 0.5).sum())
    denom = float(pred.sum() + target.sum())
    score = 2 * inter / denom
    print(f"Synthetic overfit Dice {score:.3f}", flush=True)
    if score < 0.5:
        raise RuntimeError("U-Net did not learn a synthetic blob; gradients are not usable")


def flat_records(cache: dict[str, dict]) -> list[dict]:
    records = []
    for patient_id, data in cache.items():
        for index in range(len(data["images"])):
            records.append(
                {
                    "patient_id": patient_id,
                    "image": data["images"][index],
                    "mask": data["masks"][index],
                }
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="*", default=["U-Net", "Attention U-Net", "nnU-Net"])
    args = parser.parse_args()
    overfit_check()
    patient_ids = sorted(path.name.replace(".nii.gz", "") for path in MASK_ROOT.glob("*.nii.gz"))
    print(f"Caching {len(patient_ids)} patients", flush=True)
    cache = {}
    for index, patient_id in enumerate(patient_ids, start=1):
        cache[patient_id] = cache_patient(patient_id)
        print(f"  [{index}/{len(patient_ids)}] {patient_id} slices {len(cache[patient_id]['images'])}", flush=True)
    records = flat_records(cache)
    by_patient = {patient_id: [] for patient_id in patient_ids}
    for index, record in enumerate(records):
        by_patient[record["patient_id"]].append(index)

    order = np.array(patient_ids)
    rng = np.random.default_rng(0)
    rng.shuffle(order)
    folds = [list(part) for part in np.array_split(order, 5)]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    detail_path = OUT_DIR / "dl_metrics.csv"
    rows: list[dict] = []

    def save() -> None:
        frame = pd.DataFrame(rows)
        frame.to_csv(detail_path, index=False)
        ok = frame[frame["status"] == "ok"] if len(frame) and "status" in frame.columns else frame
        summary = summarise(ok) if len(ok) else pd.DataFrame()
        summary.to_csv(OUT_DIR / "dl_summary.csv", index=False)

    for name in args.methods:
        print(f"\n{name}", flush=True)
        for fold_id, test_ids in enumerate(folds):
            train_ids = [patient for patient in order if patient not in test_ids]
            val_count = max(4, len(train_ids) // 5)
            val_ids = train_ids[:val_count]
            fit_ids = train_ids[val_count:]
            fit_index = np.array([item for patient in fit_ids for item in by_patient[patient]])
            val_index = np.array([item for patient in val_ids for item in by_patient[patient]])
            print(f"  fold {fold_id + 1}/5 train {len(fit_ids)} val {len(val_ids)} test {len(test_ids)}", flush=True)
            model, score = train_one(name, records, fit_index, val_index, seed=1000 + fold_id)
            print(f"  best val Dice {score:.3f}", flush=True)
            for patient_id in test_ids:
                gt = read_mask(MASK_ROOT / f"{patient_id}.nii.gz")
                pred = predict_volume(model, cache[patient_id])
                row = metrics(pred, gt, tuple(float(v) for v in cache[patient_id]["spacing"]))
                row.update({"patient_id": patient_id, "method": name, "fold": fold_id, "status": "ok"})
                rows.append(row)
                print(
                    f"    {patient_id} Dice {row['dice']:.3f} IoU {row['iou']:.3f} "
                    f"sens {row['sensitivity']:.3f} prec {row['precision']:.3f} HD95 {row['hd95_mm']:.2f}",
                    flush=True,
                )
                save()
    save()
    print(f"Wrote {detail_path}")
    summary = pd.read_csv(OUT_DIR / "dl_summary.csv")
    show = [
        column
        for column in (
            "method",
            "n",
            "dice_mean",
            "dice_std",
            "dice_median",
            "iou_mean",
            "sensitivity_mean",
            "precision_mean",
            "hd95_mm_mean",
        )
        if column in summary.columns
    ]
    print(summary[show].to_string(index=False))


if __name__ == "__main__":
    main()
