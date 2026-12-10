"""2D Res2Net-U-Net on the same 40 examinations and the same five folds.

The network is trained in PyTorch. The windows, folds, and scores match the
U-Net comparison. This is not the LUNA16 Res2Net model of Xiao et al.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import zoom

from classical_compare import MASK_ROOT, OUT_DIR, metrics, read_mask, summarise
from train_dl import IMAGE_SIZE, cache_patient

EPOCHS = 20
PATIENCE = 5
BATCH = 8
LR = 1e-3


class Res2Net(nn.Module):
    def __init__(self, channels: int, scales: int = 4):
        super().__init__()
        if channels % scales != 0:
            raise ValueError("channel count must be divisible by the number of scales")
        width = channels // scales
        self.width = width
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            )
            for _ in range(scales - 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = list(torch.split(x, self.width, dim=1))
        outputs = [parts[0]]
        running = parts[0]
        for block, part in zip(self.blocks, parts[1:]):
            running = block(running + part)
            outputs.append(running)
        return torch.cat(outputs, dim=1) + x


class Stage(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )
        self.res = Res2Net(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.proj(x))


class Res2NetUNet(nn.Module):
    def __init__(self, base: int = 32):
        super().__init__()
        self.enc1 = Stage(1, base)
        self.enc2 = Stage(base, base * 2)
        self.enc3 = Stage(base * 2, base * 4)
        self.enc4 = Stage(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = Stage(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = Stage(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = Stage(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)
        nn.init.constant_(self.head.bias, -1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def dice_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    dims = (2, 3)
    inter = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)
    dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return bce + dice


def resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    if mask.shape == (height, width):
        return mask
    zoomed = zoom(mask.astype(np.float32), (height / mask.shape[0], width / mask.shape[1]), order=0)
    canvas = np.zeros((height, width), dtype=np.float32)
    canvas[: min(height, zoomed.shape[0]), : min(width, zoomed.shape[1])] = zoomed[:height, :width]
    return canvas > 0.5


def batch_tensors(records, index, augment, device):
    images, masks = [], []
    for item in index:
        image = np.array(records[int(item)]["image"], dtype=np.float32, copy=True)
        mask = np.array(records[int(item)]["mask"], dtype=np.float32, copy=True)
        if augment is not None and augment.random() < 0.5:
            image = image[:, ::-1]
            mask = mask[:, ::-1]
        if augment is not None and augment.random() < 0.5:
            image = image[::-1]
            mask = mask[::-1]
        images.append(np.ascontiguousarray(image))
        masks.append(np.ascontiguousarray(mask))
    x = torch.from_numpy(np.stack(images)[:, None]).to(device)
    y = torch.from_numpy(np.stack(masks)[:, None]).to(device)
    return x, y


def slice_dice(model, records, index, device) -> float:
    if len(index) == 0:
        return 0.0
    scores = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(index), BATCH):
            x, y = batch_tensors(records, index[start : start + BATCH], None, device)
            pred = torch.sigmoid(model(x)) >= 0.5
            for pred_i, mask_i in zip(pred[:, 0].cpu().numpy(), y[:, 0].cpu().numpy() > 0.5):
                inter = float(np.logical_and(pred_i, mask_i).sum())
                denom = float(pred_i.sum() + mask_i.sum())
                scores.append((2 * inter / denom) if denom else 1.0)
    model.train()
    return float(np.mean(scores))


def train_one(records, train_index, val_index, device, seed: int):
    torch.manual_seed(seed)
    model = Res2NetUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(seed)
    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0
    for epoch in range(EPOCHS):
        order = train_index.copy()
        rng.shuffle(order)
        losses = []
        model.train()
        for start in range(0, len(order), BATCH):
            x, y = batch_tensors(records, order[start : start + BATCH], rng, device)
            opt.zero_grad()
            loss = dice_bce(model(x), y)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        score = slice_dice(model, records, val_index, device)
        print(f"    epoch {epoch + 1:02d} loss {np.mean(losses):.3f} val Dice {score:.3f}", flush=True)
        if score > best_score + 1e-4:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.to(device)
    return model, best_score


def predict_volume(model, data, device) -> np.ndarray:
    shape = tuple(int(v) for v in data["shape"])
    pred = np.zeros(shape, dtype=bool)
    model.eval()
    images = data["images"]
    with torch.no_grad():
        for start in range(0, len(images), BATCH):
            batch = torch.from_numpy(images[start : start + BATCH, None].astype(np.float32)).to(device)
            probs = torch.sigmoid(model(batch))[:, 0].cpu().numpy()
            for offset, prob in enumerate(probs):
                item = start + offset
                y0, y1, x0, x1 = [int(v) for v in data["bounds"][item]]
                mask = resize_mask(prob >= 0.5, y1 - y0, x1 - x0)
                pred[int(data["slices"][item]), y0:y1, x0:x1] = mask
    return pred


def overfit_check(device) -> None:
    torch.manual_seed(0)
    image = torch.zeros((4, 1, 64, 64), device=device)
    target = torch.zeros_like(image)
    image[:, :, 20:40, 24:48] = 1.0
    target[:, :, 20:40, 24:48] = 1.0
    model = Res2NetUNet(16).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(40):
        opt.zero_grad()
        loss = dice_bce(model(image), target)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = torch.sigmoid(model(image)) >= 0.5
    inter = float(torch.logical_and(pred, target > 0.5).sum())
    denom = float(pred.sum() + target.sum())
    score = 2 * inter / denom
    print(f"Synthetic overfit Dice {score:.3f}", flush=True)
    if score < 0.5:
        raise RuntimeError("Res2Net-U-Net did not learn a synthetic blob")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    overfit_check(device)
    patient_ids = sorted(path.name.replace(".nii.gz", "") for path in MASK_ROOT.glob("*.nii.gz"))
    cache = {patient_id: cache_patient(patient_id) for patient_id in patient_ids}
    records = []
    by_patient = {patient_id: [] for patient_id in patient_ids}
    for patient_id, data in cache.items():
        for index in range(len(data["images"])):
            by_patient[patient_id].append(len(records))
            records.append({"image": data["images"][index], "mask": data["masks"][index]})
    order = np.array(patient_ids)
    rng = np.random.default_rng(0)
    rng.shuffle(order)
    folds = [list(part) for part in np.array_split(order, 5)]
    rows = []
    detail_path = OUT_DIR / "res2net_metrics.csv"

    def save() -> None:
        frame = pd.DataFrame(rows)
        frame.to_csv(detail_path, index=False)
        ok = frame[frame["status"] == "ok"] if len(frame) else frame
        summarise(ok).to_csv(OUT_DIR / "res2net_summary.csv", index=False)

    for fold_id, test_ids in enumerate(folds):
        train_ids = [patient for patient in order if patient not in test_ids]
        val_count = max(4, len(train_ids) // 5)
        val_ids = train_ids[:val_count]
        fit_ids = train_ids[val_count:]
        fit_index = np.array([item for patient in fit_ids for item in by_patient[patient]])
        val_index = np.array([item for patient in val_ids for item in by_patient[patient]])
        print(f"fold {fold_id + 1}/5 train {len(fit_ids)} val {len(val_ids)} test {len(test_ids)}", flush=True)
        model, score = train_one(records, fit_index, val_index, device, seed=1000 + fold_id)
        print(f"  best val Dice {score:.3f}", flush=True)
        for patient_id in test_ids:
            gt = read_mask(MASK_ROOT / f"{patient_id}.nii.gz")
            pred = predict_volume(model, cache[patient_id], device)
            row = metrics(pred, gt, tuple(float(v) for v in cache[patient_id]["spacing"]))
            row.update({"patient_id": patient_id, "method": "Res2Net-U-Net", "fold": fold_id, "status": "ok"})
            rows.append(row)
            print(
                f"    {patient_id} Dice {row['dice']:.3f} IoU {row['iou']:.3f} "
                f"sens {row['sensitivity']:.3f} prec {row['precision']:.3f} HD95 {row['hd95_mm']:.2f}",
                flush=True,
            )
            save()
    save()
    summary = pd.read_csv(OUT_DIR / "res2net_summary.csv")
    print(summary[["method", "n", "dice_mean", "dice_std", "iou_mean", "sensitivity_mean", "precision_mean", "hd95_mm_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
