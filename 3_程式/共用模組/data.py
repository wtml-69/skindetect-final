"""路徑、資料讀取與影像前處理。所有路徑都由本檔位置推算，整個 SkinDetect 資料夾可放在任何位置。"""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode as I, functional as TF

PROGRAM = Path(__file__).resolve().parents[1]
ROOT = PROGRAM.parent
DATA, WEIGHTS, OUTPUT = ROOT / "1_資料集", ROOT / "2_模型權重", PROGRAM / "訓練結果"
CLASSES = ["AKIEC", "BCC", "BKL", "DF", "NV", "VASC", "MEL"]


def need(path, hint):
    if not Path(path).exists():
        raise SystemExit(f"找不到：{path}\n{hint}")
    return path


def read_split(split):
    """讀取 labels_<split>.csv，回傳 [(影像路徑, 類別編號), ...]。"""
    table = need(DATA / f"labels_{split}.csv", "請把 labels_*.csv 放在「1_資料集」。")
    need(DATA / split, f"請先在「1_資料集」解壓縮 SkinDetect_split721_{split}.zip。")
    with open(table, encoding="utf-8-sig", newline="") as f:
        return [(DATA / r["file"], CLASSES.index(r["class"])) for r in csv.DictReader(f)]


class LongSide600:
    """長邊縮放到 600，維持長寬比。"""
    def __call__(self, image):
        w, h = image.size
        k = 600 / max(w, h)
        return TF.resize(image, (max(1, round(h * k)), max(1, round(w * k))), I.BILINEAR, antialias=True)


class Cutout:
    """隨機遮住一塊 16×16 的區域。"""
    def __call__(self, image):
        a = np.array(image)
        h, w = a.shape[:2]
        y, x = np.random.randint(h), np.random.randint(w)
        a[max(0, y - 8):y + 8, max(0, x - 8):x + 8] = 0
        return Image.fromarray(a)


class View16:
    """驗證與測試用的 16 視圖：4 種縮放 × 4 種翻轉，取中央裁切。"""
    def __init__(self, size, mean, std):
        self.size = size
        self.mean, self.std = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1) for v in (mean, std))

    def __call__(self, image):
        image, views = LongSide600()(image), []
        for scale in (1.0, 0.5, 0.75, 0.25):
            for flip in range(4):
                v = TF.hflip(image) if flip in (1, 3) else image
                v = TF.vflip(v) if flip in (2, 3) else v
                w, h = int(scale * v.width), int(scale * v.height)
                size = (h, w) if min(w, h) > self.size else (self.size, self.size)
                v = TF.resize(v, size, I.BILINEAR, antialias=True)
                views.append(TF.to_tensor(TF.center_crop(v, self.size)))
        return (torch.stack(views) - self.mean) / self.std


def train_transform(size, mean, std):
    return T.Compose([
        LongSide600(),
        T.RandomResizedCrop(size, scale=(0.08, 1), ratio=(0.75, 4 / 3), interpolation=I.BILINEAR, antialias=True),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomChoice([T.RandomAffine(180, scale=(0.8, 1.2), shear=10, interpolation=i)
                        for i in (I.NEAREST, I.BICUBIC, I.BILINEAR)]),
        T.ColorJitter(brightness=32 / 255, saturation=0.5),
        Cutout(), T.ToTensor(), T.Normalize(mean, std)])


class SkinDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows, self.transform = rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label = self.rows[i]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label
