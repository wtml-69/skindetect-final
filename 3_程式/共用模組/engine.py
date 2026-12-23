"""五個模型共用的訓練、評估與預測流程。"""
import argparse
import json
import math
import random

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

from .data import CLASSES, OUTPUT, WEIGHTS, SkinDataset, View16, need, read_split, train_transform

EPOCHS, BATCH, ACCUMULATION = 50, 16, 4  # 等效批次 64
SPARSE_EVAL = {1, 10, 20, *range(30, 51)}  # 2 到 5 號模型只在這些輪次評估驗證集，1 號每輪評估
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast():
    return torch.amp.autocast(DEVICE.type, enabled=DEVICE.type == "cuda")


class WarmupStepLR:
    """前 2 輪逐步升到 1e-4；第 3–25 輪 1e-4、第 26–40 輪 2e-5、第 41–50 輪 4e-6。"""
    def __init__(self, optimizer, updates_per_epoch):
        self.optimizer, self.warmup, self.done, self.epoch = optimizer, 2 * updates_per_epoch, 0, 1
        optimizer.register_step_pre_hook(self._before)
        optimizer.register_step_post_hook(self._after)

    def _set(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _before(self, *_):
        if self.epoch <= 2:
            self._set(min((self.done + 1) / self.warmup, 1) * 1e-4)

    def _after(self, *_):
        self.done += 1

    def step(self):
        self.epoch += 1
        if self.epoch > 2:
            self._set(1e-4 if self.epoch <= 25 else 2e-5 if self.epoch <= 40 else 4e-6)


def train_epoch(model, loader, class_weights, optimizer, scaler):
    model.train()
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE), reduction="sum")
    total = weight_total = 0.0
    batches = iter(loader)
    while window := [b for _, b in zip(range(ACCUMULATION), batches)]:
        window_weight = sum(class_weights[y].double().sum().item() for _, y in window)
        for x, y in window:
            with autocast():
                loss = loss_fn(model(x.to(DEVICE)), y.to(DEVICE))
            scaler.scale(loss / window_weight).backward()
            total += loss.item()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        weight_total += window_weight
    return total / weight_total


@torch.inference_mode()
def predict_views(model, views):
    """一張影像的 16 視圖 → 七類機率（各視圖機率取平均）。"""
    with autocast():
        logits = model(views.to(DEVICE))
    return logits.float().softmax(1).mean(0).cpu()


def predict_rows(model, spec, rows, workers=4):
    model.eval()
    loader = DataLoader(SkinDataset(rows, View16(spec["size"], spec["mean"], spec["std"])), batch_size=None, num_workers=workers,
                        generator=torch.Generator())
    return torch.stack([predict_views(model, views) for views, _ in loader]).numpy()


def scores(probabilities, labels):
    """BA 為七類召回率的平均。"""
    prediction, labels = probabilities.argmax(1), np.asarray(labels)
    recall = {c: float((prediction[labels == i] == i).mean()) for i, c in enumerate(CLASSES)}
    return {"BA": float(np.mean(list(recall.values()))), "Accuracy": float((prediction == labels).mean()), "Recall": recall}


def load_trained(spec, build, path=None):
    path = need(path or WEIGHTS / f"{spec['name']}.pth", "請先下載權重，放到「2_模型權重」。")
    model = build(pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return model.to(DEVICE).eval()


def train(spec, build, seed):
    if DEVICE.type != "cuda":
        raise SystemExit("訓練需要 NVIDIA 顯示卡（CUDA）；只做預測可以使用 CPU。")
    train_rows, val_rows = read_split("train"), read_split("validation")
    out = OUTPUT / f"{spec['name']}_seed{seed}"
    if (out / "best.pth").exists():
        raise SystemExit(f"{out} 已有訓練結果，請先移走或改用其他 --seed。")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False

    loader = DataLoader(SkinDataset(train_rows, train_transform(spec["size"], spec["mean"], spec["std"])), batch_size=BATCH,
                        sampler=RandomSampler(train_rows, generator=torch.Generator().manual_seed(seed + 4)),
                        generator=torch.Generator().manual_seed(seed + 100), num_workers=4, prefetch_factor=4,
                        persistent_workers=True, pin_memory=True)
    counts = torch.bincount(torch.tensor([y for _, y in train_rows]), minlength=7)
    class_weights = (len(train_rows) / counts.double()).float()  # 類別越少，權重越大
    model = build(pretrained=True).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec["lr"])
    scheduler = (WarmupStepLR(optimizer, math.ceil(len(loader) / ACCUMULATION)) if spec["warmup"]
                 else torch.optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.5))
    scaler, best = torch.amp.GradScaler("cuda"), -1.0
    print(f"{torch.cuda.get_device_name()}｜訓練 {len(train_rows)} 張、驗證 {len(val_rows)} 張｜開始第 1 輪", flush=True)
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, loader, class_weights, optimizer, scaler)
        scheduler.step()
        if spec["warmup"] and epoch not in SPARSE_EVAL:
            print(f"第 {epoch:2d}/{EPOCHS} 輪  loss={loss:.4f}", flush=True)
            continue
        result = scores(predict_rows(model, spec, val_rows), [y for _, y in val_rows])
        print(f"第 {epoch:2d}/{EPOCHS} 輪  loss={loss:.4f}  驗證 BA={result['BA']:.4f}", flush=True)
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": epoch, "loss": loss, **result}) + "\n")
        if result["BA"] > best:  # 只用驗證集 BA 挑選權重
            best = result["BA"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "seed": seed, "class_names": CLASSES}, out / "best.pth")
    print(f"完成，最佳驗證 BA={best:.4f}，權重：{out / 'best.pth'}")


def show(probabilities):
    for i in np.argsort(-probabilities):
        print(f"{CLASSES[i]:6s} {probabilities[i]:.2%}")


def report(probabilities, rows, split):
    result = scores(probabilities, [y for _, y in rows])
    print(f"{split}（{len(rows)} 張） BA={result['BA']:.2%}  Accuracy={result['Accuracy']:.2%}")
    print("  ".join(f"{c} {r:.2%}" for c, r in result["Recall"].items()))


def parse(can_train=True):
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["train", "eval", "predict"][0 if can_train else 1:], help="train 訓練／eval 評估／predict 預測單張影像")
    p.add_argument("image", nargs="?", help="predict 要用的影像路徑")
    p.add_argument("--split", choices=["validation", "test"], default="test")
    if can_train:
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--weights", help="改用其他權重檔，例如自己訓練的 best.pth")
    args = p.parse_intermixed_args()
    if args.action == "predict":
        need(args.image or "（未指定影像）", "用法：python 程式名稱.py predict 影像路徑")
    return args


def open_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def main(spec, build):
    args = parse()
    if args.action == "train":
        return train(spec, build, args.seed)
    model = load_trained(spec, build, args.weights)
    if args.action == "eval":
        rows = read_split(args.split)
        return report(predict_rows(model, spec, rows), rows, args.split)
    show(predict_views(model, View16(spec["size"], spec["mean"], spec["std"])(open_image(args.image))).numpy())
