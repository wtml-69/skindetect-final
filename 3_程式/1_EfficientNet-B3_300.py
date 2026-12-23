"""EfficientNet-B3，輸入 300×300，七類皮膚病灶分類。
訓練：python 1_EfficientNet-B3_300.py train
評估：python 1_EfficientNet-B3_300.py eval --split test
預測：python 1_EfficientNet-B3_300.py predict 影像.jpg
"""
from efficientnet_pytorch import EfficientNet
from torch import nn

from 共用模組.engine import main

SPEC = dict(name="1_EfficientNet-B3_300", size=300, mean=[0, 0, 0], std=[1, 1, 1], lr=1.5e-5, warmup=False)


def build(pretrained):
    """ImageNet 預訓練的 EfficientNet-B3，最後一層改為七類。"""
    create = EfficientNet.from_pretrained if pretrained else EfficientNet.from_name
    model = create("efficientnet-b3", image_size=SPEC["size"])
    model._fc = nn.Linear(model._fc.in_features, 7)
    return model


if __name__ == "__main__":
    main(SPEC, build)
