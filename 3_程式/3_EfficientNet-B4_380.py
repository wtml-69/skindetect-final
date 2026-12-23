"""EfficientNet-B4，輸入 380×380，七類皮膚病灶分類。
訓練：python 3_EfficientNet-B4_380.py train
評估：python 3_EfficientNet-B4_380.py eval --split test
預測：python 3_EfficientNet-B4_380.py predict 影像.jpg
"""
from efficientnet_pytorch import EfficientNet
from torch import nn

from 共用模組.engine import main

SPEC = dict(name="3_EfficientNet-B4_380", size=380, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], lr=1e-4, warmup=True)


def build(pretrained):
    """ImageNet 預訓練的 EfficientNet-B4，最後一層改為七類。"""
    create = EfficientNet.from_pretrained if pretrained else EfficientNet.from_name
    model = create("efficientnet-b4", image_size=SPEC["size"])
    model._fc = nn.Linear(model._fc.in_features, 7)
    return model


if __name__ == "__main__":
    main(SPEC, build)
