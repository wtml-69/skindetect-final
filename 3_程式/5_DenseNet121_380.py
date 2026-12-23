"""DenseNet121，輸入 380×380，七類皮膚病灶分類。
訓練：python 5_DenseNet121_380.py train
評估：python 5_DenseNet121_380.py eval --split test
預測：python 5_DenseNet121_380.py predict 影像.jpg
"""
from torch import nn
from torchvision.models import densenet121

from 共用模組.engine import main

SPEC = dict(name="5_DenseNet121_380", size=380, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], lr=1e-4, warmup=True)


def build(pretrained):
    """ImageNet 預訓練的 DenseNet121，最後一層改為七類。"""
    model = densenet121(weights="IMAGENET1K_V1" if pretrained else None)
    model.classifier = nn.Linear(model.classifier.in_features, 7)
    return model


if __name__ == "__main__":
    main(SPEC, build)
