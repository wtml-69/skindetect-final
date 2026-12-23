"""ConvNeXt V2-Tiny，輸入 384×384，七類皮膚病灶分類。
訓練：python 4_ConvNeXtV2-Tiny_384.py train
評估：python 4_ConvNeXtV2-Tiny_384.py eval --split test
預測：python 4_ConvNeXtV2-Tiny_384.py predict 影像.jpg
"""
import timm

from 共用模組.engine import main

SPEC = dict(name="4_ConvNeXtV2-Tiny_384", size=384, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], lr=1e-4, warmup=True)


def build(pretrained):
    """ImageNet 預訓練的 ConvNeXt V2-Tiny，最後一層改為七類。"""
    model = timm.create_model("convnextv2_tiny.fcmae_ft_in22k_in1k_384", pretrained=pretrained)
    model.reset_classifier(7)
    return model


if __name__ == "__main__":
    main(SPEC, build)
