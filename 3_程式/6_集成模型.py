"""集成模型：前五個模型的七類機率等權平均。
評估：python 6_集成模型.py eval --split test
預測：python 6_集成模型.py predict 影像.jpg
"""
from importlib import import_module

import numpy as np

from 共用模組.data import View16, read_split
from 共用模組.engine import load_trained, open_image, parse, predict_rows, predict_views, report, show

MEMBERS = ["1_EfficientNet-B3_300", "2_EfficientNet-B3_380", "3_EfficientNet-B4_380",
           "4_ConvNeXtV2-Tiny_384", "5_DenseNet121_380"]


def main():
    args = parse(can_train=False)
    rows = read_split(args.split) if args.action == "eval" else None
    image = open_image(args.image) if args.action == "predict" else None
    results = []
    for name in MEMBERS:
        print(f"執行 {name} …", flush=True)
        member = import_module(name)
        spec, model = member.SPEC, load_trained(member.SPEC, member.build)
        results.append(predict_rows(model, spec, rows) if rows else
                       predict_views(model, View16(spec["size"], spec["mean"], spec["std"])(image)).numpy())
    average = np.mean(results, axis=0)
    report(average, rows, args.split) if rows else show(average)


if __name__ == "__main__":
    main()
