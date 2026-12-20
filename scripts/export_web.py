"""Export the trained model for the in-browser demo (web_demo/).

    python scripts/export_web.py [--run resnet18_main_s0]

Writes
  web_demo/fruit.onnx   ResNet-18 with two outputs: logits (1x5) and the last feature map (1x512x7x7)
  web_demo/meta.json    classes, temperature T, abstain threshold, weights of the final linear layer

Why the feature map: for ResNet-18 the class score is  W_c . mean(A) + b_c,  so the Grad-CAM gradient
d score_c / d A_k equals W_ck / 49 everywhere. Grad-CAM therefore reduces to ReLU(sum_k W_ck * A_k),
which the browser computes from A and W without any backward pass.

The script checks that ONNX Runtime gives the same logits as PyTorch on random input.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import CLASSES, build_model  # noqa: E402


class WithFeatures(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        m = self.m
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        feats = m.layer4(m.layer3(m.layer2(m.layer1(x))))       # 1 x 512 x 7 x 7
        logits = m.fc(torch.flatten(m.avgpool(feats), 1))
        return logits, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="resnet18_main_s0")
    ap.add_argument("--out", default="web_demo")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ck = torch.load(f"checkpoints/{a.run}.pt", map_location="cpu")
    assert ck["arch"] == "resnet18", "the web demo needs the ResNet-18 model"
    model = build_model("resnet18", pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    wrapped = WithFeatures(model).eval()

    onnx_path = os.path.join(a.out, "fruit.onnx")
    x = torch.randn(1, 3, 224, 224)
    try:
        torch.onnx.export(wrapped, (x,), onnx_path, input_names=["image"],
                          output_names=["logits", "features"], opset_version=17, dynamo=False)
    except Exception as e:  # newer torch: only the dynamo exporter
        print("legacy exporter unavailable, using dynamo:", type(e).__name__)
        torch.onnx.export(wrapped, (x,), onnx_path, input_names=["image"],
                          output_names=["logits", "features"], opset_version=18, dynamo=True)

    # keep everything in ONE file (a browser fetches a single .onnx)
    import onnx
    proto = onnx.load(onnx_path, load_external_data=True)
    onnx.save(proto, onnx_path, save_as_external_data=False)
    if os.path.exists(onnx_path + ".data"):
        os.remove(onnx_path + ".data")

    # check: ONNX Runtime == PyTorch
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    xs = torch.randn(4, 1, 3, 224, 224)
    diff = 0.0
    for xi in xs:
        with torch.no_grad():
            ref = model(xi).numpy()
        got = sess.run(["logits"], {"image": xi.numpy()})[0]
        diff = max(diff, float(np.abs(ref - got).max()))
    print(f"max |logit difference| ONNX vs PyTorch: {diff:.2e}")
    assert diff < 1e-3, "export mismatch"

    meta = {
        "run": a.run,
        "classes": CLASSES,
        "T": json.load(open(f"results/calibration_{a.run}.json"))["T"],
        "threshold": json.load(open(f"results/selective_{a.run}.json"))["threshold"],
        "fc_weight": model.fc.weight.detach().numpy().round(6).tolist(),   # 5 x 512
        "img_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"))
    print(f"saved {onnx_path} ({os.path.getsize(onnx_path) / 1e6:.1f} MB) and meta.json "
          f"| T = {meta['T']:.3f} | threshold = {meta['threshold']:.3f}")


if __name__ == "__main__":
    main()
