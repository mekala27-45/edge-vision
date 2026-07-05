"""Build pipeline: export → quantize → benchmark, writing the web assets.

Outputs:
  web/public/models/mobilenetv2_int8.onnx   the model the browser loads (committed)
  web/public/imagenet-labels.json           class names (committed)
  reports/benchmark.json                     measured size/fidelity/latency
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from edgevision.benchmark import run_benchmark
from edgevision.export import export_fp32, imagenet_labels
from edgevision.images import fetch_seeded_images
from edgevision.preprocess import preprocess
from edgevision.quantize import quantize_int8_static

MODEL_DIR = Path(__file__).resolve().parents[2]  # .../model
REPO_ROOT = MODEL_DIR.parent  # .../edge-vision
N_IMAGES = 40
N_CALIBRATION = 20  # first half calibrates; second half is held out for fidelity


def main() -> None:
    build_dir = MODEL_DIR / "build"
    web_public = REPO_ROOT / "web" / "public"
    web_models = web_public / "models"
    reports = REPO_ROOT / "reports"

    print("Exporting MobileNetV2 -> ONNX (fp32)…")
    fp32 = export_fp32(build_dir / "mobilenetv2_fp32.onnx")

    print(f"Fetching {N_IMAGES} real photos (calibration + held-out eval)…")
    images = fetch_seeded_images(N_IMAGES, cache_dir=build_dir / "images")
    tensors = [preprocess(im) for im in images]
    calibration = tensors[:N_CALIBRATION]
    eval_batch = np.concatenate(tensors[N_CALIBRATION:], axis=0)

    print("Quantizing -> INT8 (static, per-channel, calibrated)…")
    int8 = quantize_int8_static(fp32, web_models / "mobilenetv2_int8.onnx", calibration)

    web_public.mkdir(parents=True, exist_ok=True)
    (web_public / "imagenet-labels.json").write_text(
        json.dumps(imagenet_labels()), encoding="utf-8"
    )

    print("Benchmarking on the held-out images…")
    metrics = run_benchmark(fp32, int8, eval_batch)

    reports.mkdir(parents=True, exist_ok=True)
    report_json = json.dumps(metrics, indent=2)
    (reports / "benchmark.json").write_text(report_json, encoding="utf-8")
    # Also expose it as a web asset so the UI can display the real numbers.
    (web_public / "benchmark.json").write_text(report_json, encoding="utf-8")

    print(report_json)
    print(f"web model: {int8}")


if __name__ == "__main__":
    main()
