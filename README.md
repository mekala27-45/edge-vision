<div align="center">

# EdgeVision

**ImageNet classification that runs entirely in the browser, with no server, API or GPU. A MobileNetV2 quantized to INT8 and run client-side with ONNX Runtime Web (WASM).**

[![CI](https://github.com/mekala27-45/edge-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/mekala27-45/edge-vision/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178c6.svg)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-5-646cff.svg)](https://vitejs.dev/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Live demo: classify an image in your browser](https://mekala27-45.github.io/edge-vision/)

</div>

Upload a photo and a 1000-class ImageNet model classifies it on your device. The image never leaves the browser. Static per-channel INT8 quantization, calibrated on real photos, shrinks the model from 14 MB to 3.9 MB, and the before and after numbers below are measured.

## What it demonstrates

- **Model optimization for the edge.** Export MobileNetV2 to ONNX, then apply static per-channel INT8 quantization calibrated on real images. Before and after benchmarks are below.
- **Client-side inference.** ONNX Runtime Web runs the model in the browser on single-threaded WASM, so the host needs no COOP or COEP headers. A random photo classifies in about 80 ms with sensible top-5 predictions.
- **Static hosting.** One static bundle with the model and WASM inlined. It runs on GitHub Pages, Vercel or any CDN with no backend.
- **Two codebases, one CI.** A typed Python pipeline (ruff, black, mypy, pytest) and a typed React and TypeScript app (tsc, Prettier, Vite build).

## Results

Static per-channel INT8 quantization, calibrated on 20 real photos, evaluated on 20 **held-out** photos. Latency is ONNX Runtime on CPU (native), averaged over 30 runs.

| | FP32 | INT8 | Change |
|---|---:|---:|---:|
| **Model size** | 13.99 MB | **3.90 MB** | **3.6× smaller** |
| **Latency** (onnxruntime CPU) | 3.94 ms | **1.83 ms** | **2.15× faster** |
| **Top-1 agreement** with FP32 | n/a | **90%** | n/a |
| **Top-5 agreement** with FP32 | n/a | **92%** | n/a |

**Why static rather than dynamic quantization?** MobileNetV2's depthwise-separable convolutions are sensitive to quantization. Dynamic quantization reached only **72%** top-1 agreement and ran slower. Static per-channel quantization with calibration raised agreement to **90%** and made INT8 **2.15× faster**, because ONNX Runtime fuses the QDQ nodes into int8 kernels.

In the browser, on single-threaded WASM, the same INT8 model takes about **80 ms per image**. That is slower than native onnxruntime, but it needs no server.

## Architecture

```mermaid
flowchart LR
    A[MobileNetV2<br/>torchvision] --> B[ONNX export<br/>fp32]
    B --> C[static INT8<br/>per-channel, calibrated]
    C --> D[(mobilenetv2_int8.onnx<br/>3.9 MB)]
    D --> E[ONNX Runtime Web<br/>WASM]
    E --> F[browser: top-5 predictions<br/>client-side]
    B --> G[benchmark<br/>size · fidelity · latency]
```

See **[ARCHITECTURE.md](ARCHITECTURE.md)**.

## Quickstart

**Build the model** with Docker, no local Python needed:

```bash
cd model
docker build -t edgevision-model .
docker run --rm -v "$PWD/..":/repo -w /repo/model edgevision-model
# -> writes web/public/models/mobilenetv2_int8.onnx + reports/benchmark.json
```

**Run the web app** (Node 18+):

```bash
cd web
npm install
npm run dev        # http://localhost:5173
npm run build      # static bundle in web/dist  -> deploy to Vercel / Pages
```

## Layout

```
model/                       Python: export + quantize + benchmark
  src/edgevision/
    preprocess.py            ImageNet preprocessing (mirrored in TS)
    export.py                MobileNetV2 -> ONNX
    quantize.py              static per-channel INT8
    benchmark.py             size / fidelity / latency
    build.py                 one-command pipeline
web/                         Vite + React + TypeScript
  src/inference.ts           ONNX Runtime Web: load, preprocess, classify
  src/App.tsx                the UI
  public/models/*.onnx       the committed INT8 model (served statically)
```

## Tech stack

PyTorch · torchvision · ONNX · ONNX Runtime (quantization) · React 18 · TypeScript · Vite · ONNX Runtime Web (WASM) · Docker · GitHub Actions

## Live demo

https://mekala27-45.github.io/edge-vision/ is deployed to GitHub Pages by the
[`deploy-pages.yml`](.github/workflows/deploy-pages.yml) workflow. Everything runs
client-side, with no backend, on desktop and mobile.

## Attribution & license

MobileNetV2 weights from `torchvision` (ImageNet-1k). Benchmark photos from
[Lorem Picsum](https://picsum.photos). Code under the [MIT License](LICENSE).
