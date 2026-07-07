<div align="center">

# 📱 EdgeVision

**Real ImageNet classification running 100% in your browser — no server, no API, no GPU. A MobileNetV2 quantized to INT8 and executed client-side via ONNX Runtime Web (WASM).**

[![CI](https://github.com/mekala27-45/edge-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/mekala27-45/edge-vision/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178c6.svg)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-5-646cff.svg)](https://vitejs.dev/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

### ▶️ [**Live demo — classify an image in your browser**](https://mekala27-45.github.io/edge-vision/)

</div>

> **The wow:** upload a photo and a 1000-class ImageNet model classifies it **entirely on your device** — the image never leaves the browser. The model is quantized from 14 MB to **3.9 MB** so it loads instantly, and the quantization is done the *right* way (static, per-channel, calibrated) with **measured** before/after numbers.

---

## What it demonstrates

- **Model optimization for the edge.** Export MobileNetV2 → ONNX, then **static per-channel INT8 quantization** calibrated on real images. Rigorous before/after benchmarks below.
- **Real client-side inference.** ONNX Runtime Web (WASM, single-threaded → no COOP/COEP headers needed) runs the model in the browser. Verified end-to-end: a random photo classifies in ~80 ms with coherent top-5 predictions.
- **Deploy-anywhere.** A static bundle (model + WASM inlined) — hostable on Vercel / GitHub Pages / any CDN with zero backend.
- **Two clean codebases, both checked.** A typed Python pipeline (`ruff`/`black`/`mypy`, pytest) and a typed React/TS app (`tsc`, Prettier, Vite build) — wired into one CI.

## Results — measured, honest

Static per-channel INT8 quantization, calibrated on 20 real photos, evaluated on 20 **held-out** photos. Latency is ONNX Runtime on CPU (native), averaged over 30 runs.

| | FP32 | INT8 | Change |
|---|---:|---:|---:|
| **Model size** | 13.99 MB | **3.90 MB** | **3.6× smaller** |
| **Latency** (onnxruntime CPU) | 3.94 ms | **1.83 ms** | **2.15× faster** |
| **Top-1 agreement** with FP32 | — | **90%** | — |
| **Top-5 agreement** with FP32 | — | **92%** | — |

**Why static, not dynamic, quantization?** MobileNetV2's depthwise-separable convolutions are quantization-sensitive. Dynamic quantization scored only **72%** top-1 agreement *and was slower*; switching to **static per-channel** quantization (with calibration) lifted agreement to **90%** and made INT8 **2.15× faster** — ONNX Runtime fuses the QDQ nodes into int8 kernels. That's the headline engineering decision, and it's measured, not assumed.

*In the browser (WASM, single-threaded) the same INT8 model runs at ~**80 ms/image** — slower than native onnxruntime, but it needs no server at all.*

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

**Build the model** (Docker — no host Python needed):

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

**▶️ https://mekala27-45.github.io/edge-vision/** — deployed to GitHub Pages via the
[`deploy-pages.yml`](.github/workflows/deploy-pages.yml) workflow. Everything runs
client-side; there is no backend. Works on desktop and mobile.

## Attribution & license

MobileNetV2 weights from `torchvision` (ImageNet-1k). Benchmark photos from
[Lorem Picsum](https://picsum.photos). Code under the [MIT License](LICENSE).
