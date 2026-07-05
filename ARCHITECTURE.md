# Architecture & Design Decisions

EdgeVision is two small codebases joined by a contract:

```
model/ (Python)  ──produces──►  mobilenetv2_int8.onnx + imagenet-labels.json  ──consumed by──►  web/ (TypeScript)
```

The contract is the ONNX graph **and the preprocessing** — both sides must agree
exactly on how pixels become a tensor, or predictions silently diverge.

## Key decisions

### 1. MobileNetV2 as the model
It's designed for mobile/edge: depthwise-separable convolutions keep it small and
fast, it's pretrained on ImageNet-1k (1000 real classes, not a toy set), and it's
a realistic target for the "shrink it for the browser" exercise.

### 2. Static per-channel INT8 — the central engineering call
The whole point of the project is quantization done *correctly*.

- **Dynamic quantization** (weights quantized, activations on the fly) is the easy
  default. On MobileNetV2 it scored **72% top-1 agreement** with FP32 **and was
  slower** (38 ms vs 4 ms) — its depthwise convs quantize badly, and the
  quantize/dequantize overhead isn't offset by faster kernels.
- **Static per-channel quantization** calibrates activation ranges on real images
  and quantizes per output-channel. Agreement jumped to **90%**, and INT8 became
  **2.15× faster** than FP32 because ONNX Runtime fuses the QDQ nodes into int8
  kernels. We also run ORT's `quant_pre_process` (shape inference + graph opt)
  first, as the quantizer recommends.

Both numbers are measured on **held-out** images (calibration and evaluation sets
are disjoint), so the fidelity figure isn't self-graded.

### 3. Fidelity measured as FP32↔INT8 agreement
There's no labeled eval set here, and none is needed to answer the real question:
*did quantization change the model's behavior?* We compare the INT8 model's top-1
and top-5 predictions against the FP32 model's on real photos. It's an honest,
label-free fidelity metric.

### 4. ONNX Runtime Web (WASM), single-threaded
- **WASM** runs on every browser with no GPU requirement; WebGPU would be faster
  but isn't universally available.
- **Single-threaded** (`numThreads = 1`) avoids `SharedArrayBuffer`, which needs
  cross-origin isolation (COOP/COEP headers). Staying single-threaded means the
  static bundle runs on any host — Vercel, GitHub Pages — with no header config.
- The WASM binary is **bundled by Vite** (resolved via `import.meta.url`), so the
  deploy is fully self-contained: no CDN dependency at runtime.

### 5. Preprocessing parity
`preprocess.py` and `inference.ts` implement the *same* steps: resize to 224×224,
scale to [0,1], subtract the ImageNet mean, divide by std, lay out as CHW. Kept
deliberately simple (a plain resize, no aspect-preserving crop) precisely so the
two implementations can be verified identical by eye.

### 6. The model is a committed static asset
`web/public/models/mobilenetv2_int8.onnx` (3.9 MB) is committed so the deployed
site is self-serving. The 14 MB FP32 model is a build artifact (git-ignored) used
only for benchmarking.

## Observability / correctness

- The Python side is typed (`mypy`) and unit-tests preprocessing and the fidelity
  metrics; the full export→quantize→benchmark runs via one command and writes
  `reports/benchmark.json`.
- The TS side is typed (`tsc --noEmit`), Prettier-checked, and Vite-built in CI.
- The demo was verified end-to-end in a real browser: model loads, a photo
  classifies client-side in ~80 ms with coherent predictions.

## Deliberate non-goals

- **No WebGPU** yet — WASM maximizes compatibility; WebGPU is the speed upgrade.
- **No training** — this is a deployment/optimization project; the model is a
  pretrained, well-understood baseline.
- **No aspect-preserving crop** — parity and simplicity over a marginal accuracy gain.
