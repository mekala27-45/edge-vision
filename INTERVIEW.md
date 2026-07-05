# Interview Prep — EdgeVision

Your cheat sheet for defending an on-device inference + quantization project.

## The 30-second pitch

> "EdgeVision runs a real ImageNet classifier — MobileNetV2 — **entirely in the
> browser** via ONNX Runtime Web. The image never touches a server. I quantized
> the model from 14 MB to 3.9 MB so it loads instantly, and I did the quantization
> the right way: static per-channel with calibration. The interesting part is that
> my first attempt (dynamic quantization) actually made it *slower* and dropped
> prediction agreement to 72% — switching to static quantization got me to 90%
> agreement *and* 2.15× faster. Every number is measured on held-out images."

## The numbers (know these)

- **3.6× smaller**: 13.99 MB → 3.90 MB.
- **2.15× faster** (INT8 vs FP32, onnxruntime CPU): 3.94 ms → 1.83 ms.
- **90% top-1 / 92% top-5 agreement** with FP32 on held-out real photos.
- **~80 ms/image in-browser** (WASM, single-threaded) — the real demo latency.

## The hardest problem I solved

**Getting quantization to actually help.** My first pass used dynamic quantization
— the one-liner default. It was a *regression*: 72% top-1 agreement and slower
than FP32. The reason is MobileNetV2's depthwise-separable convolutions, which are
notoriously quantization-sensitive, plus dynamic quant's per-inference
quantize/dequantize overhead with no faster kernel to pay for it.

The fix was **static, per-channel** quantization with a small **calibration set**
of real images, after running ONNX Runtime's pre-processing pass. That pushed
agreement to 90% and — because ORT can now fuse QDQ nodes into int8 kernels — made
it 2.15× faster. The lesson I'd give in an interview: *quantization is not a
one-liner; the method has to match the architecture, and you have to measure.*

## Tradeoffs I'd defend

- **WASM over WebGPU.** WASM runs everywhere today; WebGPU is faster but not
  universally available. For a "works on any device" demo, compatibility wins —
  and I kept it single-threaded to avoid COOP/COEP header requirements so it
  deploys as a plain static site.
- **Agreement, not accuracy, as the fidelity metric.** Without a labeled eval set,
  the honest question is "did quantization change predictions?" — which FP32↔INT8
  agreement answers directly. I measured it on held-out images so it isn't
  self-graded.
- **Ship INT8 only to the browser.** The FP32 model is 14 MB — too heavy to
  download. The 3.9 MB INT8 model is the right size/quality point for the web.
- **Simple preprocessing.** A plain resize (no aspect-preserving crop) so the
  Python and TypeScript implementations are provably identical — training/serving
  parity over a marginal accuracy gain.

## Questions I expect

**"Walk me through INT8 quantization."**
Map float weights/activations to 8-bit integers via a scale (and zero-point).
Per-channel means each conv output channel gets its own scale — important when
channels have very different ranges, as in depthwise convs. Static quantization
determines activation ranges ahead of time from calibration data; dynamic computes
them per inference.

**"Why is it faster after quantization, but only sometimes?"**
Int8 GEMM/conv kernels move less memory and can use SIMD int8 instructions — but
only if the runtime has optimized int8 kernels for that op/hardware *and* the graph
is in a form it can fuse (static QDQ). Dynamic quant on aarch64 didn't hit that
path, so it regressed. Measure, don't assume.

**"How does inference run with no server?"**
ONNX Runtime Web compiles the ORT engine to WebAssembly; the model and WASM binary
are static assets. The browser fetches them once, instantiates a session, and runs
`session.run` on a tensor built from canvas pixels. Zero backend.

**"What's the cost of running client-side?"**
A one-time download (model + WASM, ~15 MB, cached afterward) and CPU time on the
user's device (~80 ms/image here). The win is privacy (image never leaves the
device), zero server cost, and offline capability.

## What I'd do with more time

1. **WebGPU execution provider** — likely a large in-browser speedup over WASM.
2. **A real labeled accuracy eval** (ImageNet val subset) alongside the agreement metric.
3. **Multi-threaded WASM** with COOP/COEP headers where the host allows it.
4. **Webcam mode** for real-time classification, and a top-k confidence threshold.
5. **A smaller/newer backbone** (MobileNetV3, EfficientNet-Lite) and a size/quality sweep.
