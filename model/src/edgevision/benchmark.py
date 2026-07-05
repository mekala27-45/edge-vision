"""Before/after benchmarks: size, fidelity (FP32 vs INT8 agreement), and latency.

Fidelity is measured as agreement between the FP32 and INT8 models — no ground-truth
labels needed, and it directly answers "did quantization change the predictions?".
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray


def logits_for(session: ort.InferenceSession, batch: NDArray[np.float32]) -> NDArray[np.float32]:
    """Run the model per-sample and stack logits into (N, num_classes)."""
    outs = [session.run(None, {"input": batch[i : i + 1]})[0][0] for i in range(len(batch))]
    return np.stack(outs).astype(np.float32)


def top1_agreement(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    return float(np.mean(a.argmax(axis=1) == b.argmax(axis=1)))


def topk_agreement(a: NDArray[np.float32], b: NDArray[np.float32], k: int) -> float:
    ta = np.argsort(-a, axis=1)[:, :k]
    tb = np.argsort(-b, axis=1)[:, :k]
    overlaps = [len(set(ta[i]) & set(tb[i])) / k for i in range(len(a))]
    return float(np.mean(overlaps))


def mean_latency_ms(
    session: ort.InferenceSession, x: NDArray[np.float32], runs: int = 30, warmup: int = 5
) -> float:
    for _ in range(warmup):
        session.run(None, {"input": x})
    start = time.perf_counter()
    for _ in range(runs):
        session.run(None, {"input": x})
    return (time.perf_counter() - start) / runs * 1000.0


def size_mb(path: Path) -> float:
    return path.stat().st_size / 1e6


def run_benchmark(fp32_path: Path, int8_path: Path, batch: NDArray[np.float32]) -> dict[str, float]:
    """Compute size / fidelity / latency for the FP32 and INT8 models."""
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    logits_fp32 = logits_for(sess_fp32, batch)
    logits_int8 = logits_for(sess_int8, batch)

    fp32_mb = size_mb(fp32_path)
    int8_mb = size_mb(int8_path)
    one = batch[:1]
    return {
        "images": float(len(batch)),
        "size_fp32_mb": round(fp32_mb, 3),
        "size_int8_mb": round(int8_mb, 3),
        "size_reduction_x": round(fp32_mb / int8_mb, 2),
        "top1_agreement": round(top1_agreement(logits_fp32, logits_int8), 4),
        "top5_agreement": round(topk_agreement(logits_fp32, logits_int8, 5), 4),
        "latency_fp32_ms": round(mean_latency_ms(sess_fp32, one), 2),
        "latency_int8_ms": round(mean_latency_ms(sess_int8, one), 2),
    }
