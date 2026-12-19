// In-browser inference with ONNX Runtime Web (WASM). No server round-trips.
import * as ort from "onnxruntime-web";

// Single-threaded WASM: no SharedArrayBuffer, so no COOP/COEP headers are needed
// and the static build runs on any host (Vercel, GitHub Pages, ...). The WASM
// binary is bundled by Vite (resolved via import.meta.url) — fully self-contained.
ort.env.wasm.numThreads = 1;

const SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
export interface Prediction {
  label: string;
  prob: number;
  index: number;
}

export interface Benchmark {
  size_fp32_mb: number;
  size_int8_mb: number;
  size_reduction_x: number;
  top1_agreement: number;
  top5_agreement: number;
  latency_fp32_ms: number;
  latency_int8_ms: number;
}

let session: ort.InferenceSession | null = null;

export async function loadModel(modelUrl: string): Promise<void> {
  session = await ort.InferenceSession.create(modelUrl, { executionProviders: ["wasm"] });
}

// Normalize the same 224 × 224 RGB input shown in the comparison.
export function normalize(data: Uint8ClampedArray): Float32Array {
  const out = new Float32Array(3 * SIZE * SIZE);
  const plane = SIZE * SIZE;
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      const v = data[i * 4 + c] / 255;
      out[c * plane + i] = (v - MEAN[c]) / STD[c];
    }
  }
  return out;
}

function softmax(xs: Float32Array): number[] {
  let max = -Infinity;
  for (const x of xs) max = Math.max(max, x);
  const exps = Array.from(xs, (x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export async function classify(
  input: Float32Array,
  labels: string[],
  topK = 5,
): Promise<{ predictions: Prediction[]; latencyMs: number; probabilities: number[] }> {
  if (!session) throw new Error("Model not loaded");
  const tensor = new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]);
  const start = performance.now();
  const output = await session.run({ input: tensor }).finally(() => tensor.dispose());
  const latencyMs = performance.now() - start;
  const logits = (output.logits.data as Float32Array).slice();
  for (const value of Object.values(output)) value.dispose();
  if (logits.length !== 1000 || logits.length !== labels.length || !logits.every(Number.isFinite)) {
    throw new Error("Expected one finite output per ImageNet class.");
  }
  const probs = softmax(logits);
  const predictions = probs
    .map((prob, index) => ({ prob, index, label: labels[index] ?? String(index) }))
    .sort((a, b) => b.prob - a.prob)
    .slice(0, topK);
  return { predictions, latencyMs, probabilities: probs };
}
