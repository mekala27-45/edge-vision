import { useCallback, useEffect, useRef, useState } from "react";

import {
  type Benchmark,
  classify,
  loadBenchmark,
  loadLabels,
  loadModel,
  type Prediction,
  preprocess,
} from "./inference";

type Status = "loading" | "ready" | "error";

function loadImage(src: string, crossOrigin?: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    if (crossOrigin) img.crossOrigin = crossOrigin;
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load image"));
    img.src = src;
  });
}

export default function App() {
  const [status, setStatus] = useState<Status>("loading");
  const [labels, setLabels] = useState<string[]>([]);
  const [benchmark, setBenchmark] = useState<Benchmark | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [latency, setLatency] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    (async () => {
      try {
        const [, lbls, bench] = await Promise.all([loadModel(), loadLabels(), loadBenchmark()]);
        setLabels(lbls);
        setBenchmark(bench);
        setStatus("ready");
      } catch {
        setStatus("error");
      }
    })();
  }, []);

  const run = useCallback(
    async (img: HTMLImageElement, previewUrl: string) => {
      setBusy(true);
      setPreview(previewUrl);
      try {
        const { predictions: preds, latencyMs } = await classify(preprocess(img), labels);
        setPredictions(preds);
        setLatency(latencyMs);
      } finally {
        setBusy(false);
      }
    },
    [labels],
  );

  const onFile = useCallback(
    async (file: File) => {
      const url = URL.createObjectURL(file);
      await run(await loadImage(url), url);
    },
    [run],
  );

  const onRandom = useCallback(async () => {
    const url = `https://picsum.photos/384?random=${Date.now()}`;
    const img = await loadImage(url, "anonymous");
    await run(img, url);
  }, [run]);

  return (
    <div className="app">
      <header>
        <h1>EdgeVision</h1>
        <p className="tagline">
          A quantized MobileNetV2 running <strong>100% in your browser</strong> — no server, no API,
          no GPU.
        </p>
        <div className="chips">
          <span className="chip">ONNX Runtime Web · WASM</span>
          {benchmark && <span className="chip">INT8 · {benchmark.size_int8_mb.toFixed(1)} MB</span>}
          {benchmark && (
            <span className="chip accent">{benchmark.size_reduction_x}× smaller than FP32</span>
          )}
        </div>
      </header>

      {status === "loading" && <p className="status">Loading model…</p>}
      {status === "error" && (
        <p className="status error">Failed to load the model. Check your connection and reload.</p>
      )}

      {status === "ready" && (
        <>
          <section className="controls">
            <button className="primary" onClick={() => fileInput.current?.click()} disabled={busy}>
              Upload an image
            </button>
            <button onClick={onRandom} disabled={busy}>
              🎲 Random photo
            </button>
            <input
              ref={fileInput}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])}
            />
          </section>

          <section className="result">
            <div className="preview">
              {preview ? (
                <img src={preview} alt="input" />
              ) : (
                <div className="placeholder">Upload or generate an image to classify</div>
              )}
            </div>

            <div className="predictions">
              {busy && <p className="status">Running inference…</p>}
              {!busy &&
                predictions.map((p) => (
                  <div className="pred" key={p.index}>
                    <div className="pred-row">
                      <span className="pred-label">{p.label}</span>
                      <span className="pred-prob">{(p.prob * 100).toFixed(1)}%</span>
                    </div>
                    <div className="bar">
                      <div className="bar-fill" style={{ width: `${p.prob * 100}%` }} />
                    </div>
                  </div>
                ))}
              {latency !== null && !busy && (
                <p className="latency">Inference: {latency.toFixed(1)} ms (in-browser)</p>
              )}
            </div>
          </section>

          {benchmark && (
            <section className="benchmark">
              <h2>Measured optimization</h2>
              <div className="stats">
                <Stat value={`${benchmark.size_reduction_x}×`} label="smaller" />
                <Stat
                  value={`${(benchmark.latency_fp32_ms / benchmark.latency_int8_ms).toFixed(1)}×`}
                  label="faster (CPU)"
                />
                <Stat
                  value={`${(benchmark.top1_agreement * 100).toFixed(0)}%`}
                  label="top-1 agreement"
                />
              </div>
              <p className="note">
                FP32 {benchmark.size_fp32_mb.toFixed(1)} MB → INT8{" "}
                {benchmark.size_int8_mb.toFixed(1)} MB · static per-channel quantization, calibrated
                on real images.
              </p>
            </section>
          )}
        </>
      )}

      <footer>
        MobileNetV2 (ImageNet-1k) · exported to ONNX, quantized to INT8 · runs client-side.
      </footer>
    </div>
  );
}

function Stat({ value, label }: { value: string; label: string }) {
  return (
    <div className="stat">
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
    </div>
  );
}
