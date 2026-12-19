import { useEffect, useRef, useState } from "react";
import type { Reply, Work } from "./engine";
import type { Benchmark } from "./inference";
import type { Report, Sample } from "./report";
import { variants, perturb } from "./variants";

type Outcome = { pixels: Uint8ClampedArray; report: Report };
const samples = [
  { id: "chelsea", name: "Cat" },
  { id: "coffee", name: "Coffee" },
] as const;

const percent = (p: number) => (p > 0 && p < 0.0005 ? "<0.1%" : (100 * p).toFixed(1) + "%");
const fixed = (v: number) => v.toFixed(3);
const sourceName: Record<Sample, string> = {
  coffee: "Coffee",
  chelsea: "Cat",
  local: "Your image",
  random: "Random photo",
};

async function readPixels(sample: Sample, file?: File) {
  if (file && (!/^image\/(jpeg|png|webp|avif)$/i.test(file.type) || file.size > 15 * 1024 * 1024))
    throw new Error("Choose a JPEG, PNG, WebP or AVIF up to 15 MB.");
  const img = new Image();
  if (sample === "random") img.crossOrigin = "anonymous";
  const url = file
    ? URL.createObjectURL(file)
    : sample === "random"
      ? "https://picsum.photos/384?random=" + Date.now()
      : "./samples/" + sample + ".png";
  try {
    img.src = url;
    await img.decode();
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 224;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) throw new Error();
    ctx.drawImage(img, 0, 0, 224, 224);
    return ctx.getImageData(0, 0, 224, 224).data;
  } catch {
    throw new Error(
      sample === "random"
        ? "The online photo is unavailable. Try a bundled sample."
        : "Could not read this image. Try another photo.",
    );
  } finally {
    if (file) URL.revokeObjectURL(url);
  }
}

export default function App() {
  const [active, setActive] = useState<Sample>("chelsea");
  const [result, setResult] = useState<Outcome | null>(null);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");
  const [benchmark, setBenchmark] = useState<Benchmark | null>(null);
  const worker = useRef<Worker | null>(null);
  const job = useRef(0);
  const file = useRef<HTMLInputElement>(null);
  const timeout = useRef<number | undefined>(undefined);
  function stop() {
    ++job.current;
    clearTimeout(timeout.current);
    worker.current?.terminate();
    worker.current = null;
  }
  async function run(sample: Sample, upload?: File) {
    if (!result) stop();
    const ticket = ++job.current;
    setResult(null);
    setProgress(0);
    setError("");
    setActive(sample);
    function fail(message: string) {
      if (ticket !== job.current) return;
      stop();
      setError(message);
    }
    timeout.current = window.setTimeout(
      () => fail("This run took over a minute. Try again with a smaller image."),
      60000,
    );
    let pixels: Uint8ClampedArray;
    try {
      pixels = await readPixels(sample, upload);
    } catch (err) {
      fail(err instanceof Error ? err.message : "Could not open the image.");
      return;
    }
    if (ticket !== job.current) return;
    try {
      const engine = (worker.current ??= new Worker(new URL("./engine.ts", import.meta.url), {
        type: "module",
      }));
      engine.onerror = () => fail("The inference worker stopped. Try a sample again.");
      engine.onmessage = ({ data }: MessageEvent<Reply>) => {
        if (ticket !== job.current) return;
        if ("error" in data) fail(data.error);
        else if ("progress" in data) setProgress(data.progress);
        else {
          clearTimeout(timeout.current);
          setResult({ pixels, report: data.report });
          engine.onmessage = null;
        }
      };
      const request: Work = { sample, pixels, base: document.baseURI };
      engine.postMessage(request);
    } catch {
      fail("This browser could not start the model. Try a browser with WebAssembly support.");
    }
  }
  useEffect(() => {
    void run("chelsea");
    void fetch("./benchmark.json")
      .then((r) => r.json())
      .then(setBenchmark)
      .catch(() => {});
    return stop;
  }, []);
  return (
    <main>
      <header className="mast">
        <div className="brand">
          <span aria-hidden className="icon"></span>EdgeVision
        </div>
        <a href="https://github.com/mekala27-45/edge-vision">
          View source <span aria-hidden>↗</span>
        </a>
      </header>
      <div className="intro">
        <div className="kicker">
          <span className="dot" /> MobileNetV2 · INT8 · On device
        </div>
        <h1>Same image, same prediction?</h1>
        <p>
          See what happens to a classifier’s first choice when the light, color or detail changes.
        </p>
      </div>
      <nav aria-label="Image source">
        {samples.map((s) => (
          <button
            key={s.id}
            data-sample={s.id}
            aria-pressed={s.id === active}
            onClick={() => run(s.id)}
          >
            <img src={"./samples/" + s.id + ".png"} alt="" width="28" height="28" />
            {s.name}
          </button>
        ))}
        <button className="upload" onClick={() => file.current?.click()}>
          Choose image
        </button>
        <input
          type="file"
          hidden
          ref={file}
          accept="image/png,image/jpeg,image/webp,image/avif"
          onChange={(e) => {
            const selected = e.target.files?.[0];
            e.target.value = "";
            if (selected) void run("local", selected);
          }}
        />
        <button className="plain" onClick={() => run("random")}>
          Random from Picsum ↗
        </button>
      </nav>
      <p className="note privacy">
        Your image stays in this tab. The random option requests a photo from Picsum.
      </p>
      {!result && !error && (
        <div className="waiting" role="status">
          <strong>
            {progress
              ? "Comparing predictions"
              : "Preparing " + sourceName[active].toLowerCase() + " and model"}
            …
          </strong>
          <progress max={9} value={progress} />
          <p>{progress} of 9 predictions complete</p>
          <button
            onClick={() => {
              stop();
              setError("Run canceled. Select an image to start again.");
            }}
          >
            Cancel
          </button>
        </div>
      )}
      {error && (
        <div className="waiting" role="alert">
          <p>{error}</p>
          <button onClick={() => run("chelsea")}>Try cat sample</button>
        </div>
      )}
      {result && <Results {...result} />}
      <details className="methods">
        <summary>Model, measurements and limits</summary>
        <p>
          The browser resizes the photo to 224 × 224 pixels. Each trial starts with those pixels. A
          Web Worker runs the same 1,000-class model nine times. The eight altered views are
          correlated examples from one photo. Matching the first label measures consistency.
          Accuracy requires labeled data.
        </p>
        <p>
          Distribution shift uses Jensen-Shannon divergence across all 1,000 probabilities. Zero
          bits means identical scores and one bit means disjoint distributions. Model timing covers
          each inference call only. Browser, device and warm-up affect it.
        </p>
        {benchmark && (
          <p>
            In the separate CPU benchmark, quantization reduced the model from{" "}
            {benchmark.size_fp32_mb.toFixed(2)} MB to {benchmark.size_int8_mb.toFixed(2)} MB. The
            INT8 model agreed with the original model’s top choice on{" "}
            {percent(benchmark.top1_agreement)} of 20 held-out photos. Mean latency changed from{" "}
            {benchmark.latency_fp32_ms} to {benchmark.latency_int8_ms} ms.{" "}
            <a href="./benchmark.json">Benchmark data</a>
          </p>
        )}
        <p>
          Sample photos from{" "}
          <a href="https://scikit-image.org/docs/0.20.x/api/skimage.data.html">scikit-image</a>.
          Chelsea by Stefan van der Walt and coffee by Rachel Michetti, both CC0.
        </p>
      </details>
    </main>
  );
}

function Results({ pixels, report }: Outcome) {
  const { reference, changes, summary } = report;
  const [selected, select] = useState(() =>
    changes.reduce((max, row, i) => (row.divergence > changes[max].divergence ? i : max), 0),
  );
  const [download, setDownload] = useState("");
  useEffect(() => {
    const blob = URL.createObjectURL(
      new Blob([JSON.stringify(report)], { type: "application/json" }),
    );
    setDownload(blob);
    return () => URL.revokeObjectURL(blob);
  }, [report]);
  const row = changes[selected];
  const variant = variants[selected + 1];
  const delta = 100 * (row.currentProbability - row.referenceProbability);
  return (
    <div data-complete={report.sample}>
      <div className="scoreboard" role="status">
        <div>
          <strong>{summary.retained} / 8</strong>Same top label
        </div>
        <div>
          <strong>{summary.top5Survived} / 8</strong>Original label in top five
        </div>
        <div>
          <strong>
            {fixed(summary.meanDivergence)} <small>bits</small>
          </strong>
          Mean distribution shift
        </div>
        {download && (
          <a download="edgevision.json" href={download}>
            Export JSON ↓
          </a>
        )}
      </div>
      <section className="pair" aria-label="Image comparison">
        <Panel pixels={pixels} trial={reference} caption="Original" />
        <Panel pixels={pixels} trial={row} caption={variant.label} />
      </section>
      <div className="detail" aria-live="polite">
        <div>
          <strong>{variant.label}</strong>
          <p>{variant.detail}</p>
        </div>
        <div>
          <strong>
            {reference.label}{" "}
            {row.retained ? "stayed at #1" : "moved from #1 to #" + row.referenceRank}
          </strong>
          <p>
            {percent(row.referenceProbability)} to {percent(row.currentProbability)} (
            {delta > 0 ? "+" : ""}
            {delta.toFixed(1)} percentage points). {row.top5Overlap} of 5 labels overlap.
          </p>
        </div>
      </div>
      <section aria-labelledby="test-heading" className="experiments">
        <h2 id="test-heading">Which change mattered?</h2>
        <p>Choose a row to compare the images above. The largest distribution shift opens first.</p>
        <div className="labels trial">
          <span>Change</span>
          <span>Top label</span>
          <span>Original rank</span>
          <span>Shift in bits</span>
        </div>
        {changes.map((item, i) => (
          <button
            data-variant={item.id}
            className="trial"
            key={item.id}
            aria-pressed={i === selected}
            onClick={() => select(i)}
          >
            <strong>{variants[i + 1].label}</strong>
            <span>{item.label}</span>
            <span className={item.retained ? "held" : "flipped"}>
              <span className="sr">Original rank </span>#{item.referenceRank} ·{" "}
              {item.retained ? "Held" : "Changed"}
            </span>
            <span className="meter">
              <span className="sr">Divergence in bits </span>
              {fixed(item.divergence)}
              <span className="track">
                <i style={{ width: percentBar(item.divergence) }} />
              </span>
            </span>
          </button>
        ))}
      </section>
      <p className="note">
        The JSON contains predicted labels, scores and timings. It excludes the image and filename.
      </p>
    </div>
  );
}

const percentBar = (p: number) => 100 * p + "%";

function Panel({
  pixels,
  trial,
  caption,
}: {
  pixels: Uint8ClampedArray;
  trial: Report["reference"];
  caption: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    const frame = ctx.createImageData(224, 224);
    frame.data.set(perturb(pixels, trial.id));
    ctx.putImageData(frame, 0, 0);
  }, [pixels, trial.id]);
  return (
    <article>
      <div className="panel-head">
        <h2>{caption}</h2>
        <span>{trial.latencyMs.toFixed(1)} ms</span>
      </div>
      <div className="image-grid">
        <canvas
          width="224"
          height="224"
          ref={canvas}
          role="img"
          aria-label={caption + " model input"}
        />
        <ol>
          {trial.top5.map((p, i) => (
            <li key={p.index} className={i === 0 ? "winner" : ""}>
              <div>
                <span>{p.label}</span>
                <span>{percent(p.score)}</span>
              </div>
              <span className="track">
                <i style={{ width: percentBar(p.score) }} />
              </span>
            </li>
          ))}
        </ol>
      </div>
    </article>
  );
}
