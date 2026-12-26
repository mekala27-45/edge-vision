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
        <h1>
          <svg
            aria-hidden="true"
            width="32"
            height="32"
            viewBox="0 0 32 32"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.8"
          >
            {[0, 60, 120, 180, 240, 300].map((turn) => (
              <path key={turn} d="M 7 6 H 16 L 22 16" transform={"rotate(" + turn + " 16 16)"} />
            ))}
          </svg>{" "}
          EdgeVision
        </h1>
        <span className="eyebrow">MobileNetV2 &nbsp; / &nbsp; INT8</span>
        <a href="https://github.com/mekala27-45/edge-vision">Source ↗</a>
      </header>
      <div className="tools">
        <div>
          <h2>
            Same photo, <em>different prediction?</em>
          </h2>
          <p>Pick a frame, then drag across the photo to compare.</p>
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
          <button
            className="plain"
            title="Load a random photo from Picsum"
            onClick={() => run("random")}
          >
            Picsum ↗
          </button>
        </nav>
      </div>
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
      <p className="privacy">
        Your image stays on this device. Picsum loads a random photo online. Exports include scores
        and labels and omit the image and filename.
      </p>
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
  const [split, setSplit] = useState(48);
  const [showBase, setShowBase] = useState(false);
  const film = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const strip = film.current;
    const active = strip?.querySelector<HTMLElement>('[aria-pressed="true"]');
    if (!strip || !active) return;
    strip.scrollLeft = active.offsetLeft + (active.offsetWidth - strip.clientWidth) / 2;
  }, [selected]);
  const scores = showBase ? reference : row;
  const step = (offset: number) => select((i) => (i + offset + changes.length) % changes.length);
  return (
    <div data-complete={report.sample}>
      <div className="bench">
        <section className="viewer" aria-label="Image comparison">
          <div className="mat">
            <div className="reveal" data-selected={row.id}>
              <Frame id={row.id} pixels={pixels} caption={variant.label} />
              <div className="under" style={{ clipPath: "inset(0 " + (100 - split) + "% 0 0)" }}>
                <Frame id="original" pixels={pixels} caption="Original" />
              </div>
              <div className="caption">
                <span>Original</span>
                <span>{variant.label}</span>
              </div>
              <i className="line" aria-hidden style={{ left: split + "%" }}>
                <b>‹ ›</b>
              </i>
              <input
                aria-label="Reveal original photo"
                type="range"
                min="0"
                max="100"
                value={split}
                aria-valuetext={split + "% original"}
                onChange={(e) => setSplit(Number(e.target.value))}
              />
            </div>
          </div>
          <div className="transport">
            <button aria-label="Previous change" onClick={() => step(-1)}>
              ←
            </button>
            <span>0{selected + 1} / 08</span>
            <button aria-label="Next change" onClick={() => step(1)}>
              →
            </button>
            <button onClick={() => setSplit(50)}>Recenter</button>
          </div>
          <div className="film" ref={film} aria-label="Eight image changes" role="group">
            {changes.map((item, i) => (
              <button
                key={item.id}
                data-variant={item.id}
                aria-pressed={selected === i}
                onClick={() => select(i)}
              >
                <Frame id={item.id} pixels={pixels} />
                <span>{variants[i + 1].label}</span>
                <span className={item.retained ? "same" : "changed"}>
                  {item.retained ? "Held" : "Changed"}
                </span>
              </button>
            ))}
          </div>
          <div className="shifts" role="group" aria-label="Compare prediction shifts">
            <div className="eyebrow">Prediction shift · 0 to 1 bit</div>
            <p>Choose a bar to inspect the photo. Longer bars mean a larger change in scores.</p>
            <div className="meters">
              {changes.map((item, i) => (
                <button
                  key={item.id}
                  data-shift={item.id}
                  aria-pressed={selected === i}
                  onClick={(event) => {
                    select(i);
                    if (event.detail > 0) {
                      film.current?.parentElement?.scrollIntoView({ block: "start" });
                    }
                  }}
                >
                  <span>{variants[i + 1].label}</span>
                  <span className="scale" aria-hidden>
                    <i style={{ width: 100 * item.divergence + "%" }} />
                  </span>
                  <span>{fixed(item.divergence)}</span>
                </button>
              ))}
            </div>
          </div>
        </section>
        <section className="inspect" aria-label="Prediction details">
          <div className="summary" aria-live="polite">
            <div className="eyebrow">
              {variant.label} · {row.retained ? "Same label" : "New label"}
            </div>
            <h3 data-prediction={row.winner}>{row.label}</h3>
            <p>{variant.detail}</p>
            <p className="reading">
              <strong>{reference.label}</strong>{" "}
              {row.retained ? "stayed at #1" : "dropped to #" + row.referenceRank}. Its score went
              from <strong>{percent(row.referenceProbability)}</strong> to{" "}
              <strong>{percent(row.currentProbability)}</strong>.
            </p>
          </div>
          <div className="switch" role="group" aria-label="Show top five for">
            <button aria-pressed={!showBase} onClick={() => setShowBase(false)}>
              Changed image
            </button>
            <button aria-pressed={showBase} onClick={() => setShowBase(true)}>
              Original
            </button>
            <small>{scores.latencyMs.toFixed(1)} ms</small>
          </div>
          <ol aria-label={showBase ? "Original top five" : "Changed image top five"}>
            {scores.top5.map((p) => (
              <li key={p.index}>
                <div>
                  <span>{p.label}</span>
                  <span>{percent(p.score)}</span>
                </div>
                <div className="track">
                  <i style={{ width: 100 * p.score + "%" }} />
                </div>
              </li>
            ))}
          </ol>
          <p className="pair-note">
            {row.top5Overlap} of 5 labels overlap · {fixed(row.divergence)} bits of shift
          </p>
          <div className="roll">
            <div className="eyebrow">All eight changes</div>
            <p>
              <strong>{summary.retained} of 8</strong> kept the first label. It stayed in the top
              five in <strong>{summary.top5Survived} of 8</strong>.
            </p>
            <p>Mean shift across 1,000 classes · {fixed(summary.meanDivergence)} bits</p>
            {download && (
              <a download="edgevision.json" href={download}>
                Export scores ↓
              </a>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}

function Frame({
  pixels,
  id,
  caption,
}: {
  pixels: Uint8ClampedArray;
  id: string;
  caption?: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    const frame = ctx.createImageData(224, 224);
    frame.data.set(perturb(pixels, id));
    ctx.putImageData(frame, 0, 0);
  }, [pixels, id]);
  return (
    <canvas
      width={224}
      height={224}
      ref={canvas}
      role={caption ? "img" : undefined}
      aria-label={caption}
      aria-hidden={!caption}
    />
  );
}
