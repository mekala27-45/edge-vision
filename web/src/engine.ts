import { loadModel, classify, normalizeRGBA } from "./inference";
import { buildReport, type Sample } from "./report";
import { perturb, variants } from "./variants";

export type Work = { sample: Sample; pixels: Uint8ClampedArray; base: string };
export type Reply =
  { progress: number } | { report: ReturnType<typeof buildReport> } | { error: string };

let ready: Promise<string[]> | undefined;
async function initialize(base: string) {
  const [, res] = await Promise.all([
    loadModel(new URL("models/mobilenetv2_int8.onnx", base).href),
    fetch(new URL("imagenet-labels.json", base)),
  ]);
  if (!res.ok) throw new Error("Missing label list.");
  return (await res.json()) as string[];
}

self.onmessage = async ({ data: { sample, pixels, base } }: MessageEvent<Work>) => {
  try {
    const labels = await (ready ??= initialize(base));
    const trials = [];
    for (const { id } of variants) {
      const input = normalizeRGBA(perturb(pixels, id), 224);
      const { probabilities, latencyMs } = await classify(input, labels);
      trials.push({ id, probabilities, latencyMs });
      self.postMessage({ progress: trials.length });
    }
    self.postMessage({ report: buildReport(sample, trials, labels) });
  } catch (err) {
    console.error(err);
    self.postMessage({
      error: "The model could not finish this run. Check your connection and try a sample again.",
    });
  }
};
