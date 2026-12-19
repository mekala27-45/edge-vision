import { readFileSync } from "node:fs";
import { isDeepStrictEqual } from "node:util";
import { buildReport } from "../.test-build/report.js";

// Math.log2 may round differently across engines. Only the derived divergences
// use logarithms. Never apply this tolerance to the saved scores or ranks.
function checkDivergence(actual, expected, field) {
  const value = actual[field];
  if (
    !Number.isFinite(value) ||
    value < 0 ||
    value > 1 ||
    Math.abs(value - expected[field]) > 1e-12
  )
    throw new Error(`Invalid or inconsistent ${field}.`);
  actual[field] = expected[field];
}

function audit(data) {
  if (!["coffee", "chelsea", "local", "random"].includes(data?.sample))
    throw new Error("Unknown sample.");
  if (!data.reference || !Array.isArray(data.changes) || !data.summary)
    throw new Error("Incomplete experiment.");
  const labels = JSON.parse(
    readFileSync(new URL("../public/imagenet-labels.json", import.meta.url), "utf8"),
  );
  // Pass only the inputs to the builder. Never trust a saved prediction or summary.
  const rows = [data.reference, ...data.changes].map((row) => {
    if (!Array.isArray(row?.probabilities)) throw new Error("Missing probability distribution.");
    const { id, probabilities, latencyMs } = row;
    return { id, probabilities, latencyMs };
  });
  const report = buildReport(data.sample, rows, labels);
  checkDivergence(data.reference, report.reference, "divergence");
  data.changes.forEach((row, i) => checkDivergence(row, report.changes[i], "divergence"));
  checkDivergence(data.summary, report.summary, "meanDivergence");
  if (!isDeepStrictEqual(data, report))
    throw new Error("Report fields do not match the saved distributions.");
  return report.summary;
}

try {
  if (process.argv.length !== 3) throw new Error("Usage: npm run audit:report -- report.json");
  const summary = audit(JSON.parse(readFileSync(process.argv[2], "utf8")));
  console.log("All ranks, scores and summary fields match the saved distributions.", summary);
  console.log(
    "This checks internal consistency only. The source image, model run and timings remain unverified.",
  );
} catch (error) {
  console.error("Audit failed.", error.message);
  process.exitCode = 1;
}
