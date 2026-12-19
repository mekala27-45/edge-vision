import { readFileSync } from "node:fs";
import { deepStrictEqual } from "node:assert";
import { buildReport } from "../.test-build/report.js";
const data = JSON.parse(readFileSync(process.argv[2], "utf8"));
const labels = JSON.parse(readFileSync("public/imagenet-labels.json", "utf8"));
if (!["coffee", "chelsea", "local", "random"].includes(data.sample))
  throw new Error("Unknown sample");
const rows = [data.reference, ...data.changes].map(({ id, probabilities, latencyMs }) => ({
  id,
  probabilities,
  latencyMs,
}));
const report = buildReport(data.sample, rows, labels);
deepStrictEqual(data, report);
console.log("All ranks, scores and summary fields match the saved distributions.", report.summary);
