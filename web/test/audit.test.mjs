import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmdirSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildReport } from "../.test-build/report.js";
import { variants } from "../.test-build/variants.js";

const labels = JSON.parse(
  readFileSync(new URL("../public/imagenet-labels.json", import.meta.url), "utf8"),
);
const cli = fileURLToPath(new URL("./audit.mjs", import.meta.url));

function fixture() {
  return buildReport(
    "coffee",
    variants.map(({ id }, i) => {
      const probabilities = new Array(1000).fill(0);
      probabilities[17] = i === 1 ? 0.25 : 0.75;
      probabilities[998] = 1 - probabilities[17];
      return { id, probabilities, latencyMs: i / 4 };
    }),
    labels,
  );
}

// Launch the actual CLI outside the source directory, as a separate process.
function run(edit) {
  const data = fixture();
  edit(data);
  const cwd = mkdtempSync(join(tmpdir(), "edgevision-audit-"));
  const file = join(cwd, "saved report.json");
  try {
    writeFileSync(file, JSON.stringify(data));
    const result = spawnSync(process.execPath, [cli, file], { encoding: "utf8", cwd });
    if (result.error) throw result.error;
    return result;
  } finally {
    unlinkSync(file);
    rmdirSync(cwd);
  }
}

function reject(edit) {
  const result = run(edit);
  assert.equal(result.status, 1, String(edit));
  assert.match(result.stderr, /Audit failed/);
  assert.equal(result.stdout, "");
}

test("the CLI checks all sample types and states the limits of a consistency check", () => {
  for (const sample of ["coffee", "chelsea", "local", "random"]) {
    const result = run((data) => {
      data.sample = sample;
      data.reference.latencyMs = 123.5;
    });
    assert.equal(result.status, 0, result.stderr);
    assert.match(result.stdout, /match the saved distributions/);
    assert.match(result.stdout, /timings remain unverified/);
  }
});

test("only divergence and its mean allow tiny absolute differences", () => {
  const close = run((d) => {
    d.reference.divergence = 1e-12;
    d.changes[0].divergence -= 5e-13;
    d.summary.meanDivergence += 5e-13;
  });
  assert.equal(close.status, 0, close.stderr);
  reject((d) => (d.changes[0].divergence += 2e-12));
  reject((d) => (d.summary.meanDivergence -= 2e-12));
  reject((d) => (d.reference.divergence = -1e-14));
  reject((d) => (d.reference.divergence = null));
  reject((d) => (d.summary.meanDivergence = String(d.summary.meanDivergence)));
  reject((d) => (d.changes[0].top5[0].score -= 5e-13));
  reject((d) => (d.reference.currentProbability += 5e-13));
});

test("forged ranks, labels, summary counts and unexpected fields fail", () => {
  reject((d) => (d.changes[0].referenceRank = 1));
  reject((d) => (d.changes[0].label = d.reference.label));
  reject((d) => (d.reference.top5[2].index = 998));
  reject((d) => (d.changes[2].top5Overlap = 0));
  reject((d) => {
    d.changes[0].retained = true;
    d.summary.retained++;
  });
  reject((d) => (d.summary.top5Survived = 0));
  reject((d) => (d.schema = 2));
  reject((d) => (d.changes[0].extra = true));
});

test("reject invalid inputs even when the derived fields still look plausible", () => {
  reject((d) => (d.sample = "anything"));
  reject((d) => (d.reference.latencyMs = -1));
  reject((d) => (d.changes[1].latencyMs = null));
  reject((d) => (d.reference.probabilities[999] = 0.01));
  reject((d) => (d.changes[1].probabilities[500] = -1e-9));
  reject((d) => d.changes[0].probabilities.pop());
  reject((d) => (d.changes[3].id = d.changes[4].id));
  reject((d) => d.changes.pop());
});
