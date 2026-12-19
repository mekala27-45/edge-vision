import test from "node:test";
import assert from "node:assert/strict";
import { buildReport } from "../.test-build/report.js";
import { variants } from "../.test-build/variants.js";
const labels = Array.from({ length: 1000 }, (_, i) => "class " + i);
const makeRows = () =>
  variants.map(({ id }, index) => ({
    id,
    latencyMs: 1,
    probabilities: Array.from({ length: 1000 }, (_, i) => Number(i === (index === 1 ? 0 : 990))),
  }));
test("a different class that displaces the original is counted exactly once", () => {
  const report = buildReport("local", makeRows(), labels);
  assert.equal(report.reference.label, "class 990");
  assert.equal(report.changes[0].label, "class 0");
  assert.equal(report.changes[0].referenceRank, 991);
  assert.equal(report.changes[0].top5.length, 5);
  assert.deepEqual(report.summary, {
    trials: 8,
    retained: 7,
    top5Survived: 7,
    meanDivergence: 0.125,
  });
});
test("refuse partial runs, reordered variants, bad timings and incomplete vocabularies", () => {
  const rows = makeRows();
  assert.throws(() => buildReport("coffee", rows.slice(1), labels));
  assert.throws(() => buildReport("coffee", rows, labels.slice(1)));
  assert.throws(() => buildReport("coffee", rows.slice().reverse(), labels));
  rows[6].latencyMs = Infinity;
  assert.throws(() => buildReport("coffee", rows, labels));
  rows[6].latencyMs = 0;
  rows[4].probabilities.pop();
  assert.throws(() => buildReport("coffee", rows, labels));
});
