import assert from "node:assert/strict";
import test from "node:test";

import { compare, summarize } from "../.test-build/stability.js";

const before = Object.freeze([0.03, 0.1, 0.5, 0.25, 0.08, 0.04]);
const after = Object.freeze([0.2, 0.3, 0.01, 0.24, 0.1, 0.15]);

function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} differs from ${expected}`);
}

test("a flipped winner keeps the original label's probability and new rank", () => {
  const { divergence, ...scores } = compare(before, after);
  assert.deepEqual(scores, {
    reference: 2,
    winner: 1,
    retained: false,
    referenceRank: 6,
    referenceProbability: 0.5,
    currentProbability: 0.01,
    top5Overlap: 4,
  });
  assert.ok(divergence > 0 && divergence < 1);
});

test("equal scores use the smaller class ID both for first and fifth place", () => {
  const tied = [0.1, 0.3, 0.3, 0.1, 0.1, 0.1];
  const result = compare(tied, [0.1, 0.1, 0.3, 0.1, 0.1, 0.3]);
  assert.equal(result.reference, 1);
  assert.equal(result.winner, 2);
  assert.equal(result.referenceRank, 4);
  assert.equal(result.top5Overlap, 4);
});

test("disjoint class support gives one bit, identical distributions give zero", () => {
  const left = Array(5).fill(0.2).concat(Array(5).fill(0));
  const right = left.slice().reverse();
  close(compare(left, right).divergence, 1);
  assert.equal(compare(left, right).top5Overlap, 0);
  close(compare(right, left).divergence, 1);
  assert.equal(compare(left, left).divergence, 0);
  assert.equal(compare(left, left).top5Overlap, 5);
  const rare = [1, Number.MIN_VALUE, 0, 0, 0];
  assert.equal(compare(rare, rare).divergence, 0);
});

test("a stable winner can hide a distribution shift outside the top five", () => {
  const left = [0.3, 0.25, 0.15, 0.12, 0.1, 0.08, 0];
  const right = [0.3, 0.25, 0.15, 0.12, 0.1, 0, 0.08];
  const row = compare(left, right);
  assert.equal(row.retained, true);
  assert.equal(row.top5Overlap, 5);
  close(row.divergence, 0.08);
});

test("the full ImageNet-sized result matches an independent entropy calculation", () => {
  const p = Array.from({ length: 1000 }, (_, i) => (i + 1) / 500500);
  const q = p.slice().reverse();
  const avg = p.map((x, i) => (x + q[i]) / 2);
  const entropy = (row) => -row.reduce((sum, x) => sum + x * Math.log2(x), 0);
  const forward = compare(p, q);
  close(forward.divergence, entropy(avg) - (entropy(p) + entropy(q)) / 2);
  close(forward.divergence, compare(q, p).divergence);
  assert.equal(forward.referenceRank, 1000);
  assert.equal(forward.top5Overlap, 0);
});

test("roundoff is accepted but malformed predictions fail before ranking", () => {
  close(
    compare(
      before,
      before.map((p) => p * 1.0000001),
    ).divergence,
    0,
  );
  assert.throws(() => compare([1, 0, 0, 0], [1, 0, 0, 0]), RangeError);
  assert.throws(() => compare(before, [1, 0, 0, 0, 0]), RangeError);
  for (const invalid of [
    [0, 0, 0, 0, 0, 0],
    [0.5, 0.4, 0, 0, 0, 0],
    [1, -0.1, 0.1, 0, 0, 0],
    [1.0000001, 0, 0, 0, 0, 0],
    [1, NaN, 0, 0, 0, 0],
    [1, Infinity, 0, 0, 0, 0],
    Array(6),
  ]) {
    assert.throws(() => compare(before, invalid), RangeError);
    assert.throws(() => compare(invalid, before), RangeError);
  }
});

test("a rank of five survives, a rank of six does not, and every trial counts", () => {
  const rows = [
    compare(before, [0.05, 0.08, 0.55, 0.17, 0.1, 0.05]),
    compare(before, [0.2, 0.3, 0.06, 0.24, 0.05, 0.15]),
    compare(before, after),
  ];
  assert.deepEqual(
    rows.map((r) => r.referenceRank),
    [1, 5, 6],
  );
  const { meanDivergence, ...counts } = summarize(rows);
  assert.deepEqual(counts, { trials: 3, retained: 1, top5Survived: 2 });
  close(meanDivergence, (rows[0].divergence + rows[1].divergence + rows[2].divergence) / 3);
  assert.throws(() => summarize([]), RangeError);
});
