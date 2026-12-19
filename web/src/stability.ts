/** Scores for one altered image, always relative to the original prediction. */
export interface Comparison {
  reference: number;
  winner: number;
  retained: boolean;
  referenceRank: number;
  referenceProbability: number;
  currentProbability: number;
  top5Overlap: number;
  divergence: number;
}

function distribution(scores: readonly number[]): number[] {
  let sum = 0;
  for (const p of scores) {
    if (!Number.isFinite(p) || p < 0 || p > 1) {
      throw new RangeError("Class probabilities must be finite and between 0 and 1.");
    }
    sum += p;
  }
  if (Math.abs(sum - 1) > 1e-6) {
    throw new RangeError("Class probabilities must sum to 1.");
  }
  // Remove small floating-point summation errors before computing divergence.
  return scores.map((p) => p / sum);
}

function rank(scores: readonly number[]): number[] {
  return Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a] || a - b);
}

/** Jensen-Shannon divergence in bits over all classes. Zero mass contributes zero. */
function divergenceBits(p: number[], q: number[]): number {
  let bits = 0;
  for (let i = 0; i < p.length; i++) {
    const a = p[i];
    const b = q[i];
    const total = a + b;
    if (a > 0) bits += a * Math.log2((2 * a) / total);
    if (b > 0) bits += b * Math.log2((2 * b) / total);
  }
  return Math.min(1, Math.max(0, bits / 2));
}

export function compare(before: readonly number[], after: readonly number[]): Comparison {
  if (before.length < 5 || before.length !== after.length) {
    throw new RangeError("Both predictions must cover the same set of at least five classes.");
  }
  const p = distribution(before);
  const q = distribution(after);
  const original = rank(before);
  const changed = rank(after);
  const reference = original[0];
  const winner = changed[0];
  const topFive = new Set(original.slice(0, 5));
  return {
    reference,
    winner,
    retained: reference === winner,
    referenceRank: changed.indexOf(reference) + 1,
    referenceProbability: before[reference],
    currentProbability: after[reference],
    top5Overlap: changed.slice(0, 5).filter((id) => topFive.has(id)).length,
    divergence: divergenceBits(p, q),
  };
}

/** Pass only the altered images. Comparing the original with itself inflates retention. */
export function summarize(changes: readonly Comparison[]) {
  const trials = changes.length;
  if (!trials) throw new RangeError("A summary needs at least one altered image.");
  return {
    trials,
    retained: changes.filter((row) => row.retained).length,
    top5Survived: changes.filter((row) => row.referenceRank <= 5).length,
    meanDivergence: changes.reduce((sum, row) => sum + row.divergence, 0) / trials,
  };
}
