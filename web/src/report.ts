import { compare, summarize } from "./stability.js";
import { variants } from "./variants.js";

export type Sample = "chelsea" | "coffee" | "local" | "random";
export interface Trial {
  id: string;
  probabilities: number[];
  latencyMs: number;
}

export function buildReport(sample: Sample, rows: Trial[], labels: string[]) {
  if (labels.length !== 1000 || labels.some((l) => typeof l !== "string" || !l.trim()))
    throw new Error("Expected 1,000 ImageNet labels.");
  if (
    rows.length !== variants.length ||
    rows.some(
      (r, i) =>
        r.id !== variants[i].id ||
        r.probabilities.length !== 1000 ||
        !Number.isFinite(r.latencyMs) ||
        r.latencyMs < 0,
    )
  )
    throw new Error("Incomplete experiment or invalid model output.");
  const [base, ...changes] = rows.map((row, i) => {
    const comparison = compare(rows[0].probabilities, row.probabilities);
    const top5 = Array.from(row.probabilities.keys())
      .sort((a, b) => row.probabilities[b] - row.probabilities[a] || a - b)
      .slice(0, 5)
      .map((index) => ({ index, label: labels[index], score: row.probabilities[index] }));
    return {
      ...row,
      ...comparison,
      description: variants[i].detail,
      label: labels[comparison.winner],
      top5,
    };
  });
  return {
    schema: 1,
    model: "MobileNetV2 INT8",
    sample,
    reference: base,
    changes,
    summary: summarize(changes),
  };
}

export type Report = ReturnType<typeof buildReport>;
