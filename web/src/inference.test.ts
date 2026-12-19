import { describe, expect, it } from "vitest";

import { normalizeRGBA } from "./inference";

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

// Same formula as model/src/edgevision/preprocess.py: (v / 255 - mean) / std.
const expected = (v: number, c: number) => (v / 255 - MEAN[c]) / STD[c];

describe("normalizeRGBA", () => {
  it("lays pixels out as CHW and drops alpha", () => {
    // 2x2 image, RGBA per pixel, row-major.
    const rgba = [10, 20, 30, 255, 40, 50, 60, 0, 70, 80, 90, 128, 100, 110, 120, 7];
    const out = normalizeRGBA(rgba, 2);

    expect(out).toHaveLength(3 * 4);
    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < 4; i++) {
        expect(out[c * 4 + i]).toBeCloseTo(expected(rgba[i * 4 + c], c), 6);
      }
    }
  });

  it("maps a pixel equal to the ImageNet mean to zero", () => {
    // 124, 116, 104 are the means scaled to 0..255 and rounded.
    const out = normalizeRGBA([124, 116, 104, 255], 1);
    for (let c = 0; c < 3; c++) {
      expect(Math.abs(out[c])).toBeLessThan(0.01);
    }
  });

  it("rejects a buffer of the wrong size", () => {
    expect(() => normalizeRGBA([0, 0, 0, 255], 2)).toThrow(/expected 16/);
  });
});
