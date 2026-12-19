import assert from "node:assert/strict";
import test from "node:test";
import { perturb, variants } from "../.test-build/variants.js";

const side = 224;
const pos = (x, y) => 4 * (side * y + x);
function pixel(bytes, x, y) {
  const i = pos(x, y);
  return [...bytes.subarray(i, i + 4)];
}

function fixture() {
  const bytes = new Uint8ClampedArray(side * side * 4);
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      bytes.set([x, y, (x + y) % 2 ? 255 : 0, 255], pos(x, y));
    }
  }
  return bytes;
}

test("one reference and eight independent variants preserve the source and opacity", () => {
  const source = fixture();
  const original = source.slice();
  assert.equal(variants.length, 9);
  assert.equal(new Set(variants.map((v) => v.id)).size, 9);
  assert.equal(variants[0].id, "original");
  for (const { id } of variants) {
    const result = perturb(source, id);
    assert.ok(result instanceof Uint8ClampedArray);
    assert.notEqual(result.buffer, source.buffer);
    assert.equal(result.length, source.length);
    assert.ok(
      result.every((byte, i) => i % 4 !== 3 || byte === 255),
      id,
    );
    assert.deepEqual(source, original);
    if (id === "original") assert.deepEqual(result, source);
    else assert.notDeepEqual(result, source);
  }
});

test("unexpected shapes, formats and variant IDs fail explicitly", () => {
  const image = fixture();
  for (const wrong of [
    image.subarray(4),
    new Uint8ClampedArray(image.length + 4),
    new Uint8Array(image),
  ]) {
    assert.throws(() => perturb(wrong, "original"), /RGBA/);
  }
  assert.throws(() => perturb(image, "constructor"), /Unknown/);
});

test("dimming scales every color including highlights and rounds half up", () => {
  const source = fixture();
  source.set([255, 2, 0, 255], pos(223, 223));
  assert.deepEqual(pixel(perturb(source, "dim25"), 223, 223), [191, 2, 0, 255]);
  assert.deepEqual(pixel(perturb(source, "dim60"), 223, 223), [102, 1, 0, 255]);
});

test("resolution loss averages each block including adjacent blocks and the last pixel", () => {
  // Coordinate ramps have an exact midpoint. A checkerboard averages to 127.5.
  const fine = perturb(fixture(), "block4");
  assert.deepEqual(pixel(fine, 0, 0), [2, 2, 128, 255]);
  assert.deepEqual(pixel(fine, 3, 3), [2, 2, 128, 255]);
  assert.deepEqual(pixel(fine, 4, 3), [6, 2, 128, 255]);
  assert.deepEqual(pixel(fine, 223, 223), [222, 222, 128, 255]);
  const coarse = perturb(fixture(), "block16");
  assert.deepEqual(pixel(coarse, 15, 15), [8, 8, 128, 255]);
  assert.deepEqual(pixel(coarse, 15, 16), [8, 24, 128, 255]);
  assert.deepEqual(pixel(coarse, 223, 223), [216, 216, 128, 255]);

  // A single bright corner distinguishes a true mean from sampling the midpoint.
  const dot = new Uint8ClampedArray(4 * side * side);
  dot.set([255, 0, 0, 255], 0);
  assert.equal(pixel(perturb(dot, "block4"), 3, 3)[0], 16);
  assert.equal(pixel(perturb(dot, "block16"), 15, 15)[0], 1);
});

test("grayscale gives green greater weight than red or blue", () => {
  const source = fixture();
  source.set([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]);
  const grayscale = perturb(source, "grayscale");
  assert.deepEqual(
    [...grayscale.subarray(0, 12)],
    [76, 76, 76, 255, 150, 150, 150, 255, 29, 29, 29, 255],
  );
});

test("two mirrors recover every pixel without swapping rows", () => {
  const source = fixture();
  const flipped = perturb(source, "flip");
  assert.deepEqual(pixel(flipped, 0, 12), [223, 12, 255, 255]);
  assert.deepEqual(pixel(flipped, 100, 223), pixel(source, 123, 223));
  assert.deepEqual(perturb(flipped, "flip"), source);
});

test("only the central 80 × 80 pixels are masked", () => {
  const source = fixture();
  const masked = perturb(source, "mask");
  const expected = source.slice();
  for (let y = 72; y <= 151; y++) {
    for (let x = 72; x <= 151; x++) expected.set([128, 128, 128, 255], pos(x, y));
  }
  assert.deepEqual(masked, expected);
});

test("noise has a stable seed, bounded offsets and clipping at both limits", () => {
  const source = fixture();
  source.set([100, 100, 100, 255, 100, 100, 100, 255, 0, 0, 255, 255]);
  const first = perturb(source, "noise");
  assert.deepEqual([...first.subarray(0, 12)], [88, 80, 104, 255, 86, 94, 77, 255, 0, 0, 255, 255]);
  assert.ok(first.every((value, i) => Math.abs(value - source[i]) <= 24));
  assert.deepEqual(perturb(source, "noise"), first);
});
