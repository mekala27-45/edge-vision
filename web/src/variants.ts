// Perturb the exact 224 × 224 input before the model's channel normalization.
// Each trial starts from the same pixels. Avoid browser-specific CSS filters.
const SIZE = 224;
const MASK_SIZE = 80;

export const variants: readonly { id: string; label: string; detail: string }[] = [
  { id: "original", label: "Original", detail: "The 224 × 224 image used as the reference." },
  { id: "dim25", label: "25% dimmer", detail: "Keep 75% of each red, green and blue value." },
  { id: "dim60", label: "60% dimmer", detail: "Keep 40% of each red, green and blue value." },
  { id: "block4", label: "56 × 56", detail: "Replace each 4 × 4 block with its average color." },
  { id: "block16", label: "14 × 14", detail: "Replace each 16 × 16 block with its average color." },
  {
    id: "grayscale",
    label: "Grayscale",
    detail: "Remove color with a weighted average of red, green and blue.",
  },
  { id: "flip", label: "Mirror", detail: "Reverse each row to flip the image left to right." },
  {
    id: "mask",
    label: "Center covered",
    detail: "Cover the central 80 × 80 pixels with neutral gray.",
  },
  {
    id: "noise",
    label: "Sensor noise",
    detail: "Add a repeatable offset from −24 to +24 to each color channel, clipping at 0 and 255.",
  },
];

function averageBlocks(data: Uint8ClampedArray, out: Uint8ClampedArray, side: 4 | 16) {
  for (let y = 0; y < SIZE; y += side) {
    for (let x = 0; x < SIZE; x += side) {
      const start = (y * SIZE + x) * 4;
      for (let channel = 0; channel < 3; channel++) {
        let total = 0;
        for (let row = 0; row < side; row++) {
          const first = start + channel + row * SIZE * 4;
          for (let col = 0; col < side; col++) total += data[first + col * 4];
        }
        const mean = Math.round(total / (side * side));
        for (let row = 0; row < side; row++) {
          const first = start + channel + row * SIZE * 4;
          for (let col = 0; col < side; col++) out[first + col * 4] = mean;
        }
      }
    }
  }
}

/** Always return a fresh RGBA buffer. Only the color channels change. */
export function perturb(data: Uint8ClampedArray, id: string): Uint8ClampedArray {
  if (!(data instanceof Uint8ClampedArray) || data.length !== SIZE * SIZE * 4) {
    throw new RangeError("Expected a 224 × 224 RGBA buffer.");
  }
  const out = new Uint8ClampedArray(data);
  switch (id) {
    case "original":
      break;
    case "dim25":
    case "dim60": {
      const scale = id === "dim25" ? 0.75 : 0.4;
      for (let i = 0; i < data.length; i += 4) {
        for (let c = 0; c < 3; c++) out[i + c] = Math.round(data[i + c] * scale);
      }
      break;
    }
    case "block4":
    case "block16":
      averageBlocks(data, out, id === "block4" ? 4 : 16);
      break;
    case "grayscale":
      for (let i = 0; i < data.length; i += 4) {
        const gray = Math.round((299 * data[i] + 587 * data[i + 1] + 114 * data[i + 2]) / 1000);
        out[i] = out[i + 1] = out[i + 2] = gray;
      }
      break;
    case "flip":
      for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
          const from = (y * SIZE + x) * 4;
          const to = (y * SIZE + SIZE - 1 - x) * 4;
          for (let c = 0; c < 3; c++) out[to + c] = data[from + c];
        }
      }
      break;
    case "mask": {
      const edge = (SIZE - MASK_SIZE) / 2;
      for (let y = edge; y < SIZE - edge; y++) {
        for (let x = edge; x < SIZE - edge; x++) {
          const i = (y * SIZE + x) * 4;
          out[i] = out[i + 1] = out[i + 2] = 128;
        }
      }
      break;
    }
    case "noise": {
      // Reset the generator on each run so the same pixel gets the same
      // additive offset regardless of trial order. The output array clips it.
      let state = 42;
      for (let i = 0; i < data.length; i += 4) {
        for (let c = 0; c < 3; c++) {
          state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
          const offset = Math.floor((state * 49) / 4294967296) - 24;
          out[i + c] = data[i + c] + offset;
        }
      }
      break;
    }
    default:
      throw new RangeError("Unknown image variant.");
  }
  return out;
}
