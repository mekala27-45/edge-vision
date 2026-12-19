# EdgeVision architecture

The mobile-sized model stays fixed while the input changes. The Python pipeline measures quantization on the CPU. The browser experiment measures prediction stability one image at a time.

```mermaid
flowchart TD
  A["Pretrained MobileNetV2"] --> B["Export FP32 graph"]
  B --> C["Calibrate and quantize"]
  C --> D["INT8 graph"]
  B --> E["CPU comparison"]
  D --> E
  F["Photo in browser"] --> G["224 × 224 pixels"]
  G --> H["Original plus eight variants"]
  D --> I["Inference worker"]
  H --> I
  I --> J["Nine score vectors"]
  J --> K["Compare ranks and scores"]
  K --> L["Interactive report"]
  K --> M["Local JSON export"]
```

## Which change is being measured?

The [Python pipeline](model/src/edgevision/build.py) splits 40 seeded photos into 20 for calibration and 20 held back for comparison. Both ONNX models process the same comparison inputs. The CPU benchmark measures mean top-five overlap and the fraction of matching first labels. It times 30 calls on the first comparison image after five warm-up calls. Its timing does not predict another machine’s browser speed.

The [browser worker](web/src/engine.ts) holds one INT8 session and runs one input at a time. It uses a single WebAssembly thread. The page stays interactive and can discard an in-flight worker if the user selects another photo. A run identifier stops a slower image decode from overwriting a newer result. The UI revokes temporary image and report URLs when it no longer needs them.

## Pixel contract

Canvas decodes and resizes to a 224 × 224 square with a black background for transparent pixels. Each transformation starts from a fresh copy of that frame. The divider and thumbnails show the actual RGB inputs before normalization.

| Change | Operation |
| --- | --- |
| 25% or 60% dimmer | Scale each RGB channel by 0.75 or 0.40 and round |
| 56 × 56 or 14 × 14 | Average each non-overlapping block of 4 × 4 or 16 × 16 pixels |
| Grayscale | Round the sum of 0.299 red, 0.587 green and 0.114 blue |
| Mirror | Reverse each row horizontally |
| Center covered | Replace the central 80 × 80 pixels with gray at 128 |
| Sensor noise | Add seeded integer offsets from −24 to 24 per channel, clipping at the limits |

[Transform definitions](web/src/variants.ts) · [Independent pixel checks](web/test/variants.test.mjs)

Each RGB value is divided by 255. The model subtracts the ImageNet channel means and divides by their standard deviations in the input preparation step. Both [Python](model/src/edgevision/preprocess.py) and [TypeScript](web/src/inference.ts) arrange the three channels in contiguous planes. Canvas and Pillow may resolve resampling and color management differently. Exact input equality across decoders is outside this test.

## Reading the measurements

For each changed input, let *p* be the original softmax distribution and *q* the new one. Both have 1,000 entries. Exact ties use the smaller class ID first.

- **First choice retained** counts the changes where the original winner remains first.
- **Top-five survival** counts the changes where that single original winner ranks from one through five.
- **Top-five overlap** counts the labels shared by the two lists for one pair.
- **Distribution shift** uses Jensen-Shannon divergence in bits. With midpoint *m* = (*p* + *q*) / 2, take half the sum of KL(*p* ∥ *m*) and KL(*q* ∥ *m*). Zero-mass terms contribute zero. Identical distributions give zero bits. Disjoint distributions give one bit.

The summary excludes the original. It gives eight observations of one image. A high score can accompany a wrong prediction. Covering the center can also remove the object itself. These trials support inspection of model behavior, with no estimate of general accuracy or safety.

## Audit and runtime checks

A JSON report contains nine full score vectors, timings, source category, transformation descriptions and derived metrics. It omits pixels and the file name. Predicted labels can still reveal what a photo contains. The local audit recomputes the derived fields using the committed vocabulary. The original pixels are needed to rerun inference.

The test suite covers malformed scores, zero probabilities, equal scores near the top-five boundary, repeatability, incomplete runs and unmodified source pixels. The GitHub build also serves the production bundle over loopback in a temporary Chrome profile. It exercises both packaged examples, checks layout at two widths, selects a different image change and reads the exported reports. An inference error or a missing report fails the build before deployment.
