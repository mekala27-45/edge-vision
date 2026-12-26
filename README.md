# EdgeVision

**Does the same photo still get the same label at 14 × 14 resolution?** On the bundled cat photo, reducing detail changes MobileNetV2’s first choice. Covering the center keeps it. Try the two changes side by side with the original.

[Open the photo comparison](https://mekala27-45.github.io/edge-vision/) · [How the experiment works](ARCHITECTURE.md) · [CPU benchmark](web/public/benchmark.json) · [Automated checks](https://github.com/mekala27-45/edge-vision/actions/workflows/ci.yml)

[![CI](https://github.com/mekala27-45/edge-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/mekala27-45/edge-vision/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178c6.svg)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-5-646cff.svg)](https://vitejs.dev/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Try it

1. Select **Cat** and choose **14 × 14** in the strip below the photo. Drag the divider or use the arrow keys on the slider to reveal the original.
2. Switch between **Changed image** and **Original** to compare the five highest scores. Try **Center covered** and check whether the first label survives.
3. Compare all eight bars under **Prediction shift**. Each bar uses the same 0–1 bit scale for Jensen-Shannon divergence over all 1,000 classes. Select a bar to inspect the edit. A large shift can occur even when the top label stays the same.
4. Choose **Coffee** or a local image. The browser runs nine predictions in a worker and opens the frame with the largest distribution shift. Export the scores to inspect every class.

Each run starts from one 224 × 224 input. The eight changes cover two levels of dimming, two levels of resolution loss, grayscale, mirroring, a central mask and seeded noise. The original is excluded from the eight-trial summary.

The app tracks the first label’s rank and score, overlap between the two top-five lists, and Jensen-Shannon divergence across all 1,000 classes. A stable prediction can still be wrong. These images illustrate individual cases and cannot measure model accuracy.

## Run the app

The INT8 model, vocabulary and two sample images are in the repository. Use Node 22 or newer and run the following commands from the repository root.

```sh
cd web
npm ci
npm run build
npm run preview
```

Open the local URL printed by Vite. The production bundle runs on static hosting. Choosing a file processes it in the tab. The optional Picsum button makes a separate request for a random photo.

## Check an exported report

From `web/`, run the audit with the path to your downloaded JSON file.

```sh
npm run audit:report -- path/to/edgevision.json
```

The audit recomputes rankings, overlap and divergence from nine score vectors. Editing the summary alone fails the check. The report excludes the image and file name. It cannot prove which image produced the scores, authenticate the timings or reconstruct the input.

`npm test` checks the pixel operations, statistics and report audit. On GitHub’s Linux runners the build also opens the bundled model in Chrome, reads both exports, checks 360 and 1180 pixel layouts, changes frames and moves the divider. On Linux with Google Chrome installed, run `npm run test:browser` after building to repeat that check.

## What quantization changed

The [Python pipeline](model/src/edgevision/build.py) exports a pretrained MobileNetV2 graph, uses 20 photos for static per-channel INT8 calibration and compares the models on 20 different photos.

| Recorded CPU measurement | FP32 | INT8 |
| --- | ---: | ---: |
| Model size | 13.992 MB | 3.896 MB |
| Mean inference time | 3.94 ms | 1.83 ms |
| First label matching FP32 | Reference | 18 of 20 |
| Mean top-five overlap with FP32 | Reference | 92% |

The recorded latency averages 30 CPU runs after warm-up. The browser displays its own measurements. They depend on the device and runtime.

To rebuild the model from the repository root with Docker, run these commands in a POSIX shell. This downloads model weights and photos and replaces the local model and benchmark files.

```sh
cd model
docker build -t edgevision-model .
docker run --rm -v "$PWD/..":/repo -w /repo/model edgevision-model
```

## Sources

MobileNetV2 weights come from torchvision. Benchmark photos come from [Lorem Picsum](https://picsum.photos). The two bundled [scikit-image samples](https://github.com/scikit-image/scikit-image/tree/v0.20.0/skimage/data) are CC0. [Chelsea](https://scikit-image.org/docs/0.20.x/api/skimage.data.html#skimage.data.chelsea) is by Stefan van der Walt. [Coffee](https://scikit-image.org/docs/0.20.x/api/skimage.data.html#skimage.data.coffee) is by Rachel Michetti. Code is available under the [MIT license](LICENSE).
