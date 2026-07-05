# EdgeVision — model pipeline

Python tooling to export MobileNetV2 to ONNX, quantize it to INT8, and benchmark
size / fidelity / latency. Produces the assets the browser app serves.

```bash
pip install -r requirements-dev.txt && pip install -e .
edgevision-build          # writes web/public/models + reports/benchmark.json
pytest -m "not integration"
```

See the [top-level README](../README.md) for the full project and live demo.
