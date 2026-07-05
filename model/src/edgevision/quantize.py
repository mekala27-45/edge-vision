"""INT8 quantization of the ONNX graph.

MobileNetV2 is conv-heavy with depthwise separable blocks that are sensitive to
quantization. **Static, per-channel** quantization with a small calibration set is
the right tool (dynamic quantization noticeably degrades this architecture). We
run ONNX Runtime's pre-processing (shape inference + graph opt) first, as the
quantizer recommends, then quantize to QDQ INT8.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process


class _CalibrationReader(CalibrationDataReader):
    def __init__(self, inputs: list[NDArray[np.float32]]) -> None:
        self._it: Iterator[dict[str, NDArray[np.float32]]] = iter([{"input": x} for x in inputs])

    def get_next(self) -> dict[str, NDArray[np.float32]] | None:
        return next(self._it, None)


def quantize_int8_static(
    fp32_path: Path, int8_path: Path, calibration_inputs: list[NDArray[np.float32]]
) -> Path:
    """Static per-channel INT8 quantization calibrated on real images."""
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    prepped = fp32_path.with_name(f"{fp32_path.stem}_prep.onnx")
    quant_pre_process(str(fp32_path), str(prepped))
    quantize_static(
        str(prepped),
        str(int8_path),
        _CalibrationReader(calibration_inputs),
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return int8_path
