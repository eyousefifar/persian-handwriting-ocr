"""One place to open ONNX models: CPU, optional thread count, warnings off."""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort


def session(model_path: str | Path, threads: int | None = None) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.log_severity_level = 3  # errors only (some exported graphs carry harmless unused initializers)
    if threads:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
