# CoreML / Apple Silicon Inference

Use ONNX Runtime with the CoreML Execution Provider for ANE/Metal acceleration.

## Setup

```bash
pip install onnxruntime   # includes CoreML EP on macOS
```

## Usage

```python
from deployment.coreml.infer_coreml import run_inference
policy, value = run_inference("models/exported/midgame.onnx", features)
```

## Notes

- CoreML EP is selected automatically on Apple Silicon.
- Export the model with `python -m python.training.export_onnx` first.
- TensorRT is not available on macOS; use ONNX Runtime for all deployment here.
