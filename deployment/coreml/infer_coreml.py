"""
infer_coreml.py — ONNX Runtime + CoreML EP inference on macOS Apple Silicon (stub).

Install: pip install onnxruntime-silicon  (or onnxruntime with CoreML support)
"""
import numpy as np


def run_inference(model_path: str, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    features: (batch, 1152) float32
    Returns: (policy [batch, 4096], value [batch, 1])
    """
    import onnxruntime as ort
    providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    sess      = ort.InferenceSession(model_path, providers=providers)
    policy, value = sess.run(None, {"features": features})
    return policy, value
