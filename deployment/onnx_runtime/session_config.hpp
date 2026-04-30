#pragma once
// ONNX Runtime session configuration helpers.
// Selects the best Execution Provider available on the current platform.
// Requires: onnxruntime headers on the include path.

#include <onnxruntime/core/session/onnxruntime_cxx_api.h>
#include <string>

inline Ort::SessionOptions make_session_options() {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#if defined(__APPLE__)
    // macOS: CoreML Execution Provider
    OrtSessionOptionsAppendExecutionProvider_CoreML(opts, 0);
#elif defined(_WIN32) && defined(USE_TENSORRT)
    // Windows + NVIDIA: TensorRT (see deployment/tensorrt/)
#elif defined(USE_CUDA)
    OrtCUDAProviderOptions cuda_opts{};
    opts.AppendExecutionProvider_CUDA(cuda_opts);
#endif

    return opts;
}
