// build_engine.cpp — Build a TensorRT engine from an ONNX model (stub).
// Windows + NVIDIA only.  Requires TensorRT headers and libs.
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: build_engine <model.onnx> <engine.trt>\n";
        return 1;
    }
    std::string onnx_path = argv[1];
    std::string trt_path  = argv[2];

    // TODO: use nvinfer1 + nvonnxparser to parse ONNX and serialize engine
    std::cout << "TensorRT engine build stub: " << onnx_path << " -> " << trt_path << "\n";
    return 0;
}
