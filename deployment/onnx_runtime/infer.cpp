// infer.cpp — ONNX Runtime inference wrapper (stub).
// Links against onnxruntime and exposes run_inference().
#include "session_config.hpp"
#include <vector>
#include <string>

// Returns {policy[4096], value[1]} for a batch of feature tensors.
std::pair<std::vector<float>, std::vector<float>>
run_inference(const std::string& model_path,
              const std::vector<float>& features,  // batch * 1152
              int batch_size)
{
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "chess_infer");
    auto opts = make_session_options();
    Ort::Session session(env, model_path.c_str(), opts);

    // TODO: build input tensor, run session, extract outputs
    return {{}, {}};
}
