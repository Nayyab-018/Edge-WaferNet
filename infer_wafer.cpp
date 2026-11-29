#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <onnxruntime_cxx_api.h>

int main() {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "EdgeWaferNet");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    const char* model_path = "wafernet_fp32.onnx";
    Ort::Session session(env, model_path, session_options);

    std::vector<int64_t> input_shape = {1, 1, 64, 64};
    std::vector<float> input_tensor_values(1 * 1 * 64 * 64, 0.5f);

    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_tensor_values.data(), input_tensor_values.size(),
        input_shape.data(), input_shape.size()
    );

    const char* input_names[] = {"wafer"};
    const char* output_names[] = {"logits"};

    // Warmup runs
    for (int i = 0; i < 50; ++i) {
        session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    }

    // Benchmark 1,000 wafer inspections
    const int runs = 1000;
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < runs; ++i) {
        auto output_tensors = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    }
    auto end = std::chrono::high_resolution_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    double avg_ms = total_ms / runs;

    std::cout << "=== C++ Edge-WaferNet Inference Benchmark ===" << std::endl;
    std::cout << "Model: " << model_path << " (34.03 KB)" << std::endl;
    std::cout << "Average Edge Latency: " << avg_ms << " ms/wafer" << std::endl;
    std::cout << "Throughput: " << static_cast<int>(1000.0 / avg_ms) << " wafers/sec" << std::endl;
    return 0;
}
