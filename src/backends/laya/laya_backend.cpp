/*
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    */
#include "laya_backend.hpp"

#ifdef USE_SPACEMIT_EP
#include <spacemit_ort_env.h>
#endif

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>  // NOLINT(build/c++17): this component requires C++17.
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace spacemit_intent {
namespace {
constexpr std::array<const char*, 5> kInputs{"input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"};
constexpr std::array<const char*, 2> kOutputs{"logits", "act_logits"};

void CheckGraph(const Ort::Session& session) {
    if (session.GetInputCount() != kInputs.size() || session.GetOutputCount() != kOutputs.size())
        throw std::runtime_error("Laya ONNX must have five inputs and two outputs");
    Ort::AllocatorWithDefaultOptions allocator;
    for (size_t i = 0; i < kInputs.size(); ++i) {
        const auto name = session.GetInputNameAllocated(i, allocator);
        // Keep TypeInfo alive: the tensor type wrapper is an unowned view.
        const auto type = session.GetInputTypeInfo(i);
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        const auto expected = i == 3 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        if (std::string(name.get()) != kInputs[i] || tensor.GetElementType() != expected ||
            tensor.GetDimensionsCount() != (i == 4 ? 1U : 2U))
            throw std::runtime_error("unexpected Laya input contract at index " + std::to_string(i));
    }
    for (size_t i = 0; i < kOutputs.size(); ++i) {
        const auto name = session.GetOutputNameAllocated(i, allocator);
        const auto type = session.GetOutputTypeInfo(i);
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        if (std::string(name.get()) != kOutputs[i] || tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            tensor.GetDimensionsCount() != 2)
            throw std::runtime_error("unexpected Laya output contract at index " + std::to_string(i));
    }
}

void CheckTemperature(const laya::json::Value& config) {
    using K = laya::json::Value::Kind;
    const auto check = [](const laya::json::Value& value) {
        if (value.kind != K::Number || !std::isfinite(std::stod(value.text)) || std::stod(value.text) <= 0)
            throw std::runtime_error("model temperature must be a finite positive number");
    };
    if (config.kind != K::Object)
        throw std::runtime_error("config.json must contain an object");
    if (const auto* temperature = config.find("temperature")) {
        if (temperature->kind != K::Array || temperature->array.size() != 3)
            throw std::runtime_error("model temperature must contain three values");
        for (const auto& value : temperature->array)
            check(value);
    }
    if (const auto* buckets = config.find("temperature_by_options")) {
        if (buckets->kind != K::Object)
            throw std::runtime_error("temperature_by_options must be an object");
        for (const auto& entry : buckets->object)
            check(entry.second);
    }
}

#ifdef USE_SPACEMIT_EP
// EP settings that belong to the model: operator lists and fusion switches name nodes of this
// graph, so they ship beside model.onnx as spacemit_ep.json (string values, SPACEMIT_EP_* keys).
// The thread count always comes from IntentConfig.
std::unordered_map<std::string, std::string> EpSettings(const SpacemiT::IntentConfig& config) {
    using K = laya::json::Value::Kind;
    std::unordered_map<std::string, std::string> settings;
    const auto path = std::filesystem::path(config.model_dir) / "spacemit_ep.json";
    if (std::filesystem::is_regular_file(path)) {
        const auto file = laya::json::parse(laya::ReadFile(path));
        if (file.kind != K::Object)
            throw std::runtime_error("spacemit_ep.json must contain an object");
        for (const auto& [key, value] : file.object) {
            if (key.rfind("SPACEMIT_EP_", 0) != 0 || value.kind != K::String)
                throw std::runtime_error("spacemit_ep.json: " + key + " must be a SPACEMIT_EP_* string");
            settings[key] = value.text;
        }
    }
    settings["SPACEMIT_EP_INTRA_THREAD_NUM"] = std::to_string(config.num_threads);
    return settings;
}
#endif

const float* OutputData(const Ort::Value& value, int64_t rows, int64_t columns) {
    if (!value.IsTensor())
        throw std::runtime_error("Laya output is not a tensor");
    const auto info = value.GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        info.GetShape() != std::vector<int64_t>{rows, columns})
        throw std::runtime_error("Laya output shape/type does not match the request");
    return value.GetTensorData<float>();
}
}  // namespace

LayaBackend::LayaBackend(const SpacemiT::IntentConfig& config)
    : frontend_(config.model_dir, config.pad_multiple),
        model_config_(laya::json::parse(laya::ReadFile(std::filesystem::path(config.model_dir) / "config.json"))),
        // ERROR: at WARNING the EP logs one line for every operator spacemit_ep.json keeps on the CPU.
        environment_(ORT_LOGGING_LEVEL_ERROR, "spacemit-intent-laya") {
    CheckTemperature(model_config_);
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(config.provider == "spacemit" ? 1 : config.num_threads);
    options.SetInterOpNumThreads(1);
    // System EP 2.0.4 rejects this dynamic Laya graph as cyclic after ORT's ALL
    // graph rewrites. Keep the exported graph intact for provider partitioning.
    options.SetGraphOptimizationLevel(config.provider == "spacemit" ? ORT_DISABLE_ALL : ORT_ENABLE_ALL);
    options.SetExecutionMode(ORT_PARALLEL);
    if (config.provider == "spacemit") {
#ifdef USE_SPACEMIT_EP
        const auto settings = EpSettings(config);
        // EP 2.0.7 reads some of these switches (the fusions) only from the process environment, so
        // export them as well; values the caller already exported win.
        for (const auto& [key, value] : settings)
            setenv(key.c_str(), value.c_str(), 0);
        const auto status = Ort::SessionOptionsSpaceMITEnvInit(options, settings);
        if (status)
            throw std::runtime_error("SpaceMIT EP initialization failed: " + std::string(status.GetErrorMessage()));
#else
        throw std::runtime_error("spacemit-intent was built without SpaceMIT EP");
#endif
    } else {
        options.DisableCpuMemArena();
        options.DisableMemPattern();
    }
    session_ = Ort::Session(environment_, (std::filesystem::path(config.model_dir) / "model.onnx").c_str(), options);
    CheckGraph(session_);
}

std::string LayaBackend::Call(const std::string& request_json) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto input = frontend_.Prepare(request_json);
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const std::array<int64_t, 2> sequence_shape{input.batch, input.length}, marker_shape{input.batch, input.options};
    std::array<Ort::Value, 5> tensors{
        Ort::Value::CreateTensor<int64_t>(memory, input.ids.data(), input.ids.size(), sequence_shape.data(), 2),
        Ort::Value::CreateTensor<int64_t>(
            memory, input.attention.data(), input.attention.size(), sequence_shape.data(), 2),
        Ort::Value::CreateTensor<int64_t>(memory, input.markers.data(), input.markers.size(), marker_shape.data(), 2),
        Ort::Value::CreateTensor<bool>(memory, input.mask.get(), input.markers.size(), marker_shape.data(), 2),
        Ort::Value::CreateTensor<int64_t>(memory, input.types.data(), input.types.size(), &input.batch, 1)};
    auto outputs = session_.Run(
        Ort::RunOptions{nullptr}, kInputs.data(), tensors.data(), tensors.size(), kOutputs.data(), kOutputs.size());
    const float* logits = OutputData(outputs[0], input.batch, input.options);
    const float* acts = OutputData(outputs[1], input.batch, 2);
    for (int64_t row = 0; row < input.batch; ++row) {
        for (size_t i = 0; i < input.request.questions[row].options.size(); ++i) {
            if (!std::isfinite(logits[row * input.options + i]))
                throw std::runtime_error("Laya returned nonfinite option logits");
        }
        if (!std::isfinite(acts[row * 2]) || !std::isfinite(acts[row * 2 + 1]))
            throw std::runtime_error("Laya returned nonfinite action logits");
    }
    return laya::Response(input, logits, acts, model_config_);
}

std::string LayaBackend::RuntimeVersion() const { return OrtGetApiBase()->GetVersionString(); }

BackendCapabilities LayaBackend::Capabilities() const {
    BackendCapabilities caps;
    caps.action_probability = true;
    caps.max_questions      = 8;
    caps.max_options        = 64;
    caps.max_score_levels   = 64;
    caps.pad_multiple       = true;
    caps.spacemit_ep        = true;
    return caps;
}

}  // namespace spacemit_intent
