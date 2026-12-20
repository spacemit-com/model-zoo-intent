/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "spacemit_intent.h"

#include <cstdlib>
#include <filesystem>  // NOLINT(build/c++17): this component requires C++17.
#include <memory>
#include <stdexcept>

#include "backends/decision_backend.hpp"
#include "backends/laya/laya_backend.hpp"
#include "intent_model_fetch.hpp"

#ifdef INTENT_WITH_KEV
#include "backends/kev/kev_backend.hpp"
#endif

namespace SpacemiT {
namespace {

// ---------------------------------------------------------------------------
// Resolve and validate config for the Laya engine.
// ---------------------------------------------------------------------------
IntentConfig ResolveLaya(IntentConfig config) {
    if (config.provider != "spacemit" && config.provider != "cpu")
        throw std::invalid_argument("provider must be spacemit or cpu");
    if (config.num_threads < 1 || config.num_threads > 8)
        throw std::invalid_argument("num_threads must be in 1..8");
    if (config.pad_multiple < 0 || config.pad_multiple > 1024)
        throw std::invalid_argument("pad_multiple must be in 0..1024");
#ifndef USE_SPACEMIT_EP
    if (config.provider == "spacemit")
        throw std::invalid_argument(
            "spacemit-intent was built without SpaceMIT EP; rebuild with USE_SPACEMIT_EP=ON");
#endif
    if (config.model_dir.empty()) {
        if (const char* directory = std::getenv("SPACEMIT_INTENT_MODEL_DIR"))
            if (*directory) config.model_dir = directory;
    }
    if (config.model_dir.empty()) {
        const char* home = std::getenv("HOME");
        if (!home || !*home)
            throw std::invalid_argument(
                "set model_dir or SPACEMIT_INTENT_MODEL_DIR when HOME is unset");
        const auto release = spacemit_intent::defaultModelRelease();
        config.model_dir = (std::filesystem::path(home) / ".cache/models/intent" / release.name).string();
        // Only the default directory downloads; an explicit model_dir is used as given.
        std::string error;
        if (spacemit_intent::modelDownloadEnabled()
            && !spacemit_intent::ensureModel(release, config.model_dir, &error))
            throw std::runtime_error("cannot install the default model: " + error);
    }
    config.model_dir = std::filesystem::absolute(config.model_dir).lexically_normal().string();
    for (const char* file :
        {"model.onnx", "config.json", "tokenizer.json", "tokenizer-chars.bin", "tokenizer-merges.bin"}) {
        const auto path = std::filesystem::path(config.model_dir) / file;
        if (!std::filesystem::is_regular_file(path))
            throw std::runtime_error("missing model file: " + path.string());
    }
    return config;
}

// ---------------------------------------------------------------------------
// Resolve and validate config for the Kev engine.
// ---------------------------------------------------------------------------
IntentConfig ResolveKev(IntentConfig config) {
#ifndef INTENT_WITH_KEV
    (void)config;
    throw std::invalid_argument(
        "spacemit-intent was built without Kev support; rebuild with INTENT_WITH_KEV=ON");
#else
    if (config.pad_multiple != 0)
        throw std::invalid_argument("pad_multiple must be 0 for the kev engine");
    if (config.provider != "cpu")
        throw std::invalid_argument(
            "kev engine only supports provider=\"cpu\" on this build");
    if (config.num_threads < 1 || config.num_threads > 8)
        throw std::invalid_argument("num_threads must be in 1..8");

    // Resolve model_dir for Kev: same priority chain as Laya but with a
    // different default cache subdirectory.
    if (config.model_dir.empty()) {
        if (const char* directory = std::getenv("SPACEMIT_INTENT_MODEL_DIR"))
            if (*directory) config.model_dir = directory;
    }
    if (config.model_dir.empty()) {
        const char* home = std::getenv("HOME");
        if (!home || !*home)
            throw std::invalid_argument(
                "set model_dir or SPACEMIT_INTENT_MODEL_DIR when HOME is unset");
        const auto release = spacemit_intent::kevModelRelease();
        config.model_dir = (std::filesystem::path(home) / ".cache/models/intent" / release.name).string();
        std::string error;
        if (spacemit_intent::modelDownloadEnabled()
            && !spacemit_intent::ensureModel(release, config.model_dir, &error))
            throw std::runtime_error("cannot install the default Kev model: " + error);
    }
    config.model_dir = std::filesystem::absolute(config.model_dir).lexically_normal().string();
    if (!std::filesystem::is_directory(config.model_dir))
        throw std::runtime_error("model_dir does not exist: " + config.model_dir);
    return config;
#endif
}

// ---------------------------------------------------------------------------
// Factory: build the right backend from the resolved config.
// ---------------------------------------------------------------------------
std::unique_ptr<spacemit_intent::IDecisionBackend> MakeBackend(const IntentConfig& config) {
    if (config.engine == "laya") {
        return std::make_unique<spacemit_intent::LayaBackend>(config);
    }
#ifdef INTENT_WITH_KEV
    if (config.engine == "kev") {
        return std::make_unique<spacemit_intent::KevBackend>(config);
    }
#endif
    throw std::invalid_argument("unsupported spacemit-intent engine: " + config.engine);
}

}  // namespace

// ---------------------------------------------------------------------------
// IntentConfig helpers
// ---------------------------------------------------------------------------
IntentConfig IntentConfig::Preset(const std::string& name) {
    if (name == "laya") {
        return IntentConfig{};
    }
#ifdef INTENT_WITH_KEV
    if (name == "kev") {
        IntentConfig c;
        c.engine   = "kev";
        c.provider = "cpu";
        return c;
    }
#endif
    throw std::invalid_argument("unsupported spacemit-intent preset: " + name);
}

std::vector<std::string> IntentConfig::AvailablePresets() {
    std::vector<std::string> presets = {"laya"};
#ifdef INTENT_WITH_KEV
    presets.push_back("kev");
#endif
    return presets;
}

// ---------------------------------------------------------------------------
// IntentEngine::Impl
// ---------------------------------------------------------------------------
struct IntentEngine::Impl {
    IntentConfig config;
    std::unique_ptr<spacemit_intent::IDecisionBackend> backend;

    explicit Impl(const IntentConfig& requested) {
        if (requested.engine == "laya") {
            config  = ResolveLaya(requested);
        } else if (requested.engine == "kev") {
            config  = ResolveKev(requested);
        } else {
            throw std::invalid_argument("unsupported spacemit-intent engine: " + requested.engine);
        }
        backend = MakeBackend(config);
    }
};

// ---------------------------------------------------------------------------
// IntentEngine public API
// ---------------------------------------------------------------------------
IntentEngine::IntentEngine(const IntentConfig& config) try
    : impl_(std::make_unique<Impl>(config)) {
} catch (const Ort::Exception& error) {
    throw std::runtime_error("ORT initialization failed: " + std::string(error.what()));
}

IntentEngine::~IntentEngine() = default;

std::string IntentEngine::Call(const std::string& request_json) {
    try {
        return impl_->backend->Call(request_json);
    } catch (const Ort::Exception& error) {
        throw std::runtime_error("ORT inference failed: " + std::string(error.what()));
    }
}

IntentConfig IntentEngine::GetConfig() const { return impl_->config; }

std::string IntentEngine::GetRuntimeVersion() const {
    return impl_->backend->RuntimeVersion();
}

IntentCapabilities IntentEngine::GetCapabilities() const {
    const auto caps = impl_->backend->Capabilities();
    IntentCapabilities out;
    out.action_probability = caps.action_probability;
    out.max_questions      = caps.max_questions;
    out.max_options        = caps.max_options;
    out.max_score_levels   = caps.max_score_levels;
    return out;
}

}  // namespace SpacemiT
