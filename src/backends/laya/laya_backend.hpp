/*
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    */
#ifndef LAYA_BACKEND_HPP
#define LAYA_BACKEND_HPP

#include <onnxruntime_cxx_api.h>

#include <mutex>
#include <string>

#include "frontend.hpp"
#include "spacemit_intent.h"
#include "../decision_backend.hpp"

namespace spacemit_intent {

class LayaBackend : public IDecisionBackend {
public:
    explicit LayaBackend(const SpacemiT::IntentConfig& config);
    std::string Call(const std::string& request_json) override;
    std::string RuntimeVersion() const override;
    BackendCapabilities Capabilities() const override;

private:
    laya::Frontend frontend_;
    laya::json::Value model_config_;
    Ort::Env environment_;
    Ort::Session session_{nullptr};
    std::mutex mutex_;
};

}  // namespace spacemit_intent
#endif  // LAYA_BACKEND_HPP
