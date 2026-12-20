/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Kev backend: drives a llama-server child process loaded with a Kev GGUF
 * and calls /v1/systemone for each request.
 *
 * Key differences from LayaBackend:
 *   - action.act_probability is NOT produced (Kev has no action head).
 *   - score questions are limited to 10 levels (llama-server hard limit for Kev).
 *   - pad_multiple has no effect and must be 0.
 *   - provider must be "cpu"; "spacemit" is not yet validated for Kev.
 *   - The model field in the response is the GGUF path returned by the server,
 *     not the fixed string "laya-rl-agent".
 */
#ifndef KEV_BACKEND_HPP
#define KEV_BACKEND_HPP

#include <memory>
#include <string>

#include "../decision_backend.hpp"
#include "spacemit_intent.h"

namespace spacemit_intent {

class KevBackend : public IDecisionBackend {
public:
    // Constructs the backend: spawns llama-server and waits for it to be ready.
    // Throws std::runtime_error on failure (server not found, startup timeout,
    // model not a Kev decision model, etc.).
    explicit KevBackend(const SpacemiT::IntentConfig& config);
    ~KevBackend() override;

    KevBackend(const KevBackend&)            = delete;
    KevBackend& operator=(const KevBackend&) = delete;

    std::string Call(const std::string& request_json) override;
    std::string RuntimeVersion() const override;
    BackendCapabilities Capabilities() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace spacemit_intent
#endif  // KEV_BACKEND_HPP
