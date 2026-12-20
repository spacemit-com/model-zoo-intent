/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Minimal backend interface shared by LayaBackend and KevBackend.
 * Each backend owns its own lifecycle: construction loads resources,
 * destruction releases them, Call is serialized by IntentEngine::Impl.
 */
#ifndef DECISION_BACKEND_HPP
#define DECISION_BACKEND_HPP

#include <string>

namespace spacemit_intent {

// Capabilities declared by a backend. The serving layer checks these before
// dispatching a request so unsupported fields can be rejected explicitly
// rather than silently omitted or invented.
struct BackendCapabilities {
    bool action_probability = false;  // Laya only: action.act_probability in every answer
    int  max_questions      = 8;      // per request
    int  max_options        = 64;     // per choice/score question
    int  max_score_levels   = 64;     // per score question (Kev is tighter: 10)
    bool pad_multiple       = false;  // IntentConfig::pad_multiple is meaningful
    bool spacemit_ep        = false;  // supports provider="spacemit"
};

// Minimum interface every backend must implement.
struct IDecisionBackend {
    virtual ~IDecisionBackend() = default;

    // Execute one request; request_json is a UTF-8 JSON object. Returns a
    // UTF-8 JSON response object. Throws std::invalid_argument on bad input,
    // std::runtime_error on inference or protocol failure.
    virtual std::string Call(const std::string& request_json) = 0;

    // Human-readable version of the runtime the backend uses
    // (ORT version for Laya, llama-server build info for Kev).
    virtual std::string RuntimeVersion() const = 0;

    // Static capabilities of this backend instance.
    virtual BackendCapabilities Capabilities() const = 0;
};

}  // namespace spacemit_intent
#endif  // DECISION_BACKEND_HPP
