/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef SPACEMIT_INTENT_H
#define SPACEMIT_INTENT_H

#include <memory>
#include <string>
#include <vector>

namespace SpacemiT {

struct IntentConfig {
    std::string engine = "laya";
    // Empty: SPACEMIT_INTENT_MODEL_DIR, then $HOME/.cache/models/intent/<release>,
    // downloaded on first use (SPACEMIT_INTENT_DOWNLOAD=0 turns the download off).
    std::string model_dir;
    std::string provider = "spacemit";  // "spacemit" or explicit diagnostic "cpu".
    int num_threads = 8;
    // 0: off. Otherwise round the token axis up to this multiple so requests of
    // nearby lengths share one input shape and the runtime's per-shape plan.
    // Meaningless for kev (must be 0).
    int pad_multiple = 0;

    // ---- Kev-only fields (ignored by laya) ----

    // Path to the llama-server binary. When empty, $SPACEMIT_INTENT_KEV_SERVER_PATH
    // is tried first, then the binary is located from PATH.
    std::string server_path;

    // Milliseconds to wait for llama-server to become ready after spawn.
    // 0 means use the default (60 000 ms).
    int startup_timeout_ms = 0;

    // Milliseconds to wait for a /v1/systemone response.
    // 0 means use the default (30 000 ms).
    int request_timeout_ms = 0;

    static IntentConfig Preset(const std::string& name);
    static std::vector<std::string> AvailablePresets();
};

// Capabilities declared by the constructed engine. The serving layer should
// check these before dispatching requests that depend on optional fields.
struct IntentCapabilities {
    bool action_probability = false;  // action.act_probability present in every answer (laya only)
    int  max_questions      = 8;      // per request
    int  max_options        = 64;     // per choice/score question
    int  max_score_levels   = 64;     // per score question (kev is 10)
};

// Construction loads one session; Call reuses it. Calls on one engine are serialized.
// Invalid requests/configuration throw std::invalid_argument. Runtime failures throw
// std::runtime_error. The returned JSON contains answers and token usage.
class IntentEngine {
public:
    explicit IntentEngine(const IntentConfig& config = IntentConfig{});
    ~IntentEngine();
    IntentEngine(const IntentEngine&) = delete;
    IntentEngine& operator=(const IntentEngine&) = delete;

    std::string Call(const std::string& request_json);
    IntentConfig GetConfig() const;
    std::string GetRuntimeVersion() const;
    IntentCapabilities GetCapabilities() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace SpacemiT
#endif  // SPACEMIT_INTENT_H
