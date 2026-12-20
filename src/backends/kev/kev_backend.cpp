/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Kev backend implementation.
 *
 * Request/response semantics:
 *   - The Intent request JSON is forwarded almost verbatim to /v1/systemone.
 *     The only transformations are:
 *       1. Array-form `criteria` for choice questions is kept as-is; the
 *          server accepts it natively.
 *       2. `state` objects/arrays are serialized to string as the server
 *          expects (Kev template only accepts text).
 *       3. score questions with more than 10 levels are rejected before
 *          forwarding (llama-server hard limit for Kev).
 *   - The server response is forwarded verbatim EXCEPT:
 *       1. `answers` and each `probabilities` object are reordered to match
 *          the input question/option order (nlohmann/json sorts keys).
 *       2. Numeric values are rounded to 4 decimal places (parity with Laya).
 *       3. `action` is NOT added; Kev has no action head.
 *   - `model` in the response is the GGUF path as returned by the server.
 */

#include "kev_backend.hpp"
#include "server_process.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT(build/c++17): this component requires C++17.
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Use the same ordered JSON parser already in the tree.
#include "../laya/ordered_json.h"

extern char** environ;

namespace spacemit_intent {
namespace {

namespace fs = std::filesystem;
namespace j  = laya::json;

// ---------------------------------------------------------------------------
// Minimal synchronous HTTP POST via curl subprocess.
// Returns the response body, throws std::runtime_error on curl failure.
// ---------------------------------------------------------------------------
std::string httpPost(const std::string& url,
    const std::string& body,
    int timeout_ms) {
    char tmp_in[256];
    char tmp_out[256];
    std::snprintf(tmp_in,  sizeof(tmp_in),  "/tmp/intent-kev-req.XXXXXX");
    std::snprintf(tmp_out, sizeof(tmp_out), "/tmp/intent-kev-resp.XXXXXX");

    int fd_in  = mkstemp(tmp_in);
    int fd_out = mkstemp(tmp_out);
    if (fd_in < 0 || fd_out < 0) {
        if (fd_in  >= 0) { ::close(fd_in);  std::remove(tmp_in); }
        if (fd_out >= 0) { ::close(fd_out); std::remove(tmp_out); }
        throw std::runtime_error("cannot create temporary files for HTTP request");
    }
    // Write request body to temp file.
    if (::write(fd_in, body.data(), body.size()) != static_cast<ssize_t>(body.size())) {
        ::close(fd_in);  std::remove(tmp_in);
        ::close(fd_out); std::remove(tmp_out);
        throw std::runtime_error("cannot write request body to temp file");
    }
    ::close(fd_in);
    ::close(fd_out);

    const std::string to_s = std::to_string(timeout_ms / 1000 + 2);
    const std::string body_arg = "@" + std::string(tmp_in);

    // Capture HTTP status code in addition to body.
    char tmp_status[256];
    std::snprintf(tmp_status, sizeof(tmp_status), "/tmp/intent-kev-status.XXXXXX");
    int fd_status = mkstemp(tmp_status);
    if (fd_status >= 0) ::close(fd_status);

    const char* argv[] = {
        "curl", "-fsSL",
        "--connect-timeout", to_s.c_str(),
        "--max-time",        to_s.c_str(),
        "-X", "POST",
        "-H", "Content-Type: application/json",
        "--data-binary", body_arg.c_str(),
        "-o", tmp_out,
        "--write-out", "%{http_code}",
        "-s",
        url.c_str(),
        nullptr
    };
    // Run curl, capture stdout (the status code) into tmp_status.
    posix_spawn_file_actions_t acts;
    posix_spawn_file_actions_init(&acts);
    int log_fd = ::open(tmp_status, O_WRONLY | O_TRUNC, 0600);
    if (log_fd >= 0) {
        posix_spawn_file_actions_adddup2(&acts, log_fd, STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&acts, log_fd);
    }

    pid_t pid = -1;
    int rc = posix_spawnp(&pid, argv[0], &acts, nullptr,
        const_cast<char**>(argv), environ);
    posix_spawn_file_actions_destroy(&acts);
    if (log_fd >= 0) ::close(log_fd);

    int exit_code = -1;
    if (rc == 0) {
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFEXITED(status)) exit_code = WEXITSTATUS(status);
    }

    // Read response body.
    std::string response_body;
    FILE* f = std::fopen(tmp_out, "rb");
    if (f) {
        char buf[4096];
        while (size_t n = std::fread(buf, 1, sizeof(buf), f))
            response_body.append(buf, n);
        std::fclose(f);
    }

    // Read HTTP status code.
    std::string status_text;
    FILE* sf = std::fopen(tmp_status, "rb");
    if (sf) {
        char buf[32] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, sf);
        (void)n;
        std::fclose(sf);
        status_text = buf;
    }

    std::remove(tmp_in);
    std::remove(tmp_out);
    std::remove(tmp_status);

    if (exit_code != 0) {
        const int http = status_text.empty() ? 0 : std::stoi(status_text);
        if (http == 400)
            throw std::invalid_argument("bad request (HTTP 400): " + response_body);
        if (http == 501)
            throw std::invalid_argument(
                "model does not support /v1/systemone (HTTP 501): " + response_body);
        throw std::runtime_error(
            "HTTP POST failed (curl exit " + std::to_string(exit_code) +
            ", HTTP " + status_text + "): " + response_body);
    }
    return response_body;
}

// ---------------------------------------------------------------------------
// Round a floating-point value to N decimal places (matches Laya output).
// ---------------------------------------------------------------------------
std::string roundedStr(double v, int places = 4) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(places) << v;
    return oss.str();
}

// ---------------------------------------------------------------------------
// Reorder keys of a JSON object to match a reference order.
// Keys that only appear in `source` (not in `order`) are appended afterwards.
// ---------------------------------------------------------------------------
j::Value reorderObject(const j::Value& source,
    const std::vector<std::string>& order) {
    j::Value result;
    result.kind = j::Value::Kind::Object;
    for (const auto& key : order) {
        const j::Value* v = source.find(key);
        if (v) result.object.emplace_back(key, *v);
    }
    // Append any keys not in order.
    for (const auto& pair : source.object) {
        bool found = false;
        for (const auto& k : order) if (k == pair.first) { found = true; break; }
        if (!found) result.object.emplace_back(pair);
    }
    return result;
}

// ---------------------------------------------------------------------------
// Round all numeric leaves in a JSON value (4 decimal places).
// ---------------------------------------------------------------------------
j::Value roundNumerics(const j::Value& v) {
    if (v.kind == j::Value::Kind::Number) {
        j::Value out;
        out.kind = j::Value::Kind::Number;
        out.text = roundedStr(std::stod(v.text));
        return out;
    }
    if (v.kind == j::Value::Kind::Object) {
        j::Value out;
        out.kind = j::Value::Kind::Object;
        for (const auto& pair : v.object)
            out.object.emplace_back(pair.first, roundNumerics(pair.second));
        return out;
    }
    if (v.kind == j::Value::Kind::Array) {
        j::Value out;
        out.kind = j::Value::Kind::Array;
        for (const auto& item : v.array)
            out.array.push_back(roundNumerics(item));
        return out;
    }
    return v;
}

// ---------------------------------------------------------------------------
// Parse the question order from the Intent request so we can reorder answers.
// Returns a list of question IDs in insertion order, and for each choice/score
// question, its option labels in insertion order.
// ---------------------------------------------------------------------------
struct QuestionMeta {
    std::string id;
    std::vector<std::string> option_labels;  // empty for noul
};

std::vector<QuestionMeta> parseQuestionMeta(const j::Value& req) {
    std::vector<QuestionMeta> result;
    const j::Value* qs = req.find("questions");
    if (!qs || qs->kind != j::Value::Kind::Object) return result;
    for (const auto& named : qs->object) {
        QuestionMeta meta;
        meta.id = named.first;
        const j::Value& q = named.second;
        const j::Value* type_v = q.find("type");
        const std::string type = type_v ? type_v->text : "";
        const j::Value* criteria = q.find("criteria");
        if (type == "score" && criteria && criteria->kind == j::Value::Kind::Array) {
            // Kev score probabilities are keyed by the zero-based level index,
            // not by the human-readable criterion description.
            for (size_t i = 0; i < criteria->array.size(); ++i)
                meta.option_labels.push_back(std::to_string(i));
        } else if (type == "choice" && criteria) {
            if (criteria->kind == j::Value::Kind::Object) {
                for (const auto& opt : criteria->object)
                    meta.option_labels.push_back(opt.first);
            } else if (criteria->kind == j::Value::Kind::Array) {
                for (const auto& item : criteria->array)
                    meta.option_labels.push_back(item.text);
            }
        }
        result.push_back(std::move(meta));
    }
    return result;
}

// ---------------------------------------------------------------------------
// Validate Kev-specific constraints and serialise state to string when needed.
// Returns the transformed request body for forwarding to /v1/systemone.
// ---------------------------------------------------------------------------
std::string prepareRequest(const std::string& request_json) {
    const j::Value req = j::parse(request_json);
    j::check(req.kind == j::Value::Kind::Object, "request must be a JSON object");

    // Validate questions.
    const j::Value* qs = req.find("questions");
    j::check(qs && qs->kind == j::Value::Kind::Object && !qs->object.empty()
                && qs->object.size() <= 8,
        "request requires 1..8 questions");

    for (const auto& named : qs->object) {
        const j::Value& q = named.second;
        const j::Value* type_v = q.find("type");
        const std::string type = type_v ? type_v->text : "";
        if (type == "score") {
            const j::Value* criteria = q.find("criteria");
            if (criteria && criteria->kind == j::Value::Kind::Array
                    && criteria->array.size() > 10)
                throw std::invalid_argument(
                    "score question '" + named.first +
                    "' has " + std::to_string(criteria->array.size()) +
                    " levels; Kev supports at most 10");
        }
    }

    // Kev template only accepts text state: serialise objects/arrays.
    j::Value out = req;
    const j::Value* state = req.find("state");
    if (state && state->kind != j::Value::Kind::String) {
        // Replace state with its JSON serialization.
        for (auto& pair : out.object) {
            if (pair.first == "state") {
                j::Value text_state;
                text_state.kind = j::Value::Kind::String;
                text_state.text = state->dump();
                pair.second = text_state;
                break;
            }
        }
    }

    return out.dump();
}

// ---------------------------------------------------------------------------
// Reorder server response to match input question/option order.
// ---------------------------------------------------------------------------
std::string normalizeResponse(const std::string& server_json,
    const std::vector<QuestionMeta>& meta) {
    j::Value resp = j::parse(server_json);
    j::check(resp.kind == j::Value::Kind::Object,
        "unexpected non-object response from llama-server");

    j::Value* answers_ptr = nullptr;
    for (auto& pair : resp.object) {
        if (pair.first == "answers") { answers_ptr = &pair.second; break; }
    }
    if (!answers_ptr || answers_ptr->kind != j::Value::Kind::Object)
        throw std::runtime_error("server response missing 'answers' object");

    // Reorder answers to match input question order.
    std::vector<std::string> q_ids;
    for (const auto& m : meta) q_ids.push_back(m.id);
    j::Value ordered_answers = reorderObject(*answers_ptr, q_ids);

    // For each answer, reorder probabilities to match input option order.
    for (auto& qa : ordered_answers.object) {
        // Find the meta for this question.
        const QuestionMeta* qm = nullptr;
        for (const auto& m : meta)
            if (m.id == qa.first) { qm = &m; break; }

        j::Value& answer = qa.second;
        if (qm && !qm->option_labels.empty()) {
            for (auto& field : answer.object) {
                if (field.first == "probabilities"
                        && field.second.kind == j::Value::Kind::Object) {
                    field.second = reorderObject(field.second, qm->option_labels);
                }
            }
        }
        // Round all numerics in the answer.
        qa.second = roundNumerics(answer);
    }

    // Replace answers in response.
    for (auto& pair : resp.object) {
        if (pair.first == "answers") { pair.second = ordered_answers; break; }
    }

    return resp.dump();
}

// ---------------------------------------------------------------------------
// Pick a free local TCP port by binding to :0 and immediately closing.
// ---------------------------------------------------------------------------
int pickFreePort() {
    int sock = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) throw std::runtime_error("cannot create socket to find free port");
    struct sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = 0;
    if (::bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(sock);
        throw std::runtime_error("cannot bind to :0 to find free port");
    }
    socklen_t len = sizeof(addr);
    ::getsockname(sock, reinterpret_cast<sockaddr*>(&addr), &len);
    int port = ntohs(addr.sin_port);
    ::close(sock);
    return port;
}

}  // namespace

// ---------------------------------------------------------------------------
// KevBackend::Impl
// ---------------------------------------------------------------------------
struct KevBackend::Impl {
    SpacemiT::IntentConfig config;
    int                 request_timeout_ms = 30000;
    std::string         endpoint;         // http://127.0.0.1:<port>/v1/systemone
    std::unique_ptr<ServerProcess> server;

    explicit Impl(const SpacemiT::IntentConfig& cfg) : config(cfg) {
        request_timeout_ms = config.request_timeout_ms > 0 ? config.request_timeout_ms : 30000;

        // Validate Kev-specific constraints.
        if (config.pad_multiple != 0)
            throw std::invalid_argument(
                "pad_multiple must be 0 for the kev engine");
        if (config.provider != "cpu")
            throw std::invalid_argument(
                "kev engine only supports provider=\"cpu\" on this build; "
                "\"spacemit\" is not yet validated for Kev");

        // Resolve server binary: explicit config takes precedence, then env,
        // then a sibling binary or PATH.
        std::string server_path;
        if (!config.server_path.empty()) {
            server_path = config.server_path;
        } else {
            const char* env = std::getenv("SPACEMIT_INTENT_KEV_SERVER_PATH");
            if (env && *env) {
                server_path = env;
            } else {
                const fs::path beside =
                    fs::path(config.model_dir).parent_path() / "llama-server";
                if (fs::is_regular_file(beside))
                    server_path = beside.string();
                else
                    server_path = "llama-server";
            }
        }

        // Find the GGUF file in model_dir.
        std::string gguf_path;
        {
            std::error_code ec;
            for (const auto& entry : fs::directory_iterator(config.model_dir, ec)) {
                if (entry.path().extension() == ".gguf"
                        && fs::is_regular_file(entry.path())) {
                    gguf_path = entry.path().string();
                    break;
                }
            }
            if (gguf_path.empty())
                throw std::runtime_error(
                    "no .gguf file found in model_dir: " + config.model_dir);
        }

        const int port = pickFreePort();
        server = std::make_unique<ServerProcess>(
            server_path, gguf_path, port,
            /*ctx_size=*/4096,
            /*startup_ms=*/config.startup_timeout_ms > 0 ? config.startup_timeout_ms : 60000);

        endpoint = "http://127.0.0.1:" + std::to_string(port) + "/v1/systemone";
    }
};

// ---------------------------------------------------------------------------
// KevBackend public API
// ---------------------------------------------------------------------------
KevBackend::KevBackend(const SpacemiT::IntentConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

KevBackend::~KevBackend() = default;

std::string KevBackend::Call(const std::string& request_json) {
    // Parse the request to extract question/option order for response reordering.
    const j::Value req = j::parse(request_json);
    const std::vector<QuestionMeta> meta = parseQuestionMeta(req);

    // Validate and transform the request for Kev.
    const std::string forwarded = prepareRequest(request_json);

    // POST to llama-server.
    const std::string server_response =
        httpPost(impl_->endpoint, forwarded, impl_->request_timeout_ms);

    // Reorder and round the response.
    return normalizeResponse(server_response, meta);
}

std::string KevBackend::RuntimeVersion() const {
    return impl_->server->version();
}

BackendCapabilities KevBackend::Capabilities() const {
    BackendCapabilities caps;
    caps.action_probability = false;  // Kev has no action head
    caps.max_questions      = 8;
    caps.max_options        = 64;
    caps.max_score_levels   = 10;     // llama-server Kev hard limit
    caps.pad_multiple       = false;
    caps.spacemit_ep        = false;
    return caps;
}

}  // namespace spacemit_intent
