#!/usr/bin/env bash
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
#
# Exercise KevBackend against a fake llama-server process. No GGUF or real
# llama-server is needed; this covers the actual C++ curl/HTTP/normalisation path.

set -euo pipefail

component_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/intent-kev-contract.XXXXXX")"
trap 'rm -rf "${work}"' EXIT

cat > "${work}/fake-llama-server" <<'PYEOF'
#!/usr/bin/env python3
"""Small llama-server stand-in for KevBackend contract tests."""
import json
import os
import sys
import time
import http.server

port = int(sys.argv[sys.argv.index("--port") + 1])
mode = os.environ.get("SPACEMIT_INTENT_MOCK_MODE", "ok")
capture_path = os.environ.get("SPACEMIT_INTENT_MOCK_REQUEST_FILE", "")

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def _send(self, status, body):
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, '{"status":"ok"}')
        elif self.path == "/props":
            self._send(200, '{"build_info" : "mock-build-123"}')
        else:
            self._send(404, '{"error":"not found"}')

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        request_body = self.rfile.read(length).decode("utf-8")
        if capture_path:
            with open(capture_path, "w", encoding="utf-8") as out:
                out.write(request_body)

        if mode == "timeout":
            time.sleep(5)
            return
        if mode in ("http400", "http501", "http503"):
            status = int(mode.removeprefix("http"))
            self._send(status, json.dumps({"error": "mock HTTP error"}))
            return

        response = {
            "model": "mock-kev",
            # Intentionally return questions and option probabilities out of
            # request order; KevBackend must restore the request order.
            "answers": {
                "scoreq": {
                    "type": "score",
                    "score": 1.23456789,
                    "legend": {"2": "high", "1": "medium", "0": "low"},
                    "probabilities": {"2": 0.87654321, "1": 0.11111111, "0": 0.01234568},
                    "confidence": 0.456789012,
                },
                "noulq": {"type": "noul", "noul": 0.987654321},
                "choiceq": {
                    "type": "choice",
                    "choice": "alpha",
                    "probabilities": {"alpha": 0.876543219, "zed": 0.123456781},
                    "confidence": 0.123456789,
                },
            },
            "usage": {"input_tokens": 31, "output_tokens": 0},
        }
        self._send(200, json.dumps(response, separators=(",", ":")))

http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
PYEOF
chmod +x "${work}/fake-llama-server"

mkdir -p "${work}/model"
printf 'fixture gguf\n' > "${work}/model/mock.gguf"

cat > "${work}/kev_contract_test.cpp" <<'CPPEOF'
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include "backends/kev/kev_backend.hpp"
#include "spacemit_intent.h"

namespace fs = std::filesystem;

static int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

static SpacemiT::IntentConfig configFor(const char* server, const char* model_dir) {
    SpacemiT::IntentConfig config;
    config.engine = "kev";
    config.provider = "cpu";
    config.model_dir = model_dir;
    config.server_path = server;
    config.startup_timeout_ms = 5000;
    config.request_timeout_ms = 1000;
    return config;
}

int main(int argc, char** argv) {
    if (argc != 5) return fail("usage: test <mode> <fake-server> <model-dir> <capture-file>");
    const std::string mode(argv[1]);
    const std::string server(argv[2]);
    const std::string model_dir(argv[3]);
    const std::string capture(argv[4]);
    setenv("SPACEMIT_INTENT_MOCK_MODE", mode.c_str(), 1);
    setenv("SPACEMIT_INTENT_MOCK_REQUEST_FILE", capture.c_str(), 1);

    if (mode == "local") {
        auto bad_padding = configFor(server.c_str(), model_dir.c_str());
        bad_padding.pad_multiple = 1;
        try { spacemit_intent::KevBackend backend(bad_padding); return fail("nonzero pad_multiple accepted"); }
        catch (const std::invalid_argument&) {}

        auto bad_provider = configFor(server.c_str(), model_dir.c_str());
        bad_provider.provider = "spacemit";
        try { spacemit_intent::KevBackend backend(bad_provider); return fail("provider=spacemit accepted"); }
        catch (const std::invalid_argument&) {}
        std::cout << "PASS local_config_rejections\n";
        return 0;
    }

    auto config = configFor(server.c_str(), model_dir.c_str());
    spacemit_intent::KevBackend backend(config);

    if (mode == "ok") {
        if (backend.RuntimeVersion() != "llama-server mock-build-123")
            return fail("could not parse build_info from whitespace-formatted /props JSON");
        const std::string too_many = R"({"state":"s","questions":{"q":{"type":"score","instructions":"rate","criteria":["0","1","2","3","4","5","6","7","8","9","10"]}}})";
        try {
            (void)backend.Call(too_many);
            return fail("score with more than ten levels was accepted");
        } catch (const std::invalid_argument& error) {
            if (std::string(error.what()).find("at most 10") == std::string::npos)
                return fail(std::string("unexpected score-limit error: ") + error.what());
        }
        if (fs::exists(capture)) return fail("over-limit request reached the server");

        const std::string request = R"({"state":{"battery":20,"location":"lab"},"questions":{"choiceq":{"type":"choice","instructions":"choose","criteria":{"zed":"first","alpha":"second"}},"noulq":{"type":"noul","instructions":"is true?"},"scoreq":{"type":"score","instructions":"rate","criteria":["low","medium","high"]}}})";
        std::cout << backend.Call(request);
        return 0;
    }

    const std::string request = R"({"state":"test","questions":{"q":{"type":"noul","instructions":"is true?"}}})";
    try {
        (void)backend.Call(request);
        return fail("expected HTTP error was accepted");
    } catch (const std::invalid_argument& error) {
        const std::string text(error.what());
        if (mode != "http400" && mode != "http501") return fail("unexpected invalid_argument for " + mode);
        const std::string expected = mode == "http400" ? "HTTP 400" : "HTTP 501";
        if (text.find(expected) == std::string::npos)
            return fail("HTTP error mapping mismatch: " + text);
        std::cout << "PASS " << mode << "_mapped_to_invalid_argument\n";
        return 0;
    } catch (const std::runtime_error& error) {
        if (mode == "timeout" && std::string(error.what()).find("curl exit 28") != std::string::npos) {
            std::cout << "PASS timeout_mapped_to_runtime_error\n";
            return 0;
        }
        return fail("unexpected runtime error: " + std::string(error.what()));
    }
}
CPPEOF

"${CXX:-c++}" -std=c++17 -O1 -Wall -Wextra -Werror \
  -I"${component_dir}/include" -I"${component_dir}/src" \
  "${work}/kev_contract_test.cpp" \
  "${component_dir}/src/backends/kev/kev_backend.cpp" \
  "${component_dir}/src/backends/kev/server_process.cpp" \
  "${component_dir}/src/model_fetch.cpp" \
  -o "${work}/kev_contract_test"

"${work}/kev_contract_test" local "${work}/fake-llama-server" "${work}/model" "${work}/unused.json"
"${work}/kev_contract_test" ok "${work}/fake-llama-server" "${work}/model" "${work}/captured.json" > "${work}/response.json"
python3 - "${work}/response.json" "${work}/captured.json" <<'PYEOF'
import json
import sys

response = json.load(open(sys.argv[1], encoding="utf-8"))
request = json.load(open(sys.argv[2], encoding="utf-8"))
answers = response["answers"]
assert list(answers) == ["choiceq", "noulq", "scoreq"], list(answers)
assert list(answers["choiceq"]["probabilities"]) == ["zed", "alpha"]
assert answers["choiceq"]["probabilities"] == {"zed": 0.1235, "alpha": 0.8765}
assert answers["choiceq"]["confidence"] == 0.1235
assert answers["noulq"]["noul"] == 0.9877
assert "confidence" not in answers["noulq"]
assert answers["scoreq"]["score"] == 1.2346
assert list(answers["scoreq"]["probabilities"]) == ["0", "1", "2"]
assert answers["scoreq"]["confidence"] == 0.4568
assert all("action" not in answer for answer in answers.values())
assert json.loads(request["state"]) == {"battery": 20, "location": "lab"}, request["state"]
assert list(request["questions"]) == ["choiceq", "noulq", "scoreq"]
assert list(request["questions"]["choiceq"]["criteria"]) == ["zed", "alpha"]
print("PASS KevBackend request forwarding, response order, rounding and model-specific noul contract")
PYEOF

for mode in http400 http501 timeout; do
  "${work}/kev_contract_test" "$mode" "${work}/fake-llama-server" "${work}/model" "${work}/${mode}.json"
done

echo "PASS --kev-contract"
