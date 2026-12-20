/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "server_process.hpp"

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

namespace spacemit_intent {
namespace {

// Run curl silently, return body or empty on failure.
std::string httpGet(const std::string& url, int timeout_ms) {
    std::string out;
    char tmp[256];
    std::snprintf(tmp, sizeof(tmp), "/tmp/intent-kev-curl.XXXXXX");
    int fd = mkstemp(tmp);
    if (fd < 0) return {};
    ::close(fd);

    const std::string to_s = std::to_string(timeout_ms / 1000 + 1);
    const char* argv[] = {
        "curl", "-fsSL", "--connect-timeout", to_s.c_str(),
        "--max-time", to_s.c_str(), "-o", tmp, url.c_str(), nullptr
    };
    posix_spawn_file_actions_t acts;
    posix_spawn_file_actions_init(&acts);
    pid_t pid = -1;
    if (posix_spawnp(&pid, argv[0], &acts, nullptr,
            const_cast<char**>(argv), environ) == 0) {
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            FILE* f = std::fopen(tmp, "rb");
            if (f) {
                char buf[4096];
                while (size_t n = std::fread(buf, 1, sizeof(buf), f))
                    out.append(buf, n);
                std::fclose(f);
            }
        }
    }
    posix_spawn_file_actions_destroy(&acts);
    std::remove(tmp);
    return out;
}

std::string extractStringField(const std::string& json, const std::string& field) {
    const std::string key = "\"" + field + "\"";
    auto pos = json.find(key);
    if (pos == std::string::npos) return {};
    pos += key.size();
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (pos == json.size() || json[pos++] != ':') return {};
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (pos == json.size() || json[pos++] != '"') return {};

    const size_t begin = pos;
    bool escaped = false;
    for (; pos < json.size(); ++pos) {
        const char c = json[pos];
        if (c == '"' && !escaped)
            return json.substr(begin, pos - begin);
        if (c == '\\' && !escaped)
            escaped = true;
        else
            escaped = false;
    }
    return {};
}

std::string extractVersion(const std::string& props_json) {
    std::string version = extractStringField(props_json, "version");
    if (version.empty())
        version = extractStringField(props_json, "build_info");
    if (version.empty())
        return "llama-server (version unknown)";
    return "llama-server " + version;
}

}  // namespace

ServerProcess::ServerProcess(const std::string& server_path,
    const std::string& model_path,
    int port,
    int ctx_size,
    int startup_ms)
    : port_(port) {
    const std::string port_s    = std::to_string(port);
    const std::string ctx_s     = std::to_string(ctx_size);

    // Redirect server stdout/stderr to a log file so it does not pollute the
    // caller's output.  The file is not cleaned up: it is useful for debugging.
    char log_path[256];
    std::snprintf(log_path, sizeof(log_path),
        "/tmp/intent-kev-server-%d.log", port);

    const char* argv[] = {
        server_path.c_str(),
        "--model",    model_path.c_str(),
        "--port",     port_s.c_str(),
        "--host",     "127.0.0.1",
        "--ctx-size", ctx_s.c_str(),
        "--log-disable",
        nullptr
    };

    posix_spawn_file_actions_t acts;
    posix_spawn_file_actions_init(&acts);
    int log_fd = ::open(log_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (log_fd >= 0) {
        posix_spawn_file_actions_adddup2(&acts, log_fd, STDOUT_FILENO);
        posix_spawn_file_actions_adddup2(&acts, log_fd, STDERR_FILENO);
        posix_spawn_file_actions_addclose(&acts, log_fd);
    }

    pid_t pid = -1;
    int rc = posix_spawnp(&pid, argv[0], &acts, nullptr,
        const_cast<char**>(argv), environ);
    posix_spawn_file_actions_destroy(&acts);
    if (log_fd >= 0) ::close(log_fd);

    if (rc != 0)
        throw std::runtime_error(
            std::string("cannot start llama-server: ") + std::strerror(rc));
    pid_ = static_cast<int>(pid);

    // Poll /health until the server is ready or the timeout elapses.
    const std::string health_url =
        "http://127.0.0.1:" + port_s + "/health";
    const auto deadline =
        std::chrono::steady_clock::now() +
        std::chrono::milliseconds(startup_ms);

    bool ready = false;
    while (std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        // Check the process is still alive.
        if (waitpid(pid_, nullptr, WNOHANG) != 0) {
            pid_ = -1;
            throw std::runtime_error(
                "llama-server exited before becoming ready; "
                "check log at " + std::string(log_path));
        }
        const std::string body = httpGet(health_url, 1000);
        if (body.find("\"ok\"") != std::string::npos) {
            ready = true;
            break;
        }
    }
    if (!ready) {
        shutdown();
        throw std::runtime_error(
            "llama-server did not become ready within " +
            std::to_string(startup_ms) + " ms; "
            "check log at " + std::string(log_path));
    }

    // Read the server version from /props.
    const std::string props =
        httpGet("http://127.0.0.1:" + port_s + "/props", 3000);
    version_ = extractVersion(props);
}

ServerProcess::~ServerProcess() { shutdown(); }

void ServerProcess::shutdown() {
    if (pid_ <= 0) return;
    ::kill(pid_, SIGTERM);
    // Give the server 2 s to exit gracefully, then kill it.
    for (int i = 0; i < 20; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        int status = 0;
        if (waitpid(pid_, &status, WNOHANG) != 0) {
            pid_ = -1;
            return;
        }
    }
    ::kill(pid_, SIGKILL);
    waitpid(pid_, nullptr, 0);
    pid_ = -1;
}

}  // namespace spacemit_intent
