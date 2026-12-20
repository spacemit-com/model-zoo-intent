/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Manages a llama-server child process serving a single GGUF model.
 * Construction spawns the server and blocks until /health returns "ok"
 * or the startup timeout elapses (throws std::runtime_error on failure).
 * Destruction sends SIGTERM, then SIGKILL if the process does not exit
 * within 2 seconds. The server is bound to 127.0.0.1 on the given port.
 */
#ifndef SERVER_PROCESS_HPP
#define SERVER_PROCESS_HPP

#include <string>

namespace spacemit_intent {

class ServerProcess {
public:
    // Spawn llama-server for model_path, bind to 127.0.0.1:port.
    // server_path: absolute path to the llama-server binary.
    // ctx_size:    llama context size (default 4096 covers all Intent requests).
    // startup_ms:  health-check timeout in milliseconds.
    ServerProcess(const std::string& server_path,
        const std::string& model_path,
        int port,
        int ctx_size = 4096,
        int startup_ms = 30000);
    ~ServerProcess();

    ServerProcess(const ServerProcess&)            = delete;
    ServerProcess& operator=(const ServerProcess&) = delete;

    int port() const { return port_; }

    // Returns the llama-server version string read at startup, e.g.
    // "llama-server 0.9.0-dev (build 12276, commit 5625bff2b)".
    const std::string& version() const { return version_; }

private:
    int         pid_     = -1;
    int         port_    = 0;
    std::string version_;

    void shutdown();
};

}  // namespace spacemit_intent
#endif  // SERVER_PROCESS_HPP
