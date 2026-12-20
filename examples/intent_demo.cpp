/*
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    */
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "spacemit_intent.h"

int main(int argc, char** argv) {
    try {
        SpacemiT::IntentConfig config = SpacemiT::IntentConfig::Preset("laya");
        std::string request_path;
        int runs = 20;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--help") {
                std::cout
                    << "Usage: spacemit-intent-demo --request FILE [--model-dir DIR]"
                        " [--provider spacemit|cpu] [--threads 1..8]"
                        " [--runs 1..1000]\n";
                return 0;
            }
            if (i + 1 == argc)
                throw std::invalid_argument("missing value for " + key);
            const std::string value = argv[++i];
            if (key == "--model-dir")
                config.model_dir = value;
            else if (key == "--request")
                request_path = value;
            else if (key == "--provider")
                config.provider = value;
            else if (key == "--threads") {
                if (value.size() != 1 || value[0] < '1' || value[0] > '8')
                    throw std::invalid_argument("threads must be in 1..8");
                config.num_threads = value[0] - '0';
            } else if (key == "--runs") {
                runs = std::stoi(value);
                if (runs < 1 || runs > 1000)
                    throw std::invalid_argument("runs must be in 1..1000");
            } else
                throw std::invalid_argument("unknown argument: " + key);
        }
        if (request_path.empty())
            throw std::invalid_argument("--request is required; see --help");
        std::ifstream stream(request_path, std::ios::binary);
        if (!stream)
            throw std::runtime_error("cannot read request: " + request_path);
        const std::string request{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
        SpacemiT::IntentEngine engine(config);
        std::cerr << "ORT=" << engine.GetRuntimeVersion() << " provider=" << config.provider
                    << " threads=" << config.num_threads << '\n';
        const auto timed = [&engine, &request](std::string* response) {
            const auto start = std::chrono::steady_clock::now();
            *response = engine.Call(request);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        };
        // One untimed call first: it also prepares the EP for this input shape.
        std::string response;
        std::cerr << "warmup_ms=" << timed(&response) << " (1 call, not counted)\n";
        std::vector<double> times;
        for (int i = 0; i < runs; ++i)
            times.push_back(timed(&response));
        std::sort(times.begin(), times.end());
        std::cerr << "call_ms median=" << times[times.size() / 2] << " min=" << times.front() << " max=" << times.back()
                    << " over " << runs << " calls\n";
        std::cout << response << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "spacemit-intent-demo: " << error.what() << '\n';
        return 1;
    }
}
