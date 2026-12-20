/*
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    */
#ifndef FRONTEND_HPP
#define FRONTEND_HPP

#include <filesystem>  // NOLINT(build/c++17): this component requires C++17.
#include <memory>
#include <string>
#include <vector>

#include "request.h"

namespace laya {

std::string ReadFile(const std::filesystem::path& path);

struct Inputs {
    Request request;
    std::vector<Sequence> sequences;
    std::vector<int64_t> ids, attention, markers, types;
    std::unique_ptr<bool[]> mask;
    int64_t batch = 0, length = 0, options = 0, tokens = 0;
};

class Frontend {
public:
    explicit Frontend(const std::filesystem::path& directory, int pad_multiple = 0);
    Frontend(const Frontend&) = delete;
    Frontend& operator=(const Frontend&) = delete;
    Inputs Prepare(const std::string& text) const;

private:
    // These buffers must outlive tokenizer_, whose tables reference them.
    std::string chars_, merges_;
    MetaspaceBpe tokenizer_;
    int pad_multiple_;
};

std::string Response(const Inputs& input, const float* logits, const float* acts, const json::Value& config);

}  // namespace laya
#endif  // FRONTEND_HPP
