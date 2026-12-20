// Copyright (c) 2025 SpacemiT
// SPDX-License-Identifier: MIT
// Adapted from SpacemiT's Laya sample for the SpacemiT EP; see NOTICE.

#include "frontend.hpp"

#include <fstream>
#include <iterator>

namespace laya {
namespace j = json;
namespace fs = std::filesystem;

std::string ReadFile(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("cannot read " + path.string());
    std::string result{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    if (stream.bad())
        throw std::runtime_error("failed reading " + path.string());
    return result;
}

namespace {
std::string rounded(double value) { return j::python_float(std::nearbyint(value * 10000.0) / 10000.0); }
}  // namespace

Frontend::Frontend(const fs::path& directory, int pad_multiple) :
    chars_(ReadFile(directory / "tokenizer-chars.bin")),
    merges_(ReadFile(directory / "tokenizer-merges.bin")),
    tokenizer_(j::parse(ReadFile(directory / "tokenizer.json")), reinterpret_cast<const uint8_t*>(chars_.data()),
            chars_.size(), reinterpret_cast<const uint8_t*>(merges_.data()), merges_.size()),
    pad_multiple_(pad_multiple) {}

Inputs Frontend::Prepare(const std::string& text) const {
    j::check(text.size() <= 65536, "request exceeds 65536 bytes");
    Inputs input;
    input.request = laya::read_request(text);
    input.batch = int64_t(input.request.questions.size());
    for (const auto& question : input.request.questions) {
        input.sequences.push_back(laya::sequence(tokenizer_, input.request, question));
        const auto& sequence = input.sequences.back();
        input.length = std::max(input.length, int64_t(sequence.ids.size()));
        input.options = std::max(input.options, int64_t(sequence.markers.size()));
        input.tokens += int64_t(sequence.ids.size());
        input.types.push_back(question.type_id);
    }
    j::check(input.tokens <= 4096, "request exceeds 4096 valid tokens");
    // Padded positions are masked like the shorter questions of one batch.
    if (pad_multiple_ > 1)
        input.length = std::min<int64_t>(1024, (input.length + pad_multiple_ - 1) / pad_multiple_ * pad_multiple_);
    input.ids.assign(size_t(input.batch * input.length), 0);
    input.attention.assign(input.ids.size(), 0);
    input.markers.assign(size_t(input.batch * input.options), 0);
    input.mask = std::make_unique<bool[]>(input.markers.size());
    for (int64_t i = 0; i < input.batch; ++i) {
        const auto& sequence = input.sequences[size_t(i)];
        std::copy(sequence.ids.begin(), sequence.ids.end(), input.ids.begin() + i * input.length);
        std::fill_n(input.attention.begin() + i * input.length, sequence.ids.size(), 1);
        std::copy(sequence.markers.begin(), sequence.markers.end(), input.markers.begin() + i * input.options);
        std::fill_n(input.mask.get() + i * input.options, sequence.markers.size(), true);
    }
    return input;
}

std::string Response(const Inputs& input, const float* logits, const float* acts, const j::Value& config) {
    std::string result = "{\"model\":\"laya-rl-agent\",\"answers\":{";
    for (int64_t row = 0; row < input.batch; ++row) {
        const auto& question = input.request.questions[size_t(row)];
        const size_t count = question.options.size();
        const auto* temperature = config.find("temperature");
        double scale = temperature ? std::stod(temperature->array.at(size_t(question.type_id)).text) : 1.0;
        const auto* buckets = config.find("temperature_by_options");
        const char* option_bucket = count <= 2 ? "2" : count <= 5 ? "3-5" : count <= 10 ? "6-10" : "11+";
        const std::string bucket = question.type + ":" + option_bucket;
        if (buckets && buckets->find(bucket))
            scale = std::stod(buckets->at(bucket).text);
        scale = std::max(scale, 0.001);
        std::vector<float> probs(count);
        for (size_t i = 0; i < count; ++i)
            probs[i] = logits[row * input.options + int64_t(i)] / float(scale);
        float maximum = *std::max_element(probs.begin(), probs.end()), sum = 0;
        for (auto& p : probs) {
            p = std::exp(p - maximum);
            sum += p;
        }
        for (auto& p : probs)
            p /= sum;
        double entropy = 0, expectation = 0;
        for (size_t i = 0; i < count; ++i) {
            entropy -= probs[i] * std::log(std::max(double(probs[i]), 1e-12));
            expectation += i * double(probs[i]);
        }
        const double confidence = std::clamp(1.0 - entropy / std::log(double(count)), 0.0, 1.0);
        const double act = 1.0 / (1.0 + std::exp(double(acts[row * 2 + 1]) - acts[row * 2]));
        if (row)
            result += ',';
        result += j::quoted(question.id) + ":{\"type\":" + j::quoted(question.type);
        if (question.type_id == 2) {
            result +=
                ",\"noul\":" + rounded(probs[1]) + ",\"confidence\":" + rounded(std::max(probs[1], 1.0f - probs[1]));
        } else {
            if (question.type_id == 0)
                result += ",\"choice\":" +
                    j::quoted(question.labels[size_t(std::max_element(probs.begin(), probs.end()) - probs.begin())]);
            else {
                result += ",\"score\":" + rounded(expectation) + ",\"legend\":{";
                for (size_t i = 0; i < count; ++i) {
                    if (i)
                        result += ',';
                    result += j::quoted(std::to_string(i)) + ':' + question.legend[i].dump(false);
                }
                result += '}';
            }
            result += ",\"probabilities\":{";
            for (size_t i = 0; i < count; ++i) {
                if (i)
                    result += ',';
                result += j::quoted(question.labels[i]) + ':' + rounded(probs[i]);
            }
            result += "},\"confidence\":" + rounded(confidence);
        }
        result += ",\"action\":{\"act_probability\":" + rounded(act) + "}}";
    }
    return result + "},\"usage\":{\"input_tokens\":" + std::to_string(input.tokens) + ",\"output_tokens\":0}}";
}

}  // namespace laya
