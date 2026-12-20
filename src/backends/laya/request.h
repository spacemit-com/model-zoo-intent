// Copyright (c) 2025 SpacemiT
// SPDX-License-Identifier: MIT
// Adapted from SpacemiT's Laya sample for the SpacemiT EP; see NOTICE.

#ifndef REQUEST_H
#define REQUEST_H
#include "metaspace_bpe.h"

namespace laya {
struct QuestionSpec {
    std::string id, type, instructions;
    std::vector<std::string> labels, options;
    std::vector<json::Value> legend;
    int type_id = 0;
};
struct Request {
    std::string state;
    std::vector<QuestionSpec> questions;
};
inline std::string render(const json::Value& value) {
    return value.kind == json::Value::Kind::String ? value.text : value.dump();
}
inline std::string without_mask(std::string text) {
    size_t position = 0;
    while ((position = text.find("<mask>", position)) != std::string::npos) {
        text.replace(position, 6, " ");
        ++position;
    }
    return text;
}
inline Request read_request(std::string_view input) {
    using K = json::Value::Kind;
    const auto value = json::parse(input);
    json::check(value.kind == K::Object, "request must be a JSON object");
    const auto& state = value.at("state");
    json::check(state.kind == K::Object || state.kind == K::Array || state.kind == K::String,
        "state must be string, object or array");
    Request result;
    result.state = without_mask(render(state));
    const auto& questions = value.at("questions");
    json::check(questions.kind == K::Object && !questions.object.empty() && questions.object.size() <= 8,
        "request requires 1..8 questions");
    for (const auto& named : questions.object) {
        const auto& q = named.second;
        QuestionSpec spec;
        spec.id = named.first;
        spec.type = q.at("type").string();
        spec.instructions = without_mask(q.at("instructions").string());
        json::check(!spec.id.empty() && spec.id.size() <= 256, "question id must contain 1..256 bytes");
        const auto* criteria = q.find("criteria");
        if (spec.type == "choice") {
            json::check(criteria && (criteria->kind == K::Object || criteria->kind == K::Array),
                "choice requires criteria object or string array");
            if (criteria->kind == K::Object)
                for (const auto& item : criteria->object) {
                    spec.labels.push_back(item.first);
                    const bool absent =
                        item.second.kind == K::Null || (item.second.kind == K::String && item.second.text.empty());
                    spec.options.push_back(item.first + (absent ? "" : ": " + render(item.second)));
                }
            else
                for (const auto& item : criteria->array) {
                    const auto& text = item.string();
                    json::check(std::find(spec.labels.begin(), spec.labels.end(), text) == spec.labels.end(),
                        "duplicate choice label");
                    spec.labels.push_back(text);
                    spec.options.push_back(text);
                }
        } else if (spec.type == "score") {
            spec.type_id = 1;
            json::check(criteria && criteria->kind == K::Array, "score requires criteria array");
            for (size_t i = 0; i < criteria->array.size(); ++i) {
                spec.labels.push_back(std::to_string(i));
                spec.legend.push_back(criteria->array[i]);
                spec.options.push_back("level " + std::to_string(i) + ": " + render(criteria->array[i]));
            }
        } else {
            json::check(spec.type == "noul", "unsupported question type");
            spec.type_id = 2;
            json::check(
                !criteria || criteria->kind == K::Null || criteria->kind == K::Object, "noul criteria must be object");
            for (const auto& text : {std::string("false"), std::string("true")}) {
                const auto* criterion = criteria ? criteria->find(text) : nullptr;
                const bool absent = !criterion || criterion->kind == K::Null ||
                    (criterion->kind == K::String && criterion->text.empty());
                const std::string fallback =
                    text == "false" ? "no, the statement does not hold" : "yes, the statement holds";
                spec.labels.push_back(text);
                spec.options.push_back(text + ": " + (absent ? fallback : render(*criterion)));
            }
        }
        json::check(spec.options.size() >= 2 && spec.options.size() <= 64, "each question requires 2..64 options");
        for (auto& option : spec.options)
            option = without_mask(std::move(option));
        result.questions.push_back(std::move(spec));
    }
    return result;
}
struct Sequence {
    std::vector<int32_t> ids;
    std::vector<uint32_t> markers;
};
inline Sequence sequence(const MetaspaceBpe& tokenizer, const Request& request, const QuestionSpec& question) {
    auto head = tokenizer.encode(question.type + " question: " + question.instructions);
    std::vector<std::vector<int32_t>> options;
    int total = 0;
    for (const auto& text : question.options) {
        auto tokens = tokenizer.encode(" " + text);
        if (tokens.size() > 48)
            tokens.resize(48);
        tokens.insert(tokens.begin(), 4);
        total += int(tokens.size());
        options.push_back(std::move(tokens));
    }
    int budget = 256 - total;
    if (budget < 16) {
        const int per = std::max(4, 240 / int(options.size()));
        total = 0;
        for (auto& tokens : options) {
            if (tokens.size() > size_t(per))
                tokens.resize(size_t(per));
            total += int(tokens.size());
        }
        budget = 256 - total;
    }
    if (head.size() > size_t(std::max(8, budget)))
        head.resize(size_t(std::max(8, budget)));
    Sequence output;
    output.ids.push_back(2);
    output.ids.insert(output.ids.end(), head.begin(), head.end());
    output.ids.push_back(1);
    for (const auto& tokens : options) {
        output.markers.push_back(uint32_t(output.ids.size()));
        output.ids.insert(output.ids.end(), tokens.begin(), tokens.end());
    }
    output.ids.push_back(1);
    json::check(output.ids.size() < 1024, "question header exceeds token capacity");
    auto state = tokenizer.encode(request.state);
    state.resize(std::min(state.size(), size_t(1023) - output.ids.size()));
    output.ids.insert(output.ids.end(), state.begin(), state.end());
    output.ids.push_back(1);
    return output;
}
}  // namespace laya

#endif  // REQUEST_H
