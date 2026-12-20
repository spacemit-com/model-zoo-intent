/*
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    */
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "frontend.hpp"

namespace j = laya::json;

namespace {
void Require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void Reject(const std::function<void()>& operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid input was accepted");
}

void Compare(const j::Value& actual, const j::Value& expected) {
    Require(actual.kind == expected.kind, "response field type differs");
    if (actual.kind == j::Value::Kind::Number) {
        Require(std::abs(std::stod(actual.text) - std::stod(expected.text)) <= 0.000101, "response value differs");
    } else if (actual.kind == j::Value::Kind::Object) {
        Require(actual.object.size() == expected.object.size(), "response field count differs");
        for (const auto& item : expected.object)
            Compare(actual.at(item.first), item.second);
    } else if (actual.kind == j::Value::Kind::Array) {
        Require(actual.array.size() == expected.array.size(), "response array size differs");
        for (size_t i = 0; i < actual.array.size(); ++i)
            Compare(actual.array[i], expected.array[i]);
    } else {
        Require(actual.text == expected.text, "response label differs");
    }
}

void BasicContracts() {
    const auto ordered = j::parse(R"({"z": 1, "a": 2})");
    Require(ordered.object[0].first == "z", "option insertion order lost");
    Require(j::parse(R"("\ud83e\udd16")").string() == "🤖", "Unicode surrogate decoding failed");
    Require(j::parse(R"({"a":1e-5,"b":-0.0,"c":1.25})").dump() == R"({"a": 1e-05, "b": -0.0, "c": 1.25})",
        "state rendering differs from Python JSON");
    for (const char* bad : {"", "[1,]", "01", "1e999", R"({"a":1,"a":2})", R"("\ud800")", "{} trailing"})
        Reject([&]() { j::parse(bad); });
    Reject([]() { j::parse(std::string("\"\xc0\x80\"")); });
    Reject([]() { j::parse(std::string(50, '[') + "0" + std::string(50, ']')); });
    for (const char* bad : {R"({"state":"s","questions":{}})", R"({"state":1,"questions":{}})",
                R"({"state":"s","questions":{"q":{"type":"choice","instructions":"i","criteria":["a","a"]}}})",
                R"({"state":"s","questions":{"q":{"type":"choice","instructions":"i","criteria":["a"]}}})",
                R"({"state":"s","questions":{"q":{"type":"unknown","instructions":"i"}}})"})
        Reject([&]() { laya::read_request(bad); });
    laya::Inputs input;
    input.request = laya::read_request(R"({"state":"hello<mask>world","questions":{
        "c":{"type":"choice","instructions":"choose","criteria":{"z":"last","a":"first"}},
        "s":{"type":"score","instructions":"rate","criteria":["low","high"]},
        "n":{"type":"noul","instructions":"true?"}}})");
    Require(input.request.state == "hello world", "reserved mask not removed");
    input.batch = 3;
    input.options = 2;
    input.tokens = 42;
    const float logits[] = {0, 0, 0, 0, 0, 0};
    const float acts[] = {0, 0, 0, 0, 0, 0};
    const auto response = j::parse(laya::Response(input, logits, acts, j::parse("{}")));
    const auto& answers = response.at("answers");
    Require(answers.at("c").at("choice").string() == "z", "tie changed option order");
    Require(std::stod(answers.at("s").at("score").text) == 0.5, "score expectation incorrect");
    Require(std::stod(answers.at("n").at("noul").text) == 0.5, "noul probability incorrect");
    Require(std::stod(answers.at("c").at("confidence").text) == 0, "entropy confidence incorrect");
    Require(std::stod(answers.at("s").at("action").at("act_probability").text) == 0.5, "action probability incorrect");
    Require(response.at("usage").at("input_tokens").integer() == 42, "usage incorrect");
    std::cout << "JSON/request/response contracts: PASS\n";
}

void GoldenFrontend(const std::string& directory, const std::string& references) {
    laya::Frontend frontend(directory);
    const auto config = j::parse(laya::ReadFile(std::filesystem::path(directory) / "config.json"));
    const auto cases = j::parse(laya::ReadFile(references));
    Require(cases.kind == j::Value::Kind::Array && !cases.array.empty(), "empty reference suite");
    for (const auto& item : cases.array) {
        const auto input = frontend.Prepare(item.at("request").dump(false));
        const auto& expected = item.at("items").array;
        Require(input.sequences.size() == expected.size(), "question count differs");
        for (size_t q = 0; q < expected.size(); ++q) {
            const auto& ids = expected[q].at("ids").array;
            const auto& markers = expected[q].at("markers").array;
            Require(input.sequences[q].ids.size() == ids.size(), "token count differs");
            Require(input.sequences[q].markers.size() == markers.size(), "marker count differs");
            for (size_t i = 0; i < ids.size(); ++i)
                Require(uint64_t(input.sequences[q].ids[i]) == ids[i].integer(), "token ID differs");
            for (size_t i = 0; i < markers.size(); ++i)
                Require(input.sequences[q].markers[i] == markers[i].integer(), "marker position differs");
            Require(uint64_t(input.types[q]) == expected[q].at("qtype").integer(), "question type differs");
            for (int64_t i = 0; i < input.length; ++i) {
                const bool valid = size_t(i) < ids.size();
                Require(input.attention[q * input.length + i] == (valid ? 1 : 0), "attention padding differs");
                Require(input.ids[q * input.length + i] == (valid ? int64_t(ids[i].integer()) : 0),
                    "token padding differs");
            }
            for (int64_t i = 0; i < input.options; ++i)
                Require(input.mask[q * input.options + i] == (size_t(i) < markers.size()), "option mask differs");
        }
        std::vector<float> logits, acts;
        for (const auto& row : item.at("logits").array)
            for (const auto& value : row.array)
                logits.push_back(std::stof(value.text));
        for (const auto& row : item.at("act_logits").array)
            for (const auto& value : row.array)
                acts.push_back(std::stof(value.text));
        Require(logits.size() == size_t(input.batch * input.options) && acts.size() == size_t(input.batch * 2),
            "invalid reference output shape");
        Compare(j::parse(laya::Response(input, logits.data(), acts.data(), config)), item.at("result"));
    }
    Reject([&]() { frontend.Prepare(std::string(65537, ' ')); });
    std::cout << "Golden frontend: " << cases.array.size()
                << " cases PASS (token IDs/markers exact; decode <= 0.0001)\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 1 && argc != 3)
            throw std::invalid_argument("usage: intent_contract_test [MODEL_DIR REFERENCES_JSON]");
        BasicContracts();
        if (argc == 3)
            GoldenFrontend(argv[1], argv[2]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "contract failure: " << error.what() << '\n';
        return 1;
    }
}
