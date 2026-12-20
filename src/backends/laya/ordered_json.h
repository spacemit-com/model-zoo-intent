// Copyright (c) 2025 SpacemiT
// SPDX-License-Identifier: MIT
// Adapted from SpacemiT's Laya sample for the SpacemiT EP; see NOTICE.

#ifndef ORDERED_JSON_H
#define ORDERED_JSON_H
// Small bounded JSON value used by the request frontend and
// host tests. Object order is significant for Laya option indices. There is no
// dependency on a language interpreter or inference engine.
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace laya::json {
inline void check(bool ok, const char* what) {
    if (!ok)
        throw std::invalid_argument(what);
}
inline void utf8(std::string& out, uint32_t c) {
    check(c <= 0x10ffff && !(c >= 0xd800 && c <= 0xdfff), "invalid Unicode scalar");
    if (c < 0x80)
        out += char(c);
    else if (c < 0x800) {
        out += char(0xc0 | (c >> 6));
        out += char(0x80 | (c & 63));
    } else if (c < 0x10000) {
        out += char(0xe0 | (c >> 12));
        out += char(0x80 | ((c >> 6) & 63));
        out += char(0x80 | (c & 63));
    } else {
        out += char(0xf0 | (c >> 18));
        out += char(0x80 | ((c >> 12) & 63));
        out += char(0x80 | ((c >> 6) & 63));
        out += char(0x80 | (c & 63));
    }
}
inline uint32_t codepoint(std::string_view s, size_t& i) {
    check(i < s.size(), "truncated UTF-8");
    const uint8_t first = uint8_t(s[i++]);
    if (first < 128)
        return first;
    int n = first >= 0xf0 ? 3 : first >= 0xe0 ? 2 : first >= 0xc2 ? 1 : 0;
    check(n && first <= 0xf4 && i + size_t(n) <= s.size(), "invalid UTF-8 leader");
    uint32_t c = first & ((1U << (6 - n)) - 1);
    for (int j = 0; j < n; ++j) {
        uint8_t b = uint8_t(s[i++]);
        check((b & 0xc0) == 0x80, "invalid UTF-8 continuation");
        c = (c << 6) | (b & 63);
    }
    check(c >= (n == 1          ? 0x80U
                        : n == 2 ? 0x800U
                                : 0x10000U) &&
            c <= 0x10ffff && !(c >= 0xd800 && c <= 0xdfff),
        "invalid UTF-8 scalar");
    return c;
}
inline std::string quoted(std::string_view text) {
    std::string out = "\"";
    constexpr char hex[] = "0123456789abcdef";
    for (uint8_t c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += char(c);
        } else if (c == '\n')
            out += "\\n";
        else if (c == '\r')
            out += "\\r";
        else if (c == '\t')
            out += "\\t";
        else if (c == '\b')
            out += "\\b";
        else if (c == '\f')
            out += "\\f";
        else if (c < 32) {
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else
            out += char(c);
    }
    return out + '"';
}
inline std::string python_float(double value) {
    check(std::isfinite(value), "nonfinite JSON number");
    char buffer[64];
    const auto converted = std::to_chars(buffer, buffer + sizeof(buffer), value);
    check(converted.ec == std::errc(), "JSON number formatting failed");
    std::string s(buffer, converted.ptr), sign;
    if (s[0] == '-') {
        sign = "-";
        s.erase(0, 1);
    }
    int exponent = 0;
    auto e = s.find_first_of("eE");
    if (e != std::string::npos) {
        exponent = std::stoi(s.substr(e + 1));
        s.resize(e);
    }
    auto dot = s.find('.');
    int decimal = int(dot == std::string::npos ? s.size() : dot) + exponent;
    if (dot != std::string::npos)
        s.erase(dot, 1);
    while (s.size() > 1 && s[0] == '0') {
        s.erase(0, 1);
        --decimal;
    }
    while (s.size() > 1 && s.back() == '0')
        s.pop_back();
    exponent = decimal - 1;
    if (s == "0")
        return sign + "0.0";
    if (exponent >= -4 && exponent < 16) {
        if (decimal <= 0)
            return sign + "0." + std::string(size_t(-decimal), '0') + s;
        if (size_t(decimal) >= s.size())
            return sign + s + std::string(size_t(decimal) - s.size(), '0') + ".0";
        s.insert(size_t(decimal), ".");
        return sign + s;
    }
    if (s.size() > 1)
        s.insert(1, ".");
    const int magnitude = std::abs(exponent);
    return sign + s + (exponent < 0 ? "e-" : "e+") + (magnitude < 10 ? "0" : "") + std::to_string(magnitude);
}
struct Value {
    enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
    std::string text;
    std::vector<Value> array;
    std::vector<std::pair<std::string, Value>> object;
    const Value* find(std::string_view name) const {
        for (const auto& item : object)
            if (item.first == name)
                return &item.second;
        return nullptr;
    }
    const Value& at(std::string_view name) const {
        const auto* value = find(name);
        check(value, "missing JSON field");
        return *value;
    }
    const std::string& string() const {
        check(kind == Kind::String, "expected JSON string");
        return text;
    }
    uint64_t integer() const {
        check(kind == Kind::Number && text.find_first_not_of("0123456789") == std::string::npos,
            "expected unsigned JSON integer");
        uint64_t result = 0;
        auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
        check(parsed.ec == std::errc() && parsed.ptr == text.data() + text.size(), "JSON integer overflow");
        return result;
    }
    bool boolean() const {
        check(kind == Kind::Bool, "expected JSON boolean");
        return text == "true";
    }
    std::string dump(bool spaces = true) const {
        if (kind == Kind::Null)
            return "null";
        if (kind == Kind::String)
            return laya::json::quoted(text);
        if (kind == Kind::Bool || kind == Kind::Number)
            return text;
        std::string result = kind == Kind::Array ? "[" : "{";
        const char* comma = spaces ? ", " : ",";
        if (kind == Kind::Array)
            for (size_t i = 0; i < array.size(); ++i) {
                if (i)
                    result += comma;
                result += array[i].dump(spaces);
            }
        else
            for (size_t i = 0; i < object.size(); ++i) {
                if (i)
                    result += comma;
                result += laya::json::quoted(object[i].first) + (spaces ? ": " : ":") + object[i].second.dump(spaces);
            }
        return result + (kind == Kind::Array ? ']' : '}');
    }
};
class Parser {
    std::string_view input_;
    size_t pos_ = 0;
    size_t nodes_ = 0;
    void space() {
        while (pos_ < input_.size() &&
            (input_[pos_] == ' ' || input_[pos_] == '\t' || input_[pos_] == '\r' || input_[pos_] == '\n'))
            ++pos_;
    }
    bool take(char c) {
        space();
        if (pos_ < input_.size() && input_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }
    uint32_t hex4() {
        check(input_.size() - pos_ >= 4, "truncated Unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = input_[pos_++];
            int d = -1;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            check(d >= 0, "invalid Unicode escape");
            v = (v << 4) | uint32_t(d);
        }
        return v;
    }
    std::string string() {
        check(take('"'), "expected JSON string");
        std::string out;
        while (pos_ < input_.size()) {
            char c = input_[pos_++];
            if (c == '"')
                return out;
            check(uint8_t(c) >= 32, "unescaped JSON control character");
            if (c != '\\') {
                if (uint8_t(c) < 128)
                    out += c;
                else {
                    --pos_;
                    size_t begin = pos_;
                    codepoint(input_, pos_);
                    out.append(input_.substr(begin, pos_ - begin));
                }
                continue;
            }
            check(pos_ < input_.size(), "truncated JSON escape");
            c = input_[pos_++];
            if (c == '"' || c == '\\' || c == '/')
                out += c;
            else if (c == 'b')
                out += '\b';
            else if (c == 'f')
                out += '\f';
            else if (c == 'n')
                out += '\n';
            else if (c == 'r')
                out += '\r';
            else if (c == 't')
                out += '\t';
            else {
                check(c == 'u', "unknown JSON escape");
                uint32_t v = hex4();
                if (v >= 0xd800 && v <= 0xdbff) {
                    check(input_.substr(pos_, 2) == "\\u", "missing low surrogate");
                    pos_ += 2;
                    uint32_t low = hex4();
                    check(low >= 0xdc00 && low <= 0xdfff, "invalid low surrogate");
                    v = 0x10000 + ((v - 0xd800) << 10) + low - 0xdc00;
                }
                utf8(out, v);
            }
        }
        throw std::invalid_argument("unterminated JSON string");
    }
    Value value(unsigned depth) {
        check(depth <= 48 && ++nodes_ <= 100000, "JSON nesting or node bound exceeded");
        space();
        check(pos_ < input_.size(), "truncated JSON value");
        Value v;
        if (input_[pos_] == '"') {
            v.kind = Value::Kind::String;
            v.text = string();
            return v;
        }
        if (take('{')) {
            v.kind = Value::Kind::Object;
            if (!take('}'))
                do {
                    auto key = string();
                    check(!v.find(key), "duplicate JSON key");
                    check(take(':'), "missing JSON colon");
                    v.object.emplace_back(std::move(key), value(depth + 1));
                    if (take('}'))
                        return v;
                    check(take(','), "missing JSON comma");
                } while (true);
            return v;
        }
        if (take('[')) {
            v.kind = Value::Kind::Array;
            if (!take(']'))
                do {
                    v.array.push_back(value(depth + 1));
                    if (take(']'))
                        return v;
                    check(take(','), "missing JSON comma");
                } while (true);
            return v;
        }
        for (const char* literal : {"null", "true", "false"}) {
            const std::string_view text(literal);
            if (input_.substr(pos_, text.size()) == text) {
                pos_ += text.size();
                if (text != "null") {
                    v.kind = Value::Kind::Bool;
                    v.text = text;
                }
                return v;
            }
        }
        const size_t begin = pos_;
        if (input_[pos_] == '-')
            ++pos_;
        check(pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9', "invalid JSON number");
        if (input_[pos_] == '0')
            ++pos_;
        else
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9')
                ++pos_;
        bool real = false;
        if (pos_ < input_.size() && input_[pos_] == '.') {
            real = true;
            ++pos_;
            const size_t digit = pos_;
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9')
                ++pos_;
            check(pos_ > digit, "empty JSON fraction");
        }
        if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
            real = true;
            ++pos_;
            if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-'))
                ++pos_;
            const size_t digit = pos_;
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9')
                ++pos_;
            check(pos_ > digit, "empty JSON exponent");
        }
        v.kind = Value::Kind::Number;
        v.text = input_.substr(begin, pos_ - begin);
        if (real)
            v.text = python_float(std::strtod(v.text.c_str(), nullptr));
        else if (v.text == "-0")
            v.text = "0";
        return v;
    }

public:
    explicit Parser(std::string_view input) : input_(input) {}
    Value parse() {
        auto result = value(0);
        space();
        check(pos_ == input_.size(), "trailing JSON bytes");
        return result;
    }
};
inline Value parse(std::string_view text) { return Parser(text).parse(); }
}  // namespace laya::json

#endif  // ORDERED_JSON_H
