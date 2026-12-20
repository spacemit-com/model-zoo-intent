// Copyright (c) 2025 SpacemiT
// SPDX-License-Identifier: MIT
// Adapted from SpacemiT's Laya sample for the SpacemiT EP; see NOTICE.

#ifndef METASPACE_BPE_H
#define METASPACE_BPE_H
#include <algorithm>
#include <array>
#include <cstring>
#include <queue>

#include "ordered_json.h"

namespace laya {
class MetaspaceBpe {
    struct Character {
        uint32_t codepoint, token;
    };
    struct Merge {
        uint32_t left, right, rank, result;
    };
    struct Added {
        std::string text;
        uint32_t id;
        bool lstrip, rstrip;
    };
    const Character* characters_ = nullptr;
    size_t character_count_ = 0;
    const Merge* merges_ = nullptr;
    size_t merge_count_ = 0;
    std::array<uint32_t, 256> bytes_{};
    std::vector<Added> added_;
    const Merge* merge(uint32_t left, uint32_t right) const {
        const uint64_t key = (uint64_t(left) << 32) | right;
        const auto* end = merges_ + merge_count_;
        const auto* value = std::lower_bound(
            merges_, end, key, [](const Merge& m, uint64_t k) { return ((uint64_t(m.left) << 32) | m.right) < k; });
        return value != end && value->left == left && value->right == right ? value : nullptr;
    }
    void word(std::string_view text, std::vector<int32_t>& output) const {
        struct Node {
            uint32_t token;
            int previous, next;
            unsigned generation = 0;
            bool alive = true;
        };
        struct Pair {
            uint32_t rank, result;
            int left, right;
            unsigned a, b;
            bool operator<(const Pair& other) const {
                return rank != other.rank ? rank > other.rank : left > other.left;
            }
        };
        std::vector<Node> nodes;
        auto append = [&](uint32_t token) {
            int n = int(nodes.size());
            nodes.push_back({token, n - 1, n + 1});
        };
        for (size_t pos = 0; pos < text.size();) {
            size_t begin = pos;
            uint32_t cp = json::codepoint(text, pos);
            auto* end = characters_ + character_count_;
            auto* found =
                std::lower_bound(characters_, end, cp, [](const Character& a, uint32_t b) { return a.codepoint < b; });
            if (found != end && found->codepoint == cp)
                append(found->token);
            else
                for (size_t i = begin; i < pos; ++i)
                    append(bytes_[uint8_t(text[i])]);
        }
        if (nodes.empty())
            return;
        nodes.back().next = -1;
        std::priority_queue<Pair> queue;
        auto enqueue = [&](int left) {
            if (left < 0 || !nodes[left].alive || nodes[left].next < 0)
                return;
            const int right = nodes[left].next;
            if (const auto* m = merge(nodes[left].token, nodes[right].token))
                queue.push({m->rank, m->result, left, right, nodes[left].generation, nodes[right].generation});
        };
        for (size_t i = 0; i + 1 < nodes.size(); ++i)
            enqueue(int(i));
        while (!queue.empty()) {
            const auto pair = queue.top();
            queue.pop();
            auto& a = nodes[pair.left];
            auto& b = nodes[pair.right];
            if (!a.alive || !b.alive || a.next != pair.right || a.generation != pair.a || b.generation != pair.b)
                continue;
            a.token = pair.result;
            ++a.generation;
            a.next = b.next;
            b.alive = false;
            if (b.next >= 0)
                nodes[b.next].previous = pair.left;
            enqueue(a.previous);
            enqueue(pair.left);
        }
        for (int pos = 0; pos >= 0; pos = nodes[pos].next)
            output.push_back(int32_t(nodes[pos].token));
    }
    void plain(std::string_view text, std::vector<int32_t>& output) const {
        if (text.empty())
            return;
        std::string normalized;
        for (char c : text) {
            if (c == ' ')
                normalized += "▁";
            else
                normalized += c;
        }
        if (normalized.compare(0, 3, "▁"))
            normalized.insert(0, "▁");
        size_t begin = 0;
        for (;;) {
            const auto next = normalized.find("▁", begin + 3);
            word(std::string_view(normalized).substr(begin, next == std::string::npos ? next : next - begin), output);
            if (next == std::string::npos)
                break;
            begin = next;
        }
    }

public:
    MetaspaceBpe(const json::Value& metadata, const uint8_t* chars, size_t char_bytes, const uint8_t* merges,
        size_t merge_bytes) {
        json::check(
            char_bytes % sizeof(Character) == 0 && merge_bytes % sizeof(Merge) == 0 && char_bytes && merge_bytes,
            "invalid BPE table extent");
        characters_ = reinterpret_cast<const Character*>(chars);
        character_count_ = char_bytes / sizeof(Character);
        merges_ = reinterpret_cast<const Merge*>(merges);
        merge_count_ = merge_bytes / sizeof(Merge);
        json::check(
            character_count_ == metadata.at("chars").integer() && merge_count_ == metadata.at("merges").integer(),
            "BPE cardinality differs");
        for (size_t i = 0; i < character_count_; ++i)
            json::check(
                characters_[i].token < 256000 && (!i || characters_[i - 1].codepoint < characters_[i].codepoint),
                "invalid BPE character table");
        uint64_t previous = 0;
        for (size_t i = 0; i < merge_count_; ++i) {
            const auto& m = merges_[i];
            uint64_t key = (uint64_t(m.left) << 32) | m.right;
            json::check(m.left < 256000 && m.right < 256000 && m.result < 256000 && m.rank < merge_count_ &&
                    (!i || previous < key),
                "invalid BPE merge table");
            previous = key;
        }
        const auto& byte_ids = metadata.at("byte_ids").array;
        json::check(byte_ids.size() == 256, "invalid BPE byte fallback");
        for (size_t i = 0; i < 256; ++i) {
            auto id = byte_ids[i].integer();
            json::check(id < 256000, "invalid byte token");
            bytes_[i] = uint32_t(id);
        }
        for (const auto& item : metadata.at("added_tokens").array) {
            const auto id = item.at("id").integer();
            const auto& text = item.at("content").string();
            json::check(
                id < 256000 && !text.empty() && !item.at("single_word").boolean() && !item.at("normalized").boolean(),
                "unsupported added token profile");
            added_.push_back({text, uint32_t(id), item.at("lstrip").boolean(), item.at("rstrip").boolean()});
        }
    }
    std::vector<int32_t> encode(std::string_view input) const {
        json::check(input.size() <= 262144, "tokenizer input exceeds bounded profile");
        std::vector<int32_t> output;
        size_t begin = 0;
        while (begin < input.size()) {
            size_t position = input.size();
            const Added* selected = nullptr;
            for (const auto& candidate : added_) {
                const auto at = input.find(candidate.text, begin);
                if (at < position || (at == position && selected && candidate.text.size() > selected->text.size())) {
                    position = at;
                    selected = &candidate;
                }
            }
            if (!selected) {
                plain(input.substr(begin), output);
                break;
            }
            size_t end = position;
            if (selected->lstrip)
                while (end > begin &&
                    (input[end - 1] == ' ' || input[end - 1] == '\n' || input[end - 1] == '\r' ||
                        input[end - 1] == '\t'))
                    --end;
            plain(input.substr(begin, end - begin), output);
            output.push_back(int32_t(selected->id));
            begin = position + selected->text.size();
            if (selected->rstrip)
                while (begin < input.size() &&
                    (input[begin] == ' ' || input[begin] == '\n' || input[begin] == '\r' || input[begin] == '\t'))
                    ++begin;
        }
        return output;
    }
};
}  // namespace laya

#endif  // METASPACE_BPE_H
