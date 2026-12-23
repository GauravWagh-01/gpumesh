#include "gpumesh/daemon_control.hpp"

#include <cctype>
#include <exception>
#include <string>
#include <utility>

namespace gpumesh::daemon {

namespace {

class JsonCursor {
public:
    explicit JsonCursor(std::string_view input) noexcept : input_(input) {}

    void skip_ws() noexcept {
        while (pos_ < input_.size()) {
            const unsigned char ch = static_cast<unsigned char>(input_[pos_]);
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    [[nodiscard]] bool at_end() const noexcept { return pos_ >= input_.size(); }

    [[nodiscard]] char peek() const noexcept {
        return at_end() ? '\0' : input_[pos_];
    }

    [[nodiscard]] bool consume(char expected) noexcept {
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    [[nodiscard]] bool parse_string(std::string& out, std::string& err_out) {
        skip_ws();
        if (at_end() || input_[pos_] != '"') {
            err_out = "expected JSON string";
            return false;
        }
        ++pos_;
        std::string result;
        while (pos_ < input_.size()) {
            const char ch = input_[pos_++];
            if (ch == '"') {
                out = std::move(result);
                return true;
            }
            if (static_cast<unsigned char>(ch) < 0x20u) {
                err_out = "unescaped control character in JSON string";
                return false;
            }
            if (ch != '\\') {
                result.push_back(ch);
                continue;
            }
            if (at_end()) {
                err_out = "unterminated escape in JSON string";
                return false;
            }
            const char esc = input_[pos_++];
            switch (esc) {
            case '"':
                result.push_back('"');
                break;
            case '\\':
                result.push_back('\\');
                break;
            case '/':
                result.push_back('/');
                break;
            case 'b':
                result.push_back('\b');
                break;
            case 'f':
                result.push_back('\f');
                break;
            case 'n':
                result.push_back('\n');
                break;
            case 'r':
                result.push_back('\r');
                break;
            case 't':
                result.push_back('\t');
                break;
            case 'u': {
                if (pos_ + 4u > input_.size()) {
                    err_out = "incomplete \\uXXXX escape in JSON string";
                    return false;
                }
                uint32_t cp = 0u;
                for (std::size_t i = 0; i < 4u; ++i) {
                    const char h = input_[pos_++];
                    cp <<= 4u;
                    if (h >= '0' && h <= '9') {
                        cp |= static_cast<uint32_t>(h - '0');
                    } else if (h >= 'a' && h <= 'f') {
                        cp |= static_cast<uint32_t>(h - 'a' + 10);
                    } else if (h >= 'A' && h <= 'F') {
                        cp |= static_cast<uint32_t>(h - 'A' + 10);
                    } else {
                        err_out = "invalid hex digit in \\uXXXX escape";
                        return false;
                    }
                }
                if (cp < 0x80u) {
                    result.push_back(static_cast<char>(cp));
                } else if (cp < 0x800u) {
                    result.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
                    result.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                } else {
                    result.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
                    result.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
                    result.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                }
                break;
            }
            default:
                err_out = "invalid escape sequence in JSON string";
                return false;
            }
        }
        err_out = "unterminated JSON string";
        return false;
    }

    [[nodiscard]] bool skip_value(std::string& err_out, int depth = 0) {
        if (depth > 32) {
            err_out = "JSON nesting depth exceeded";
            return false;
        }
        skip_ws();
        if (at_end()) {
            err_out = "unexpected end of JSON value";
            return false;
        }
        const char ch = peek();
        if (ch == '"') {
            std::string ignored;
            return parse_string(ignored, err_out);
        }
        if (ch == '{') {
            ++pos_;
            if (consume('}')) {
                return true;
            }
            while (true) {
                std::string key;
                if (!parse_string(key, err_out)) {
                    return false;
                }
                if (!consume(':')) {
                    err_out = "expected ':' in nested JSON object";
                    return false;
                }
                if (!skip_value(err_out, depth + 1)) {
                    return false;
                }
                if (consume('}')) {
                    return true;
                }
                if (!consume(',')) {
                    err_out = "expected ',' or '}' in nested JSON object";
                    return false;
                }
            }
        }
        if (ch == '[') {
            ++pos_;
            if (consume(']')) {
                return true;
            }
            while (true) {
                if (!skip_value(err_out, depth + 1)) {
                    return false;
                }
                if (consume(']')) {
                    return true;
                }
                if (!consume(',')) {
                    err_out = "expected ',' or ']' in JSON array";
                    return false;
                }
            }
        }
        if (input_.substr(pos_, 4u) == "true") {
            pos_ += 4u;
            return true;
        }
        if (input_.substr(pos_, 5u) == "false") {
            pos_ += 5u;
            return true;
        }
        if (input_.substr(pos_, 4u) == "null") {
            pos_ += 4u;
            return true;
        }
        if (ch == '-' || std::isdigit(static_cast<unsigned char>(ch))) {
            if (input_[pos_] == '-') {
                ++pos_;
            }
            if (at_end() || !std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
                err_out = "invalid JSON number";
                return false;
            }
            while (pos_ < input_.size()) {
                const char nc = input_[pos_];
                if (std::isdigit(static_cast<unsigned char>(nc)) || nc == '.' ||
                    nc == 'e' || nc == 'E' || nc == '+' || nc == '-') {
                    ++pos_;
                } else {
                    break;
                }
            }
            return true;
        }
        err_out = "unexpected token in JSON value";
        return false;
    }

private:
    std::string_view input_;
    std::size_t pos_ = 0u;
};

} // namespace

bool parse_join_json(
    std::string_view json,
    JoinConfig& out,
    std::string& err_out) {
    err_out.clear();
    JsonCursor cursor(json);
    if (!cursor.consume('{')) {
        err_out = "expected '{' at start of join JSON";
        return false;
    }

    JoinConfig parsed{};
    bool has_coordinator = false;
    bool has_token = false;
    bool has_ca_fp = false;

    if (!cursor.consume('}')) {
        while (true) {
            std::string key;
            if (!cursor.parse_string(key, err_out)) {
                return false;
            }
            if (!cursor.consume(':')) {
                err_out = "expected ':' after JSON key '" + key + "'";
                return false;
            }

            if (key == "coordinatorAddress") {
                if (!cursor.parse_string(parsed.coordinator_address, err_out)) {
                    err_out = "field 'coordinatorAddress' must be a string: " + err_out;
                    return false;
                }
                has_coordinator = true;
            } else if (key == "token") {
                if (!cursor.parse_string(parsed.token, err_out)) {
                    err_out = "field 'token' must be a string: " + err_out;
                    return false;
                }
                has_token = true;
            } else if (key == "caFingerprintSha256") {
                if (!cursor.parse_string(parsed.ca_fingerprint_sha256, err_out)) {
                    err_out = "field 'caFingerprintSha256' must be a string: " + err_out;
                    return false;
                }
                has_ca_fp = true;
            } else {
                if (!cursor.skip_value(err_out)) {
                    return false;
                }
            }

            if (cursor.consume('}')) {
                break;
            }
            if (!cursor.consume(',')) {
                err_out = "expected ',' or '}' in join JSON";
                return false;
            }
        }
    }

    cursor.skip_ws();
    if (!cursor.at_end()) {
        err_out = "trailing data after join JSON object";
        return false;
    }

    if (!has_coordinator || parsed.coordinator_address.empty()) {
        err_out = "missing or empty 'coordinatorAddress' in join JSON";
        return false;
    }
    if (!has_token || parsed.token.empty()) {
        err_out = "missing or empty 'token' in join JSON";
        return false;
    }
    if (!has_ca_fp || parsed.ca_fingerprint_sha256.empty()) {
        err_out = "missing or empty 'caFingerprintSha256' in join JSON";
        return false;
    }

    out = std::move(parsed);
    return true;
}

bool prepare_enrollment(
    const JoinConfig& join,
    std::string_view node_name,
    std::string_view cluster_id,
    std::string_view node_id,
    NodeCsrBundle& out_csr,
    std::string& err_out) {
    err_out.clear();
    if (join.coordinator_address.empty()) {
        err_out = "join coordinator_address must not be empty";
        return false;
    }
    if (join.token.empty()) {
        err_out = "join token must not be empty";
        return false;
    }
    if (join.ca_fingerprint_sha256.empty()) {
        err_out = "join ca_fingerprint_sha256 must not be empty";
        return false;
    }
    if (node_name.empty()) {
        err_out = "node_name must not be empty";
        return false;
    }

    std::string spiffe_or_cn;
    if (!cluster_id.empty() && !node_id.empty()) {
        spiffe_or_cn.reserve(16u + cluster_id.size() + 6u + node_id.size());
        spiffe_or_cn.append("spiffe://gpumesh/");
        spiffe_or_cn.append(cluster_id);
        spiffe_or_cn.append("/node/");
        spiffe_or_cn.append(node_id);
    } else {
        spiffe_or_cn = std::string(node_name);
    }

    try {
        out_csr = generate_ecdsa_p256_csr(node_name, spiffe_or_cn);
        return true;
    } catch (const std::exception& ex) {
        err_out = ex.what();
        return false;
    }
}

GenerationFencedControlState::GenerationFencedControlState(std::size_t max_seen_command_ids)
    : max_seen_command_ids_(max_seen_command_ids == 0u ? 1u : max_seen_command_ids) {}

bool GenerationFencedControlState::set_active_pipeline(
    std::string_view pipeline_id,
    uint64_t generation) {
    if (pipeline_id.empty()) {
        return false;
    }
    if (has_active_pipeline_ && pipeline_id == active_pipeline_id_) {
        if (generation <= active_generation_) {
            return false;
        }
        active_generation_ = generation;
        return true;
    }
    has_active_pipeline_ = true;
    active_pipeline_id_.assign(pipeline_id);
    active_generation_ = generation;
    return true;
}

bool GenerationFencedControlState::accept_command(
    std::string_view command_id,
    std::string_view pipeline_id,
    uint64_t generation,
    bool& out_duplicate) {
    out_duplicate = false;
    if (!has_active_pipeline_ || pipeline_id != active_pipeline_id_ ||
        generation != active_generation_) {
        ++stale_generation_drops_;
        return false;
    }
    if (command_id.empty()) {
        return false;
    }

    const std::string cmd_key(command_id);
    if (seen_command_ids_.find(cmd_key) != seen_command_ids_.end()) {
        out_duplicate = true;
        return true;
    }

    if (seen_command_order_.size() >= max_seen_command_ids_) {
        seen_command_ids_.erase(seen_command_order_.front());
        seen_command_order_.pop_front();
    }
    seen_command_ids_.insert(cmd_key);
    seen_command_order_.push_back(cmd_key);
    return true;
}

} // namespace gpumesh::daemon
