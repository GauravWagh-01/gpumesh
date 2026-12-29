#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

static_assert(sizeof(llama_token) == sizeof(int32_t),
              "GPUmesh requires 32-bit signed llama_token parity (ADR-021)");

namespace {

void noop_llama_log(enum ggml_log_level /*level*/, const char* /*text*/, void* /*user_data*/) {
}

// ---------------------------------------------------------------------------
// Minimal RFC 8259 JSON parser and serializer (zero external dependencies)
// ---------------------------------------------------------------------------

struct JsonValue;
using JsonObject = std::unordered_map<std::string, JsonValue>;
using JsonArray = std::vector<JsonValue>;

struct JsonValue {
    using Storage = std::variant<std::nullptr_t, bool, int64_t, double, std::string, JsonArray, JsonObject>;
    Storage data{nullptr};

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_int() const { return std::holds_alternative<int64_t>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<JsonArray>(data); }
    bool is_object() const { return std::holds_alternative<JsonObject>(data); }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : input_(input) {}

    JsonValue parse() {
        skip_ws();
        JsonValue val = parse_value(0);
        skip_ws();
        if (pos_ != input_.size()) {
            throw std::runtime_error("unexpected trailing characters in JSON");
        }
        return val;
    }

private:
    static constexpr int kMaxDepth = 64;
    std::string_view input_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < input_.size()) {
            char c = input_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool peek(char expected) const {
        return pos_ < input_.size() && input_[pos_] == expected;
    }

    void expect(char expected) {
        if (!peek(expected)) {
            throw std::runtime_error(std::string("expected '") + expected + "' in JSON");
        }
        ++pos_;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            throw std::runtime_error("unicode codepoint out of range");
        }
    }

    uint16_t parse_hex4() {
        if (pos_ + 4 > input_.size()) {
            throw std::runtime_error("truncated \\u escape in JSON string");
        }
        uint16_t value = 0;
        for (int i = 0; i < 4; ++i) {
            char c = input_[pos_++];
            value = static_cast<uint16_t>(value << 4);
            if (c >= '0' && c <= '9') {
                value = static_cast<uint16_t>(value | (c - '0'));
            } else if (c >= 'a' && c <= 'f') {
                value = static_cast<uint16_t>(value | (10 + c - 'a'));
            } else if (c >= 'A' && c <= 'F') {
                value = static_cast<uint16_t>(value | (10 + c - 'A'));
            } else {
                throw std::runtime_error("invalid hex digit in \\u escape");
            }
        }
        return value;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < input_.size()) {
            unsigned char uc = static_cast<unsigned char>(input_[pos_++]);
            char c = static_cast<char>(uc);
            if (c == '"') {
                return out;
            }
            if (uc < 0x20u) {
                throw std::runtime_error("unescaped control character in JSON string");
            }
            if (c == '\\') {
                if (pos_ >= input_.size()) {
                    throw std::runtime_error("unterminated escape sequence");
                }
                char esc = input_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint16_t hi = parse_hex4();
                        if (hi >= 0xD800u && hi <= 0xDBFFu) {
                            if (pos_ + 2 <= input_.size() && input_[pos_] == '\\' && input_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint16_t lo = parse_hex4();
                                if (lo < 0xDC00u || lo > 0xDFFFu) {
                                    throw std::runtime_error("invalid low surrogate in JSON string");
                                }
                                uint32_t cp = 0x10000u + (((static_cast<uint32_t>(hi) - 0xD800u) << 10) |
                                                          (static_cast<uint32_t>(lo) - 0xDC00u));
                                append_utf8(out, cp);
                            } else {
                                throw std::runtime_error("unpaired high surrogate in JSON string");
                            }
                        } else {
                            append_utf8(out, hi);
                        }
                        break;
                    }
                    default:
                        throw std::runtime_error("invalid escape sequence in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated JSON string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        if (peek('-')) {
            ++pos_;
        }
        if (pos_ >= input_.size()) {
            throw std::runtime_error("invalid number in JSON");
        }
        if (peek('0')) {
            ++pos_;
        } else if (std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
            while (pos_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
                ++pos_;
            }
        } else {
            throw std::runtime_error("invalid number in JSON");
        }

        bool is_float = false;
        if (pos_ < input_.size() && peek('.')) {
            is_float = true;
            ++pos_;
            if (pos_ >= input_.size() || !std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
                throw std::runtime_error("invalid fractional number in JSON");
            }
            while (pos_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < input_.size() && (peek('e') || peek('E'))) {
            is_float = true;
            ++pos_;
            if (pos_ < input_.size() && (peek('+') || peek('-'))) {
                ++pos_;
            }
            if (pos_ >= input_.size() || !std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
                throw std::runtime_error("invalid exponent in JSON number");
            }
            while (pos_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
                ++pos_;
            }
        }

        std::string token(input_.substr(start, pos_ - start));
        if (!is_float) {
            try {
                size_t idx = 0;
                long long parsed = std::stoll(token, &idx, 10);
                if (idx == token.size()) {
                    return JsonValue{static_cast<int64_t>(parsed)};
                }
            } catch (const std::exception&) {
                throw std::runtime_error("integer out of range in JSON");
            }
        }
        try {
            size_t idx = 0;
            double parsed = std::stod(token, &idx);
            if (idx == token.size()) {
                return JsonValue{parsed};
            }
        } catch (const std::exception&) {
        }
        throw std::runtime_error("invalid number in JSON");
    }

    JsonValue parse_value(int depth) {
        if (depth > kMaxDepth) {
            throw std::runtime_error("JSON nesting exceeds maximum depth");
        }
        skip_ws();
        if (pos_ >= input_.size()) {
            throw std::runtime_error("unexpected end of JSON input");
        }
        char c = input_[pos_];
        if (c == '{') {
            ++pos_;
            JsonObject obj;
            skip_ws();
            if (peek('}')) {
                ++pos_;
                return JsonValue{std::move(obj)};
            }
            while (true) {
                skip_ws();
                if (!peek('"')) {
                    throw std::runtime_error("expected string key in JSON object");
                }
                std::string key = parse_string();
                skip_ws();
                expect(':');
                JsonValue val = parse_value(depth + 1);
                obj.insert_or_assign(std::move(key), std::move(val));
                skip_ws();
                if (peek('}')) {
                    ++pos_;
                    return JsonValue{std::move(obj)};
                }
                expect(',');
            }
        }
        if (c == '[') {
            ++pos_;
            JsonArray arr;
            skip_ws();
            if (peek(']')) {
                ++pos_;
                return JsonValue{std::move(arr)};
            }
            while (true) {
                arr.push_back(parse_value(depth + 1));
                skip_ws();
                if (peek(']')) {
                    ++pos_;
                    return JsonValue{std::move(arr)};
                }
                expect(',');
            }
        }
        if (c == '"') {
            return JsonValue{parse_string()};
        }
        if (input_.substr(pos_).starts_with("true")) {
            pos_ += 4;
            return JsonValue{true};
        }
        if (input_.substr(pos_).starts_with("false")) {
            pos_ += 5;
            return JsonValue{false};
        }
        if (input_.substr(pos_).starts_with("null")) {
            pos_ += 4;
            return JsonValue{nullptr};
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        throw std::runtime_error("unexpected character in JSON");
    }
};

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8);
    out.push_back('"');
    for (unsigned char uc : text) {
        switch (uc) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (uc < 0x20u) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(uc >> 4) & 0x0Fu]);
                    out.push_back(kHex[uc & 0x0Fu]);
                } else {
                    out.push_back(static_cast<char>(uc));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string make_error_json(std::string_view msg) {
    return std::string("{\"ok\":false,\"error\":") + json_escape(msg) + "}";
}

std::string make_tokens_json(const std::vector<llama_token>& tokens) {
    std::ostringstream oss;
    oss << "{\"ok\":true,\"tokens\":[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) {
            oss << ',';
        }
        oss << static_cast<int32_t>(tokens[i]);
    }
    oss << "]}";
    return oss.str();
}

std::string make_text_json(std::string_view text) {
    return std::string("{\"ok\":true,\"text\":") + json_escape(text) + "}";
}

std::string handle_request(const llama_model* model, const llama_vocab* vocab, std::string_view line) {
    JsonValue root;
    try {
        root = JsonParser(line).parse();
    } catch (const std::exception& ex) {
        return make_error_json(ex.what());
    }

    if (!root.is_object()) {
        return make_error_json("request must be a JSON object");
    }
    const auto& obj = std::get<JsonObject>(root.data);
    auto op_it = obj.find("op");
    if (op_it == obj.end() || !op_it->second.is_string()) {
        return make_error_json("missing string field 'op'");
    }
    const std::string& op = std::get<std::string>(op_it->second.data);

    if (op == "ping") {
        return "{\"ok\":true}";
    }

    if (op == "tokenize") {
        auto text_it = obj.find("text");
        if (text_it == obj.end() || !text_it->second.is_string()) {
            return make_error_json("missing string field 'text'");
        }
        const std::string& text = std::get<std::string>(text_it->second.data);

        bool add_special = true;
        auto special_it = obj.find("add_special");
        if (special_it != obj.end() && !special_it->second.is_null()) {
            if (!special_it->second.is_bool()) {
                return make_error_json("field 'add_special' must be a boolean");
            }
            add_special = std::get<bool>(special_it->second.data);
        }

        bool parse_special = false;
        auto parse_special_it = obj.find("parse_special");
        if (parse_special_it != obj.end() && !parse_special_it->second.is_null()) {
            if (!parse_special_it->second.is_bool()) {
                return make_error_json("field 'parse_special' must be a boolean");
            }
            parse_special = std::get<bool>(parse_special_it->second.data);
        }

        if (text.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            return make_error_json("input text exceeds int32 length limit");
        }

        int32_t cap = std::max<int32_t>(static_cast<int32_t>(text.size()) + 16, 64);
        std::vector<llama_token> tokens(static_cast<size_t>(cap));
        int32_t n = llama_tokenize(
            vocab,
            text.data(),
            static_cast<int32_t>(text.size()),
            tokens.data(),
            cap,
            add_special,
            parse_special);

        if (n == std::numeric_limits<int32_t>::min()) {
            return make_error_json("tokenization output exceeds int32 limit");
        }
        if (n < 0) {
            cap = -n;
            tokens.resize(static_cast<size_t>(cap));
            n = llama_tokenize(
                vocab,
                text.data(),
                static_cast<int32_t>(text.size()),
                tokens.data(),
                cap,
                add_special,
                parse_special);
            if (n < 0) {
                return make_error_json("llama_tokenize failed after buffer resize");
            }
        }
        tokens.resize(static_cast<size_t>(n));
        return make_tokens_json(tokens);
    }

    if (op == "chat") {
        auto text_it = obj.find("text");
        if (text_it == obj.end() || !text_it->second.is_string()) {
            return make_error_json("missing string field 'text'");
        }
        const std::string& text = std::get<std::string>(text_it->second.data);
        if (text.find('\0') != std::string::npos) {
            return make_error_json("field 'text' must not contain null bytes");
        }

        std::string system_prompt;
        auto sys_it = obj.find("system");
        if (sys_it != obj.end() && !sys_it->second.is_null()) {
            if (!sys_it->second.is_string()) {
                return make_error_json("field 'system' must be a string");
            }
            system_prompt = std::get<std::string>(sys_it->second.data);
            if (system_prompt.find('\0') != std::string::npos) {
                return make_error_json("field 'system' must not contain null bytes");
            }
        }

        const char* tmpl = llama_model_chat_template(model, nullptr);
        if (tmpl == nullptr) {
            return make_error_json("model does not define a chat template");
        }

        // Own copied role/content strings so pointers remain valid for llama_chat_apply_template.
        std::vector<std::pair<std::string, std::string>> owned_msgs;
        auto msgs_it = obj.find("messages");
        if (msgs_it != obj.end() && !msgs_it->second.is_null()) {
            if (!msgs_it->second.is_array()) {
                return make_error_json("field 'messages' must be an array");
            }
            const auto& arr = std::get<JsonArray>(msgs_it->second.data);
            owned_msgs.reserve(arr.size() + 1);
            for (const auto& elem : arr) {
                if (!elem.is_object()) {
                    return make_error_json("each entry in 'messages' must be an object");
                }
                const auto& mobj = std::get<JsonObject>(elem.data);
                auto role_it = mobj.find("role");
                auto content_it = mobj.find("content");
                if (role_it == mobj.end() || !role_it->second.is_string() ||
                    content_it == mobj.end() || !content_it->second.is_string()) {
                    return make_error_json("each message must have string 'role' and 'content'");
                }
                const std::string& role = std::get<std::string>(role_it->second.data);
                const std::string& content = std::get<std::string>(content_it->second.data);
                if (role.find('\0') != std::string::npos || content.find('\0') != std::string::npos) {
                    return make_error_json("message fields must not contain null bytes");
                }
                if (!role.empty() && !content.empty()) {
                    owned_msgs.emplace_back(role, content);
                }
            }
        }

        std::vector<llama_chat_message> msgs;
        const bool first_is_system = !owned_msgs.empty() && owned_msgs.front().first == "system";
        msgs.reserve(owned_msgs.size() + 2);
        if (!system_prompt.empty() && !first_is_system) {
            msgs.push_back(llama_chat_message{"system", system_prompt.c_str()});
        }
        if (!owned_msgs.empty()) {
            for (const auto& entry : owned_msgs) {
                msgs.push_back(llama_chat_message{entry.first.c_str(), entry.second.c_str()});
            }
        } else {
            msgs.push_back(llama_chat_message{"user", text.c_str()});
        }

        int32_t needed = llama_chat_apply_template(
            tmpl, msgs.data(), msgs.size(), true, nullptr, 0);
        if (needed < 0) {
            return make_error_json("llama_chat_apply_template failed");
        }
        if (needed == 0) {
            return make_text_json("");
        }
        std::string formatted(static_cast<size_t>(needed), '\0');
        int32_t written = llama_chat_apply_template(
            tmpl, msgs.data(), msgs.size(), true, formatted.data(), needed);
        if (written < 0) {
            return make_error_json("llama_chat_apply_template failed");
        }
        if (written > needed) {
            formatted.resize(static_cast<size_t>(written));
            written = llama_chat_apply_template(
                tmpl, msgs.data(), msgs.size(), true, formatted.data(), written);
            if (written < 0 || written > static_cast<int32_t>(formatted.size())) {
                return make_error_json("llama_chat_apply_template failed after buffer resize");
            }
        }
        formatted.resize(static_cast<size_t>(written));
        return make_text_json(formatted);
    }

    if (op == "detokenize") {
        auto tok_it = obj.find("tokens");
        if (tok_it == obj.end() || !tok_it->second.is_array()) {
            return make_error_json("missing array field 'tokens'");
        }
        const auto& arr = std::get<JsonArray>(tok_it->second.data);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);

        std::vector<llama_token> tokens;
        tokens.reserve(arr.size());
        for (const auto& elem : arr) {
            if (!elem.is_int()) {
                return make_error_json("'tokens' must contain integers");
            }
            int64_t val = std::get<int64_t>(elem.data);
            if (val < 0 || val >= static_cast<int64_t>(n_vocab)) {
                return make_error_json("token id out of range");
            }
            tokens.push_back(static_cast<llama_token>(val));
        }

        if (tokens.empty()) {
            return make_text_json("");
        }
        if (tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            return make_error_json("token array exceeds int32 limit");
        }

        int32_t cap = std::max<int32_t>(static_cast<int32_t>(tokens.size()) * 16, 64);
        std::string buf(static_cast<size_t>(cap), '\0');
        int32_t n_chars = llama_detokenize(
            vocab,
            tokens.data(),
            static_cast<int32_t>(tokens.size()),
            buf.data(),
            cap,
            false,
            false);

        if (n_chars == std::numeric_limits<int32_t>::min()) {
            return make_error_json("detokenization output exceeds int32 limit");
        }
        if (n_chars < 0) {
            cap = -n_chars;
            buf.resize(static_cast<size_t>(cap));
            n_chars = llama_detokenize(
                vocab,
                tokens.data(),
                static_cast<int32_t>(tokens.size()),
                buf.data(),
                cap,
                false,
                false);
            if (n_chars < 0) {
                return make_error_json("llama_detokenize failed after buffer resize");
            }
        }
        buf.resize(static_cast<size_t>(n_chars));
        return make_text_json(buf);
    }

    return make_error_json(std::string("unsupported op: ") + op);
}

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << (argv0 ? argv0 : "gpumesh_tokenizer_sidecar")
              << " --model <path-to-gguf>\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --model\n";
                print_usage(argc > 0 ? argv[0] : nullptr);
                return 2;
            }
            model_path = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argc > 0 ? argv[0] : nullptr);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argc > 0 ? argv[0] : nullptr);
            return 2;
        }
    }

    if (model_path.empty()) {
        std::cerr << "--model <path> is required\n";
        print_usage(argc > 0 ? argv[0] : nullptr);
        return 2;
    }

    llama_log_set(noop_llama_log, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (model == nullptr) {
        std::cerr << "Failed to load GGUF vocabulary from: " << model_path << "\n";
        llama_backend_free();
        return 1;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    if (vocab == nullptr) {
        std::cerr << "Model does not expose a vocabulary: " << model_path << "\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        std::string response = handle_request(model, vocab, line);
        std::cout << response << '\n' << std::flush;
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
