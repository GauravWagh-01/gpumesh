#include "gpumesh/artifact_cache.hpp"

#include "gpumesh/sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <system_error>
#include <unordered_map>

#ifdef _WIN32
#include <io.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace gpumesh {

namespace {

namespace fs = std::filesystem;

struct OrdinalLess {
    bool operator()(const std::string& a, const std::string& b) const noexcept {
        return std::lexicographical_compare(
            a.begin(), a.end(), b.begin(), b.end(),
            [](char ca, char cb) {
                return static_cast<unsigned char>(ca) < static_cast<unsigned char>(cb);
            });
    }
};

bool is_valid_sha256_hex(const std::string& s) {
    if (s.size() != 64) {
        return false;
    }
    for (char c : s) {
        const bool is_digit = (c >= '0' && c <= '9');
        const bool is_lower_hex = (c >= 'a' && c <= 'f');
        if (!is_digit && !is_lower_hex) {
            return false;
        }
    }
    return true;
}

bool is_safe_model_id(const std::string& model_id) {
    if (model_id.empty()) {
        return false;
    }
    if (model_id == "." || model_id == "..") {
        return false;
    }
    for (char c : model_id) {
        const auto uc = static_cast<unsigned char>(c);
        const bool ok = (uc >= 'a' && uc <= 'z') || (uc >= 'A' && uc <= 'Z') ||
                        (uc >= '0' && uc <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool is_safe_tensor_name(const std::string& name) {
    if (name.empty() || name == "." || name == "..") {
        return false;
    }
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos ||
        name.find('\0') != std::string::npos || name.find("..") != std::string::npos) {
        return false;
    }
    return true;
}

std::string format_layer_dirname(int32_t layer) {
    std::ostringstream oss;
    oss << "layer-" << std::setw(3) << std::setfill('0') << layer;
    return oss.str();
}

void remove_quietly(const fs::path& p) {
    std::error_code ec;
    fs::remove(p, ec);
}

bool flush_file_to_disk(std::FILE* fp, std::string& err_out) {
    if (std::fflush(fp) != 0) {
        err_out = "fflush failed while staging cache file";
        return false;
    }
#ifdef _WIN32
    const int fd = _fileno(fp);
    if (fd >= 0 && _commit(fd) != 0) {
        err_out = "_commit failed while syncing cache file to disk";
        return false;
    }
#else
    const int fd = ::fileno(fp);
    if (fd >= 0 && ::fsync(fd) != 0) {
        err_out = "fsync failed while syncing cache file to disk";
        return false;
    }
#endif
    return true;
}

bool write_file_synced(const fs::path& path, const uint8_t* data, size_t size, std::string& err_out) {
    const std::string path_str = path.string();
    std::FILE* fp = std::fopen(path_str.c_str(), "wb");
    if (!fp) {
        err_out = "failed to open temp file for writing: " + path_str;
        return false;
    }

    size_t written = 0;
    while (written < size) {
        const size_t chunk = std::fwrite(data + written, 1, size - written, fp);
        if (chunk == 0) {
            std::fclose(fp);
            remove_quietly(path);
            err_out = "failed to write temp file: " + path_str;
            return false;
        }
        written += chunk;
    }

    if (!flush_file_to_disk(fp, err_out)) {
        std::fclose(fp);
        remove_quietly(path);
        return false;
    }

    if (std::fclose(fp) != 0) {
        remove_quietly(path);
        err_out = "failed to close temp file: " + path_str;
        return false;
    }
    return true;
}

bool write_string_synced(const fs::path& path, const std::string& content, std::string& err_out) {
    return write_file_synced(
        path, reinterpret_cast<const uint8_t*>(content.data()), content.size(), err_out);
}

bool atomic_replace_file(const fs::path& src, const fs::path& dst, std::string& err_out) {
#ifdef _WIN32
    const std::wstring src_w = src.wstring();
    const std::wstring dst_w = dst.wstring();
    if (!MoveFileExW(
            src_w.c_str(), dst_w.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD code = GetLastError();
        err_out = "MoveFileExW failed moving " + src.string() + " to " + dst.string() +
                  " (winerr=" + std::to_string(code) + ")";
        return false;
    }
    return true;
#else
    std::error_code ec;
    fs::rename(src, dst, ec);
    if (ec) {
        err_out = "rename failed moving " + src.string() + " to " + dst.string() + ": " + ec.message();
        return false;
    }
    return true;
#endif
}

bool read_file_to_string(const fs::path& path, std::string& out, std::string& err_out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err_out = "failed to open file for reading: " + path.string();
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!ifs.good() && !ifs.eof()) {
        err_out = "failed while reading file: " + path.string();
        return false;
    }
    out = oss.str();
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        const auto uc = static_cast<unsigned char>(c);
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (uc < 0x20) {
                std::ostringstream oss;
                oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(uc);
                out += oss.str();
            } else {
                out.push_back(c);
            }
            break;
        }
    }
    return out;
}

// Minimal recursive-descent JSON parser for checksums.json (objects, strings, uint64 numbers).
class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string& text) : s_(text) {}

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    return false;
                }
                char esc = s_[pos_++];
                switch (esc) {
                case '"':
                    out.push_back('"');
                    break;
                case '\\':
                    out.push_back('\\');
                    break;
                case '/':
                    out.push_back('/');
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                case 'u': {
                    if (pos_ + 4 > s_.size()) {
                        return false;
                    }
                    unsigned int code = 0;
                    for (int i = 0; i < 4; ++i) {
                        char h = s_[pos_++];
                        code <<= 4;
                        if (h >= '0' && h <= '9') {
                            code |= static_cast<unsigned int>(h - '0');
                        } else if (h >= 'a' && h <= 'f') {
                            code |= static_cast<unsigned int>(h - 'a' + 10);
                        } else if (h >= 'A' && h <= 'F') {
                            code |= static_cast<unsigned int>(h - 'A' + 10);
                        } else {
                            return false;
                        }
                    }
                    if (code <= 0x7F) {
                        out.push_back(static_cast<char>(code));
                    } else if (code <= 0x7FF) {
                        out.push_back(static_cast<char>(0xC0 | ((code >> 6) & 0x1F)));
                        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | ((code >> 12) & 0x0F)));
                        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                    }
                    break;
                }
                default:
                    return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_uint64(uint64_t& out) {
        skip_ws();
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            return false;
        }
        uint64_t val = 0;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            const uint64_t digit = static_cast<uint64_t>(s_[pos_++] - '0');
            if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10) {
                return false;
            }
            val = val * 10 + digit;
        }
        out = val;
        return true;
    }

    bool consume(char ch) {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    char peek() {
        skip_ws();
        return pos_ < s_.size() ? s_[pos_] : '\0';
    }

    bool skip_value() {
        skip_ws();
        if (pos_ >= s_.size()) {
            return false;
        }
        char c = s_[pos_];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++pos_;
            if (consume('}')) {
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) {
                    return false;
                }
                if (consume('}')) {
                    return true;
                }
                if (!consume(',')) {
                    return false;
                }
            }
        }
        if (c == '[') {
            ++pos_;
            if (consume(']')) {
                return true;
            }
            while (true) {
                if (!skip_value()) {
                    return false;
                }
                if (consume(']')) {
                    return true;
                }
                if (!consume(',')) {
                    return false;
                }
            }
        }
        if (c == 't') {
            return consume_literal("true");
        }
        if (c == 'f') {
            return consume_literal("false");
        }
        if (c == 'n') {
            return consume_literal("null");
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            if (c == '-') {
                ++pos_;
            }
            while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                        s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                                        s_[pos_] == '+' || s_[pos_] == '-')) {
                ++pos_;
            }
            return true;
        }
        return false;
    }

    bool at_end() {
        skip_ws();
        return pos_ == s_.size();
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool consume_literal(const char* lit) {
        const size_t len = std::strlen(lit);
        if (s_.compare(pos_, len, lit) == 0) {
            pos_ += len;
            return true;
        }
        return false;
    }

    const std::string& s_;
    size_t pos_ = 0;
};

struct GlobalChecksumRecord {
    std::string filename;
    uint64_t size_bytes = 0;
    std::string sha256;
};

bool parse_global_checksums(
    const std::string& json_text,
    std::map<std::string, GlobalChecksumRecord, OrdinalLess>& out) {
    out.clear();
    MiniJsonParser p(json_text);
    if (!p.consume('{')) {
        return false;
    }
    if (p.consume('}')) {
        return p.at_end();
    }
    while (true) {
        std::string key;
        if (!p.parse_string(key) || !p.consume(':') || !p.consume('{')) {
            return false;
        }
        GlobalChecksumRecord rec;
        if (!p.consume('}')) {
            while (true) {
                std::string field;
                if (!p.parse_string(field) || !p.consume(':')) {
                    return false;
                }
                if (field == "filename") {
                    if (!p.parse_string(rec.filename)) {
                        return false;
                    }
                } else if (field == "size_bytes") {
                    if (!p.parse_uint64(rec.size_bytes)) {
                        return false;
                    }
                } else if (field == "sha256") {
                    if (!p.parse_string(rec.sha256)) {
                        return false;
                    }
                } else {
                    if (!p.skip_value()) {
                        return false;
                    }
                }
                if (p.consume('}')) {
                    break;
                }
                if (!p.consume(',')) {
                    return false;
                }
            }
        }
        out[key] = std::move(rec);
        if (p.consume('}')) {
            return p.at_end();
        }
        if (!p.consume(',')) {
            return false;
        }
    }
}

std::string serialize_global_checksums(
    const std::map<std::string, GlobalChecksumRecord, OrdinalLess>& records) {
    std::ostringstream oss;
    oss << "{\n";
    size_t idx = 0;
    for (const auto& [name, rec] : records) {
        oss << "  \"" << json_escape(name) << "\": {\n"
            << "    \"filename\": \"" << json_escape(rec.filename) << "\",\n"
            << "    \"size_bytes\": " << rec.size_bytes << ",\n"
            << "    \"sha256\": \"" << json_escape(rec.sha256) << "\"\n"
            << "  }";
        if (++idx < records.size()) {
            oss << ",";
        }
        oss << "\n";
    }
    oss << "}\n";
    return oss.str();
}

struct LayerTensorRecord {
    uint64_t offset = 0;
    uint64_t size_bytes = 0;
    std::string sha256;
};

struct LayerChecksumRecord {
    uint64_t layer = 0;
    std::string layer_sha256;
    uint64_t total_size_bytes = 0;
    std::map<std::string, LayerTensorRecord, OrdinalLess> tensors;
};

bool parse_layer_checksums(const std::string& json_text, LayerChecksumRecord& out) {
    out = LayerChecksumRecord{};
    bool saw_layer_sha = false;
    bool saw_total = false;
    bool saw_tensors = false;

    MiniJsonParser p(json_text);
    if (!p.consume('{')) {
        return false;
    }
    if (p.consume('}')) {
        return false;
    }
    while (true) {
        std::string field;
        if (!p.parse_string(field) || !p.consume(':')) {
            return false;
        }
        if (field == "layer") {
            if (!p.parse_uint64(out.layer)) {
                return false;
            }
        } else if (field == "layer_sha256" || field == "sha256") {
            if (!p.parse_string(out.layer_sha256)) {
                return false;
            }
            saw_layer_sha = true;
        } else if (field == "total_size_bytes" || field == "size_bytes") {
            if (!p.parse_uint64(out.total_size_bytes)) {
                return false;
            }
            saw_total = true;
        } else if (field == "tensors") {
            if (!p.consume('{')) {
                return false;
            }
            if (!p.consume('}')) {
                while (true) {
                    std::string tname;
                    if (!p.parse_string(tname) || !p.consume(':') || !p.consume('{')) {
                        return false;
                    }
                    LayerTensorRecord trec;
                    bool saw_off = false;
                    bool saw_sz = false;
                    bool saw_h = false;
                    if (!p.consume('}')) {
                        while (true) {
                            std::string tfield;
                            if (!p.parse_string(tfield) || !p.consume(':')) {
                                return false;
                            }
                            if (tfield == "offset") {
                                if (!p.parse_uint64(trec.offset)) {
                                    return false;
                                }
                                saw_off = true;
                            } else if (tfield == "size_bytes") {
                                if (!p.parse_uint64(trec.size_bytes)) {
                                    return false;
                                }
                                saw_sz = true;
                            } else if (tfield == "sha256") {
                                if (!p.parse_string(trec.sha256)) {
                                    return false;
                                }
                                saw_h = true;
                            } else {
                                if (!p.skip_value()) {
                                    return false;
                                }
                            }
                            if (p.consume('}')) {
                                break;
                            }
                            if (!p.consume(',')) {
                                return false;
                            }
                        }
                    }
                    if (!saw_off || !saw_sz || !saw_h) {
                        return false;
                    }
                    out.tensors[tname] = std::move(trec);
                    if (p.consume('}')) {
                        break;
                    }
                    if (!p.consume(',')) {
                        return false;
                    }
                }
            }
            saw_tensors = true;
        } else {
            if (!p.skip_value()) {
                return false;
            }
        }
        if (p.consume('}')) {
            return p.at_end() && saw_layer_sha && saw_total && saw_tensors && !out.tensors.empty();
        }
        if (!p.consume(',')) {
            return false;
        }
    }
}

std::string serialize_layer_checksums(const LayerChecksumRecord& rec) {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"layer\": " << rec.layer << ",\n"
        << "  \"layer_sha256\": \"" << json_escape(rec.layer_sha256) << "\",\n"
        << "  \"total_size_bytes\": " << rec.total_size_bytes << ",\n"
        << "  \"tensors\": {\n";
    size_t idx = 0;
    for (const auto& [name, trec] : rec.tensors) {
        oss << "    \"" << json_escape(name) << "\": {\n"
            << "      \"offset\": " << trec.offset << ",\n"
            << "      \"size_bytes\": " << trec.size_bytes << ",\n"
            << "      \"sha256\": \"" << json_escape(trec.sha256) << "\"\n"
            << "    }";
        if (++idx < rec.tensors.size()) {
            oss << ",";
        }
        oss << "\n";
    }
    oss << "  }\n}\n";
    return oss.str();
}

} // namespace

const char* to_string(ArtifactState state) {
    switch (state) {
    case ArtifactState::REGISTERED:
        return "REGISTERED";
    case ArtifactState::INSPECTING:
        return "INSPECTING";
    case ArtifactState::MANIFEST_GENERATED:
        return "MANIFEST_GENERATED";
    case ArtifactState::AVAILABLE:
        return "AVAILABLE";
    case ArtifactState::DOWNLOADING:
        return "DOWNLOADING";
    case ArtifactState::VERIFYING:
        return "VERIFYING";
    case ArtifactState::CACHED:
        return "CACHED";
    case ArtifactState::LOADING:
        return "LOADING";
    case ArtifactState::READY:
        return "READY";
    case ArtifactState::FAILED:
        return "FAILED";
    }
    return "FAILED";
}

ArtifactCacheManager::ArtifactCacheManager(std::string cache_root)
    : cache_root_(std::move(cache_root)) {}

std::string ArtifactCacheManager::global_dir(const std::string& model_id) const {
    return (fs::path(cache_root_) / "models" / model_id / "global").string();
}

std::string ArtifactCacheManager::layer_dir(const std::string& model_id, int32_t layer) const {
    return (fs::path(cache_root_) / "models" / model_id / "layers" / format_layer_dirname(layer))
        .string();
}

std::string ArtifactCacheManager::compute_layer_digest(
    const std::vector<std::pair<std::string, std::string>>& tensor_hashes) {
    std::map<std::string, std::string, OrdinalLess> sorted;
    for (const auto& [name, hex] : tensor_hashes) {
        sorted[name] = hex;
    }
    std::string canonical;
    for (const auto& [name, hex] : sorted) {
        canonical.append(name);
        canonical.push_back(':');
        canonical.append(hex);
        canonical.push_back('\n');
    }
    return sha256_hex(reinterpret_cast<const uint8_t*>(canonical.data()), canonical.size());
}

bool ArtifactCacheManager::install_global_tensor(
    const std::string& model_id,
    const std::string& tensor_name,
    const std::vector<uint8_t>& bytes,
    const std::string& expected_sha256,
    std::string& err_out) {
    err_out.clear();
    if (!is_safe_model_id(model_id)) {
        err_out = "invalid model_id";
        return false;
    }
    if (!is_safe_tensor_name(tensor_name)) {
        err_out = "invalid tensor_name";
        return false;
    }
    if (!is_valid_sha256_hex(expected_sha256)) {
        err_out = "expected_sha256 must be 64 lowercase hex characters";
        return false;
    }

    const fs::path gdir = fs::path(global_dir(model_id));
    std::error_code ec;
    fs::create_directories(gdir, ec);
    if (ec) {
        err_out = "failed to create global cache directory: " + ec.message();
        return false;
    }

    const std::string filename = tensor_name + ".bin";
    const fs::path final_path = gdir / filename;
    const fs::path tmp_path = gdir / (filename + ".tmp");

    if (!write_file_synced(tmp_path, bytes.data(), bytes.size(), err_out)) {
        return false;
    }

    std::string hash_err;
    const std::string actual_sha256 = sha256_file_hex(tmp_path.string(), hash_err);
    if (actual_sha256.empty()) {
        remove_quietly(tmp_path);
        err_out = hash_err.empty() ? "failed to hash staged global tensor" : hash_err;
        return false;
    }
    if (actual_sha256 != expected_sha256) {
        remove_quietly(tmp_path);
        err_out = "SHA-256 mismatch for global tensor " + tensor_name + ": expected " +
                  expected_sha256 + ", got " + actual_sha256;
        return false;
    }

    if (!atomic_replace_file(tmp_path, final_path, err_out)) {
        remove_quietly(tmp_path);
        return false;
    }

    // Update global/checksums.json atomically.
    const fs::path checksums_path = gdir / "checksums.json";
    const fs::path checksums_tmp = gdir / "checksums.json.tmp";
    std::map<std::string, GlobalChecksumRecord, OrdinalLess> records;
    if (fs::exists(checksums_path)) {
        std::string existing;
        std::string read_err;
        if (read_file_to_string(checksums_path, existing, read_err)) {
            std::map<std::string, GlobalChecksumRecord, OrdinalLess> parsed;
            if (parse_global_checksums(existing, parsed)) {
                records = std::move(parsed);
            }
        }
    }

    GlobalChecksumRecord rec;
    rec.filename = filename;
    rec.size_bytes = static_cast<uint64_t>(bytes.size());
    rec.sha256 = actual_sha256;
    records[tensor_name] = std::move(rec);

    const std::string serialized = serialize_global_checksums(records);
    if (!write_string_synced(checksums_tmp, serialized, err_out)) {
        return false;
    }
    if (!atomic_replace_file(checksums_tmp, checksums_path, err_out)) {
        remove_quietly(checksums_tmp);
        return false;
    }
    return true;
}

bool ArtifactCacheManager::install_layer_bundle(
    const std::string& model_id,
    int32_t layer,
    const std::vector<std::pair<std::string, std::vector<uint8_t>>>& tensors,
    const std::vector<std::pair<std::string, std::string>>& expected_tensor_hashes,
    const std::string& expected_layer_digest,
    std::string& err_out) {
    err_out.clear();
    if (!is_safe_model_id(model_id)) {
        err_out = "invalid model_id";
        return false;
    }
    if (layer < 0) {
        err_out = "layer index must be non-negative";
        return false;
    }
    if (tensors.empty()) {
        err_out = "layer bundle must contain at least one tensor";
        return false;
    }
    if (!is_valid_sha256_hex(expected_layer_digest)) {
        err_out = "expected_layer_digest must be 64 lowercase hex characters";
        return false;
    }

    // Build expected hash lookup and validate format & uniqueness.
    std::map<std::string, std::string, OrdinalLess> expected_map;
    for (const auto& [name, hex] : expected_tensor_hashes) {
        if (!is_safe_tensor_name(name)) {
            err_out = "invalid tensor name in expected_tensor_hashes";
            return false;
        }
        if (!is_valid_sha256_hex(hex)) {
            err_out = "expected SHA-256 for tensor " + name + " must be 64 lowercase hex chars";
            return false;
        }
        if (!expected_map.emplace(name, hex).second) {
            err_out = "duplicate tensor name in expected_tensor_hashes: " + name;
            return false;
        }
    }

    // Sort input tensors by ascending UTF-8 / ASCII ordinal order.
    std::map<std::string, const std::vector<uint8_t>*, OrdinalLess> sorted_tensors;
    for (const auto& [name, data] : tensors) {
        if (!is_safe_tensor_name(name)) {
            err_out = "invalid tensor name in layer bundle";
            return false;
        }
        if (!sorted_tensors.emplace(name, &data).second) {
            err_out = "duplicate tensor name in layer bundle: " + name;
            return false;
        }
    }

    if (sorted_tensors.size() != expected_map.size()) {
        err_out = "tensor count does not match expected_tensor_hashes count";
        return false;
    }

    // Verify every tensor's SHA-256 and compute canonical per-layer digest.
    std::vector<std::pair<std::string, std::string>> computed_hashes;
    computed_hashes.reserve(sorted_tensors.size());
    uint64_t total_size = 0;

    LayerChecksumRecord layer_rec;
    layer_rec.layer = static_cast<uint64_t>(layer);

    for (const auto& [name, data_ptr] : sorted_tensors) {
        const auto exp_it = expected_map.find(name);
        if (exp_it == expected_map.end()) {
            err_out = "missing expected SHA-256 for tensor: " + name;
            return false;
        }
        const std::string actual_hex =
            sha256_hex(data_ptr->data(), data_ptr->size());
        if (actual_hex != exp_it->second) {
            err_out = "SHA-256 mismatch for tensor " + name + ": expected " + exp_it->second +
                      ", got " + actual_hex;
            return false;
        }
        computed_hashes.emplace_back(name, actual_hex);

        LayerTensorRecord trec;
        trec.offset = total_size;
        trec.size_bytes = static_cast<uint64_t>(data_ptr->size());
        trec.sha256 = actual_hex;
        total_size += trec.size_bytes;
        layer_rec.tensors[name] = std::move(trec);
    }

    const std::string actual_layer_digest = compute_layer_digest(computed_hashes);
    if (actual_layer_digest != expected_layer_digest) {
        err_out = "layer SHA-256 mismatch for layer " + std::to_string(layer) + ": expected " +
                  expected_layer_digest + ", got " + actual_layer_digest;
        return false;
    }

    layer_rec.layer_sha256 = actual_layer_digest;
    layer_rec.total_size_bytes = total_size;

    const fs::path ldir = fs::path(layer_dir(model_id, layer));
    std::error_code ec;
    fs::create_directories(ldir, ec);
    if (ec) {
        err_out = "failed to create layer cache directory: " + ec.message();
        return false;
    }

    const fs::path bin_tmp = ldir / "tensors.bin.tmp";
    const fs::path bin_final = ldir / "tensors.bin";
    const fs::path chk_tmp = ldir / "checksums.json.tmp";
    const fs::path chk_final = ldir / "checksums.json";

    // Write concatenated tensors.bin.tmp in sorted tensor_names order.
    {
        const std::string bin_tmp_str = bin_tmp.string();
        std::FILE* fp = std::fopen(bin_tmp_str.c_str(), "wb");
        if (!fp) {
            err_out = "failed to open temp layer bundle for writing: " + bin_tmp_str;
            return false;
        }
        for (const auto& [name, data_ptr] : sorted_tensors) {
            size_t written = 0;
            const uint8_t* ptr = data_ptr->data();
            const size_t sz = data_ptr->size();
            while (written < sz) {
                const size_t chunk = std::fwrite(ptr + written, 1, sz - written, fp);
                if (chunk == 0) {
                    std::fclose(fp);
                    remove_quietly(bin_tmp);
                    err_out = "failed writing tensor " + name + " into " + bin_tmp_str;
                    return false;
                }
                written += chunk;
            }
        }
        if (!flush_file_to_disk(fp, err_out)) {
            std::fclose(fp);
            remove_quietly(bin_tmp);
            return false;
        }
        if (std::fclose(fp) != 0) {
            remove_quietly(bin_tmp);
            err_out = "failed closing temp layer bundle: " + bin_tmp_str;
            return false;
        }
    }

    const std::string serialized = serialize_layer_checksums(layer_rec);
    if (!write_string_synced(chk_tmp, serialized, err_out)) {
        remove_quietly(bin_tmp);
        return false;
    }

    // Install tensors.bin first, then checksums.json (presence of checksums.json commits layer).
    if (!atomic_replace_file(bin_tmp, bin_final, err_out)) {
        remove_quietly(bin_tmp);
        remove_quietly(chk_tmp);
        return false;
    }
    if (!atomic_replace_file(chk_tmp, chk_final, err_out)) {
        remove_quietly(chk_tmp);
        return false;
    }
    return true;
}

bool ArtifactCacheManager::has_global_tensor(
    const std::string& model_id, const std::string& tensor_name) const {
    if (!is_safe_model_id(model_id) || !is_safe_tensor_name(tensor_name)) {
        return false;
    }
    const fs::path gdir = fs::path(global_dir(model_id));
    const fs::path bin_path = gdir / (tensor_name + ".bin");
    const fs::path chk_path = gdir / "checksums.json";
    std::error_code ec;
    if (!fs::is_regular_file(bin_path, ec) || ec) {
        return false;
    }
    if (!fs::is_regular_file(chk_path, ec) || ec) {
        return false;
    }
    std::string content;
    std::string err;
    if (!read_file_to_string(chk_path, content, err)) {
        return false;
    }
    std::map<std::string, GlobalChecksumRecord, OrdinalLess> records;
    if (!parse_global_checksums(content, records)) {
        return false;
    }
    return records.find(tensor_name) != records.end();
}

bool ArtifactCacheManager::has_layer(const std::string& model_id, int32_t layer) const {
    if (!is_safe_model_id(model_id) || layer < 0) {
        return false;
    }
    const fs::path ldir = fs::path(layer_dir(model_id, layer));
    std::error_code ec;
    return fs::is_regular_file(ldir / "tensors.bin", ec) && !ec &&
           fs::is_regular_file(ldir / "checksums.json", ec) && !ec;
}

bool ArtifactCacheManager::verify_cached_layer(
    const std::string& model_id,
    int32_t layer,
    const std::string& expected_layer_digest,
    std::string& err_out) const {
    err_out.clear();
    if (!is_safe_model_id(model_id)) {
        err_out = "invalid model_id";
        return false;
    }
    if (layer < 0) {
        err_out = "layer index must be non-negative";
        return false;
    }
    if (!is_valid_sha256_hex(expected_layer_digest)) {
        err_out = "expected_layer_digest must be 64 lowercase hex characters";
        return false;
    }

    const fs::path ldir = fs::path(layer_dir(model_id, layer));
    const fs::path bin_path = ldir / "tensors.bin";
    const fs::path chk_path = ldir / "checksums.json";

    std::error_code ec;
    if (!fs::is_regular_file(bin_path, ec) || ec) {
        err_out = "cached layer tensors.bin missing";
        return false;
    }
    if (!fs::is_regular_file(chk_path, ec) || ec) {
        err_out = "cached layer checksums.json missing";
        return false;
    }

    std::string chk_text;
    if (!read_file_to_string(chk_path, chk_text, err_out)) {
        return false;
    }
    LayerChecksumRecord rec;
    if (!parse_layer_checksums(chk_text, rec)) {
        err_out = "cached layer checksums.json is malformed";
        return false;
    }
    if (rec.layer_sha256 != expected_layer_digest) {
        err_out = "cached layer digest mismatch: expected " + expected_layer_digest + ", found " +
                  rec.layer_sha256;
        return false;
    }

    const uint64_t actual_file_size = fs::file_size(bin_path, ec);
    if (ec || actual_file_size != rec.total_size_bytes) {
        err_out = "cached layer tensors.bin size mismatch";
        return false;
    }

    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) {
        err_out = "failed to open cached layer tensors.bin";
        return false;
    }

    std::vector<std::pair<std::string, std::string>> computed_hashes;
    computed_hashes.reserve(rec.tensors.size());
    std::vector<uint8_t> buf;

    for (const auto& [name, trec] : rec.tensors) {
        if (!is_valid_sha256_hex(trec.sha256)) {
            err_out = "invalid SHA-256 format in checksums.json for tensor " + name;
            return false;
        }
        if (trec.offset > actual_file_size || trec.size_bytes > actual_file_size - trec.offset) {
            err_out = "tensor byte range out of bounds in tensors.bin: " + name;
            return false;
        }
        if (trec.size_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            err_out = "tensor exceeds addressable buffer size: " + name;
            return false;
        }

        buf.resize(static_cast<size_t>(trec.size_bytes));
        ifs.seekg(static_cast<std::streamoff>(trec.offset), std::ios::beg);
        if (!ifs) {
            err_out = "failed seeking to tensor " + name + " in tensors.bin";
            return false;
        }
        if (trec.size_bytes > 0) {
            ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(trec.size_bytes));
            if (!ifs) {
                err_out = "failed reading tensor " + name + " from tensors.bin";
                return false;
            }
        }
        const std::string actual_hex = sha256_hex(buf.data(), buf.size());
        if (actual_hex != trec.sha256) {
            err_out = "cached tensor SHA-256 mismatch for " + name + ": expected " + trec.sha256 +
                      ", got " + actual_hex;
            return false;
        }
        computed_hashes.emplace_back(name, actual_hex);
    }

    const std::string recomputed_layer_digest = compute_layer_digest(computed_hashes);
    if (recomputed_layer_digest != expected_layer_digest) {
        err_out = "recomputed layer SHA-256 mismatch for layer " + std::to_string(layer) +
                  ": expected " + expected_layer_digest + ", got " + recomputed_layer_digest;
        return false;
    }
    return true;
}

} // namespace gpumesh
