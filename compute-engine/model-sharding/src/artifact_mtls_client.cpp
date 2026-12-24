#include "gpumesh/artifact_mtls_client.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "gpumesh/mtls_transport.hpp"
#include "gpumesh/tcp_transport.hpp"

namespace gpumesh {

namespace {

inline constexpr std::size_t kMaxHttpHeaderBytes = 64u * 1024u;
inline constexpr std::size_t kMaxArtifactSliceBytes = 512u * 1024u * 1024u;

[[nodiscard]] bool has_crlf_or_nul(std::string_view s) noexcept {
    return s.find('\r') != std::string_view::npos ||
           s.find('\n') != std::string_view::npos ||
           s.find('\0') != std::string_view::npos;
}

[[nodiscard]] std::string_view trim_ascii_ws(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) {
        s.remove_suffix(1);
    }
    return s;
}

[[nodiscard]] bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool parse_uint64_decimal(std::string_view s, uint64_t& out) noexcept {
    s = trim_ascii_ws(s);
    if (s.empty()) {
        return false;
    }
    for (char ch : s) {
        if (ch < '0' || ch > '9') {
            return false;
        }
    }
    uint64_t val = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
    if (ec != std::errc{} || ptr != s.data() + s.size()) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] bool read_http_headers(
    net::MtlsSocket& sock,
    std::string& out_header_block,
    std::string& err_out) {
    out_header_block.clear();
    out_header_block.reserve(512u);

    uint8_t byte = 0;
    while (out_header_block.size() < kMaxHttpHeaderBytes) {
        if (!sock.recv_all(&byte, 1u, err_out)) {
            return false;
        }
        out_header_block.push_back(static_cast<char>(byte));
        const std::size_t n = out_header_block.size();
        if (n >= 4u &&
            out_header_block[n - 4u] == '\r' &&
            out_header_block[n - 3u] == '\n' &&
            out_header_block[n - 2u] == '\r' &&
            out_header_block[n - 1u] == '\n') {
            return true;
        }
    }

    err_out = "HTTP response header exceeded maximum size";
    return false;
}

[[nodiscard]] bool parse_http_headers(
    std::string_view header_block,
    uint16_t& out_status_code,
    bool& out_has_content_length,
    uint64_t& out_content_length,
    std::string& out_content_range,
    std::string& err_out) {
    out_status_code = 0;
    out_has_content_length = false;
    out_content_length = 0;
    out_content_range.clear();

    const std::size_t first_crlf = header_block.find("\r\n");
    if (first_crlf == std::string_view::npos) {
        err_out = "malformed HTTP response: missing status line";
        return false;
    }

    const std::string_view status_line = header_block.substr(0, first_crlf);
    if (status_line.rfind("HTTP/1.", 0) != 0) {
        err_out = "unsupported HTTP response protocol: " + std::string(status_line);
        return false;
    }

    const std::size_t sp1 = status_line.find(' ');
    if (sp1 == std::string_view::npos || sp1 + 4 > status_line.size()) {
        err_out = "malformed HTTP status line: " + std::string(status_line);
        return false;
    }

    std::string_view code_sv = status_line.substr(sp1 + 1);
    const std::size_t sp2 = code_sv.find(' ');
    if (sp2 != std::string_view::npos) {
        code_sv = code_sv.substr(0, sp2);
    }

    uint64_t parsed_code = 0;
    if (!parse_uint64_decimal(code_sv, parsed_code) || parsed_code < 100u || parsed_code > 599u) {
        err_out = "invalid HTTP status code in response: " + std::string(code_sv);
        return false;
    }
    out_status_code = static_cast<uint16_t>(parsed_code);

    std::size_t pos = first_crlf + 2u;
    while (pos < header_block.size()) {
        const std::size_t next_crlf = header_block.find("\r\n", pos);
        if (next_crlf == std::string_view::npos) {
            break;
        }
        const std::string_view line = header_block.substr(pos, next_crlf - pos);
        pos = next_crlf + 2u;
        if (line.empty()) {
            break;
        }

        const std::size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            continue;
        }
        const std::string_view name = trim_ascii_ws(line.substr(0, colon));
        const std::string_view value = trim_ascii_ws(line.substr(colon + 1u));

        if (iequals_ascii(name, "Content-Length")) {
            uint64_t len = 0;
            if (!parse_uint64_decimal(value, len)) {
                err_out = "invalid Content-Length header: " + std::string(value);
                return false;
            }
            if (out_has_content_length && out_content_length != len) {
                err_out = "conflicting Content-Length headers";
                return false;
            }
            out_has_content_length = true;
            out_content_length = len;
        } else if (iequals_ascii(name, "Content-Range")) {
            out_content_range = std::string(value);
        } else if (iequals_ascii(name, "Transfer-Encoding")) {
            if (value.find("chunked") != std::string_view::npos ||
                value.find("CHUNKED") != std::string_view::npos) {
                err_out = "chunked Transfer-Encoding is not supported";
                return false;
            }
        }
    }

    return true;
}

} // namespace

ArtifactMtlsClient::ArtifactMtlsClient(ArtifactMtlsConfig config)
    : config_(std::move(config)) {}

bool ArtifactMtlsClient::fetch_bytes(
    const std::string& path,
    std::optional<std::pair<uint64_t, uint64_t>> byte_range,
    ArtifactRangeResponse& out_resp,
    std::string& err_out) const {
    out_resp = ArtifactRangeResponse{};
    err_out.clear();

    auto fail = [&](const std::string& msg) -> bool {
        err_out = msg;
        out_resp.err = msg;
        return false;
    };

    if (config_.host.empty() || has_crlf_or_nul(config_.host)) {
        return fail("ArtifactMtlsConfig host is empty or invalid");
    }
    if (config_.port == 0u) {
        return fail("ArtifactMtlsConfig port must be non-zero");
    }
    if (path.empty() || path.front() != '/' || has_crlf_or_nul(path)) {
        return fail("ArtifactMtlsClient request path must start with '/' and contain no CR/LF");
    }
    if (byte_range.has_value() && byte_range->first > byte_range->second) {
        return fail("invalid byte range: start > end");
    }

    net::MtlsConfig mtls_cfg;
    mtls_cfg.ca_cert_pem_path = config_.ca_cert_pem_path;
    mtls_cfg.node_cert_pem_path = config_.node_cert_pem_path;
    mtls_cfg.node_key_pem_path = config_.node_key_pem_path;
    mtls_cfg.expected_peer_spiffe_id = config_.expected_server_spiffe_id;
    mtls_cfg.require_tls13 = true;

    net::MtlsContext mtls_ctx;
    if (!net::MtlsContext::create(net::MtlsRole::CLIENT, mtls_cfg, mtls_ctx, err_out)) {
        out_resp.err = err_out;
        return false;
    }

    net::TcpSocket tcp_sock = net::TcpClient::connect(
        config_.host,
        config_.port,
        config_.timeout_ms,
        /*max_retries=*/3,
        /*retry_delay_ms=*/25u);
    if (!tcp_sock.valid()) {
        return fail("failed to connect TCP socket to " + config_.host + ":" +
                    std::to_string(config_.port));
    }

    (void)tcp_sock.set_timeouts(config_.timeout_ms, config_.timeout_ms);
    (void)tcp_sock.set_nodelay(true);

    net::MtlsSocket tls_sock(std::move(tcp_sock), mtls_ctx);
    if (!tls_sock.handshake(err_out)) {
        out_resp.err = err_out;
        return false;
    }

    std::ostringstream req;
    req << "GET " << path << " HTTP/1.1\r\n"
        << "Host: " << config_.host << ":" << config_.port << "\r\n";
    if (byte_range.has_value()) {
        req << "Range: bytes=" << byte_range->first << "-" << byte_range->second << "\r\n";
    }
    req << "Connection: close\r\n\r\n";

    const std::string req_str = req.str();
    if (!tls_sock.send_all(
            reinterpret_cast<const uint8_t*>(req_str.data()),
            req_str.size(),
            err_out)) {
        out_resp.err = err_out;
        return false;
    }

    std::string header_block;
    if (!read_http_headers(tls_sock, header_block, err_out)) {
        out_resp.err = err_out;
        return false;
    }

    bool has_content_length = false;
    uint64_t content_length = 0;
    if (!parse_http_headers(
            header_block,
            out_resp.status_code,
            has_content_length,
            content_length,
            out_resp.content_range,
            err_out)) {
        out_resp.err = err_out;
        return false;
    }

    if (has_content_length) {
        if (content_length > static_cast<uint64_t>(kMaxArtifactSliceBytes)) {
            return fail("Content-Length exceeds maximum allowed artifact slice size");
        }
        out_resp.body.resize(static_cast<std::size_t>(content_length));
        if (content_length > 0u) {
            if (!tls_sock.recv_all(
                    out_resp.body.data(),
                    static_cast<std::size_t>(content_length),
                    err_out)) {
                out_resp.err = err_out;
                return false;
            }
        }
    } else if (out_resp.status_code != 204u && out_resp.status_code != 304u) {
        uint8_t byte = 0;
        std::string read_err;
        while (out_resp.body.size() < kMaxArtifactSliceBytes) {
            if (!tls_sock.recv_all(&byte, 1u, read_err)) {
                if (read_err == "peer closed TLS connection") {
                    break;
                }
                return fail(read_err);
            }
            out_resp.body.push_back(byte);
        }
        if (out_resp.body.size() >= kMaxArtifactSliceBytes) {
            return fail("EOF-delimited HTTP body exceeded maximum allowed artifact slice size");
        }
    }

    tls_sock.close();
    return true;
}

bool ArtifactMtlsClient::fetch_and_install_global_tensor(
    ArtifactCacheManager& cache,
    const std::string& model_id,
    const std::string& tensor_name,
    const std::string& path,
    uint64_t offset,
    uint64_t length,
    const std::string& expected_sha256,
    std::string& err_out) const {
    err_out.clear();

    if (length == 0u) {
        err_out = "tensor length must be non-zero";
        return false;
    }
    if (offset > std::numeric_limits<uint64_t>::max() - (length - 1u)) {
        err_out = "tensor byte range overflow";
        return false;
    }

    ArtifactRangeResponse resp;
    const std::pair<uint64_t, uint64_t> range{offset, offset + length - 1u};
    if (!fetch_bytes(path, range, resp, err_out)) {
        return false;
    }

    if (resp.status_code != 200u && resp.status_code != 206u) {
        err_out = "unexpected HTTP status " + std::to_string(resp.status_code) +
                  " fetching '" + path + "'";
        return false;
    }

    if (resp.body.size() != static_cast<std::size_t>(length)) {
        err_out = "fetched byte count mismatch: expected " + std::to_string(length) +
                  ", got " + std::to_string(resp.body.size());
        return false;
    }

    return cache.install_global_tensor(
        model_id,
        tensor_name,
        resp.body,
        expected_sha256,
        err_out);
}

} // namespace gpumesh
