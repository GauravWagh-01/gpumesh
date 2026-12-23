#include "gpumesh/node_identity.hpp"

#include <array>
#include <cctype>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include <openssl/bio.h>
#include <openssl/crypto.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace gpumesh::daemon {

namespace {

struct BioDeleter {
    void operator()(BIO* b) const noexcept { BIO_free_all(b); }
};
struct EvpPkeyDeleter {
    void operator()(EVP_PKEY* k) const noexcept { EVP_PKEY_free(k); }
};
struct EvpPkeyCtxDeleter {
    void operator()(EVP_PKEY_CTX* c) const noexcept { EVP_PKEY_CTX_free(c); }
};
struct X509ReqDeleter {
    void operator()(X509_REQ* r) const noexcept { X509_REQ_free(r); }
};
struct X509Deleter {
    void operator()(X509* x) const noexcept { X509_free(x); }
};
struct X509ExtDeleter {
    void operator()(X509_EXTENSION* e) const noexcept { X509_EXTENSION_free(e); }
};

using BioPtr = std::unique_ptr<BIO, BioDeleter>;
using EvpPkeyPtr = std::unique_ptr<EVP_PKEY, EvpPkeyDeleter>;
using EvpPkeyCtxPtr = std::unique_ptr<EVP_PKEY_CTX, EvpPkeyCtxDeleter>;
using X509ReqPtr = std::unique_ptr<X509_REQ, X509ReqDeleter>;
using X509Ptr = std::unique_ptr<X509, X509Deleter>;
using X509ExtPtr = std::unique_ptr<X509_EXTENSION, X509ExtDeleter>;

[[nodiscard]] std::string openssl_last_error() {
    const unsigned long err = ERR_get_error();
    if (err == 0ul) {
        return "unknown OpenSSL error";
    }
    char buf[256] = {};
    ERR_error_string_n(err, buf, sizeof(buf));
    return std::string(buf);
}

[[nodiscard]] std::string bio_to_string(BIO* bio) {
    BUF_MEM* mem = nullptr;
    BIO_get_mem_ptr(bio, &mem);
    if (mem == nullptr || mem->data == nullptr || mem->length == 0u) {
        throw std::runtime_error("failed to read OpenSSL memory BIO");
    }
    return std::string(mem->data, mem->length);
}

[[nodiscard]] bool write_text_file(
    const std::filesystem::path& path,
    std::string_view content,
    std::string& err_out) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        err_out = "failed to open file for writing: " + path.string();
        return false;
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
    if (!out.good()) {
        err_out = "failed to write file: " + path.string();
        return false;
    }
    return true;
}

[[nodiscard]] bool read_text_file(
    const std::filesystem::path& path,
    std::string& out_content,
    std::string& err_out) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        err_out = "failed to open file for reading: " + path.string();
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (!in.good() && !in.eof()) {
        err_out = "failed to read file: " + path.string();
        return false;
    }
    out_content = ss.str();
    return true;
}

} // namespace

NodeCsrBundle generate_ecdsa_p256_csr(
    std::string_view node_name,
    std::string_view spiffe_or_cn) {
    if (node_name.empty() && spiffe_or_cn.empty()) {
        throw std::invalid_argument("node_name and spiffe_or_cn cannot both be empty");
    }

    EvpPkeyCtxPtr pctx(EVP_PKEY_CTX_new_id(EVP_PKEY_EC, nullptr));
    if (!pctx) {
        throw std::runtime_error("EVP_PKEY_CTX_new_id failed: " + openssl_last_error());
    }
    if (EVP_PKEY_keygen_init(pctx.get()) <= 0) {
        throw std::runtime_error("EVP_PKEY_keygen_init failed: " + openssl_last_error());
    }
    if (EVP_PKEY_CTX_set_ec_paramgen_curve_nid(pctx.get(), NID_X9_62_prime256v1) <= 0) {
        throw std::runtime_error("EVP_PKEY_CTX_set_ec_paramgen_curve_nid failed: " + openssl_last_error());
    }

    EVP_PKEY* raw_key = nullptr;
    if (EVP_PKEY_keygen(pctx.get(), &raw_key) <= 0 || raw_key == nullptr) {
        throw std::runtime_error("EVP_PKEY_keygen failed: " + openssl_last_error());
    }
    EvpPkeyPtr pkey(raw_key);

    X509ReqPtr req(X509_REQ_new());
    if (!req) {
        throw std::runtime_error("X509_REQ_new failed: " + openssl_last_error());
    }
    if (X509_REQ_set_version(req.get(), 0L) != 1) {
        throw std::runtime_error("X509_REQ_set_version failed: " + openssl_last_error());
    }

    const bool has_uri = (spiffe_or_cn.find("://") != std::string_view::npos);
    const std::string cn_value = has_uri
        ? std::string(node_name.empty() ? spiffe_or_cn : node_name)
        : std::string(spiffe_or_cn.empty() ? node_name : spiffe_or_cn);

    X509_NAME* subject = X509_REQ_get_subject_name(req.get());
    if (subject == nullptr) {
        throw std::runtime_error("X509_REQ_get_subject_name failed");
    }
    if (X509_NAME_add_entry_by_txt(
            subject,
            "CN",
            MBSTRING_UTF8,
            reinterpret_cast<const unsigned char*>(cn_value.data()),
            static_cast<int>(cn_value.size()),
            -1,
            0) != 1) {
        throw std::runtime_error("X509_NAME_add_entry_by_txt(CN) failed: " + openssl_last_error());
    }

    if (has_uri) {
        STACK_OF(X509_EXTENSION)* exts = sk_X509_EXTENSION_new_null();
        if (exts == nullptr) {
            throw std::runtime_error("sk_X509_EXTENSION_new_null failed");
        }
        const std::string san_value = "URI:" + std::string(spiffe_or_cn);
        X509ExtPtr san_ext(X509V3_EXT_conf_nid(
            nullptr,
            nullptr,
            NID_subject_alt_name,
            san_value.c_str()));
        if (!san_ext) {
            sk_X509_EXTENSION_pop_free(exts, X509_EXTENSION_free);
            throw std::runtime_error("X509V3_EXT_conf_nid(SAN) failed: " + openssl_last_error());
        }
        sk_X509_EXTENSION_push(exts, san_ext.release());
        const int add_rc = X509_REQ_add_extensions(req.get(), exts);
        sk_X509_EXTENSION_pop_free(exts, X509_EXTENSION_free);
        if (add_rc != 1) {
            throw std::runtime_error("X509_REQ_add_extensions failed: " + openssl_last_error());
        }
    }

    if (X509_REQ_set_pubkey(req.get(), pkey.get()) != 1) {
        throw std::runtime_error("X509_REQ_set_pubkey failed: " + openssl_last_error());
    }
    if (X509_REQ_sign(req.get(), pkey.get(), EVP_sha256()) <= 0) {
        throw std::runtime_error("X509_REQ_sign failed: " + openssl_last_error());
    }

    BioPtr key_bio(BIO_new(BIO_s_mem()));
    BioPtr csr_bio(BIO_new(BIO_s_mem()));
    if (!key_bio || !csr_bio) {
        throw std::runtime_error("BIO_new(BIO_s_mem) failed");
    }

    if (PEM_write_bio_PrivateKey(
            key_bio.get(),
            pkey.get(),
            nullptr,
            nullptr,
            0,
            nullptr,
            nullptr) != 1) {
        throw std::runtime_error("PEM_write_bio_PrivateKey failed: " + openssl_last_error());
    }
    if (PEM_write_bio_X509_REQ(csr_bio.get(), req.get()) != 1) {
        throw std::runtime_error("PEM_write_bio_X509_REQ failed: " + openssl_last_error());
    }

    NodeCsrBundle bundle{};
    bundle.private_key_pem = bio_to_string(key_bio.get());
    bundle.csr_pem = bio_to_string(csr_bio.get());
    return bundle;
}

std::string cert_sha256_fingerprint_hex(std::string_view cert_pem) {
    if (cert_pem.empty()) {
        throw std::invalid_argument("certificate PEM must not be empty");
    }
    BioPtr bio(BIO_new_mem_buf(cert_pem.data(), static_cast<int>(cert_pem.size())));
    if (!bio) {
        throw std::runtime_error("BIO_new_mem_buf failed");
    }
    X509Ptr cert(PEM_read_bio_X509(bio.get(), nullptr, nullptr, nullptr));
    if (!cert) {
        throw std::runtime_error("PEM_read_bio_X509 failed: " + openssl_last_error());
    }

    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int digest_len = 0;
    if (X509_digest(cert.get(), EVP_sha256(), digest.data(), &digest_len) != 1 ||
        digest_len != 32u) {
        throw std::runtime_error("X509_digest(SHA-256) failed: " + openssl_last_error());
    }

    static constexpr char kHexDigits[] = "0123456789abcdef";
    std::string hex;
    hex.resize(64u);
    for (std::size_t i = 0; i < 32u; ++i) {
        hex[i * 2u] = kHexDigits[(digest[i] >> 4u) & 0x0Fu];
        hex[i * 2u + 1u] = kHexDigits[digest[i] & 0x0Fu];
    }
    return hex;
}

bool verify_ca_pin(
    std::string_view ca_cert_pem,
    std::string_view expected_sha256_hex) noexcept {
    if (expected_sha256_hex.size() != 64u) {
        return false;
    }

    std::string normalized_expected;
    normalized_expected.reserve(64u);
    for (char ch : expected_sha256_hex) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (!std::isxdigit(uch)) {
            return false;
        }
        normalized_expected.push_back(static_cast<char>(std::tolower(uch)));
    }

    try {
        const std::string actual = cert_sha256_fingerprint_hex(ca_cert_pem);
        if (actual.size() != 64u) {
            return false;
        }
        return CRYPTO_memcmp(actual.data(), normalized_expected.data(), 64u) == 0;
    } catch (...) {
        return false;
    }
}

bool save_identity_files(
    const std::filesystem::path& dir,
    std::string_view key_pem,
    std::string_view cert_pem,
    std::string_view ca_pem,
    std::string& err_out) {
    err_out.clear();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        err_out = "failed to create identity directory: " + ec.message();
        return false;
    }

#ifndef _WIN32
    ::chmod(dir.c_str(), 0700);
#endif

    const std::filesystem::path key_path = dir / "node.key.pem";
    const std::filesystem::path cert_path = dir / "node.crt.pem";
    const std::filesystem::path ca_path = dir / "ca.crt.pem";

    if (!write_text_file(key_path, key_pem, err_out)) {
        return false;
    }
#ifndef _WIN32
    ::chmod(key_path.c_str(), 0600);
#endif
    if (!write_text_file(cert_path, cert_pem, err_out)) {
        return false;
    }
    if (!write_text_file(ca_path, ca_pem, err_out)) {
        return false;
    }
    return true;
}

bool load_identity_files(
    const std::filesystem::path& dir,
    NodeIdentityFiles& out_files,
    std::string& err_out) {
    err_out.clear();
    NodeIdentityFiles loaded{};
    if (!read_text_file(dir / "node.key.pem", loaded.private_key_pem, err_out)) {
        return false;
    }
    if (!read_text_file(dir / "node.crt.pem", loaded.certificate_pem, err_out)) {
        return false;
    }
    if (!read_text_file(dir / "ca.crt.pem", loaded.ca_certificate_pem, err_out)) {
        return false;
    }
    out_files = std::move(loaded);
    return true;
}

} // namespace gpumesh::daemon
