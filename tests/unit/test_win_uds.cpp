#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <afunix.h>
#include <process.h>
#else
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace {

#ifdef _WIN32
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;

void close_socket(SocketHandle s) noexcept {
    if (s != INVALID_SOCKET) {
        closesocket(s);
    }
}

struct WinsockGuard {
    bool initialized = false;
    WinsockGuard() noexcept {
        WSADATA wsa{};
        initialized = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WinsockGuard() {
        if (initialized) {
            WSACleanup();
        }
    }
};

int current_pid() noexcept {
    return _getpid();
}
#else
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;

void close_socket(SocketHandle s) noexcept {
    if (s >= 0) {
        close(s);
    }
}

struct WinsockGuard {
    bool initialized = true;
};

int current_pid() noexcept {
    return static_cast<int>(getpid());
}
#endif

bool send_all(SocketHandle sock, const uint8_t* data, std::size_t len) noexcept {
    std::size_t sent_total = 0;
    while (sent_total < len) {
#ifdef _WIN32
        const int chunk = static_cast<int>(len - sent_total);
        const int rc = send(sock, reinterpret_cast<const char*>(data + sent_total), chunk, 0);
        if (rc == SOCKET_ERROR || rc <= 0) {
            return false;
        }
        sent_total += static_cast<std::size_t>(rc);
#else
        const ssize_t rc = send(sock, data + sent_total, len - sent_total, 0);
        if (rc <= 0) {
            return false;
        }
        sent_total += static_cast<std::size_t>(rc);
#endif
    }
    return true;
}

bool recv_all(SocketHandle sock, uint8_t* data, std::size_t len) noexcept {
    std::size_t recvd_total = 0;
    while (recvd_total < len) {
#ifdef _WIN32
        const int chunk = static_cast<int>(len - recvd_total);
        const int rc = recv(sock, reinterpret_cast<char*>(data + recvd_total), chunk, 0);
        if (rc == SOCKET_ERROR || rc <= 0) {
            return false;
        }
        recvd_total += static_cast<std::size_t>(rc);
#else
        const ssize_t rc = recv(sock, data + recvd_total, len - recvd_total, 0);
        if (rc <= 0) {
            return false;
        }
        recvd_total += static_cast<std::size_t>(rc);
#endif
    }
    return true;
}

void write_le_u32(uint8_t* dst, uint32_t value) noexcept {
    dst[0] = static_cast<uint8_t>(value & 0xFFu);
    dst[1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((value >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((value >> 24) & 0xFFu);
}

uint32_t read_le_u32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

} // namespace

int main() {
    WinsockGuard wsa_guard;
    if (!wsa_guard.initialized) {
        std::cerr << "[FAIL] WSAStartup failed\n";
        return 1;
    }

    const std::filesystem::path sock_path =
        std::filesystem::current_path() /
        ("gpumesh_win_uds_" + std::to_string(current_pid()) + ".sock");
    const std::string sock_path_str = sock_path.string();

    sockaddr_un addr{};
    if (sock_path_str.size() >= sizeof(addr.sun_path)) {
        std::cerr << "[FAIL] Socket path exceeds sun_path limit: " << sock_path_str << '\n';
        return 1;
    }
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_path_str.data(), sock_path_str.size());
    addr.sun_path[sock_path_str.size()] = '\0';

    std::error_code ec;
    std::filesystem::remove(sock_path, ec);

    // 256-bit (32-byte) launch token
    std::array<uint8_t, 32> expected_token{};
    for (std::size_t i = 0; i < expected_token.size(); ++i) {
        expected_token[i] = static_cast<uint8_t>(0xA5u ^ static_cast<uint8_t>(i * 7u));
    }

    std::promise<bool> server_ready_promise;
    std::future<bool> server_ready = server_ready_promise.get_future();
    bool server_ok = false;
    int server_err = 0;
    const char* server_stage = "none";

    std::thread server_thread([&]() {
        SocketHandle listen_sock = socket(AF_UNIX, SOCK_STREAM, 0);
        if (listen_sock == kInvalidSocket) {
#ifdef _WIN32
            server_err = WSAGetLastError();
#endif
            server_stage = "socket";
            server_ready_promise.set_value(false);
            return;
        }

        if (bind(listen_sock,
                 reinterpret_cast<const sockaddr*>(&addr),
                 static_cast<int>(sizeof(addr))) != 0) {
#ifdef _WIN32
            server_err = WSAGetLastError();
#endif
            server_stage = "bind";
            close_socket(listen_sock);
            server_ready_promise.set_value(false);
            return;
        }

        if (listen(listen_sock, 4) != 0) {
#ifdef _WIN32
            server_err = WSAGetLastError();
#endif
            server_stage = "listen";
            close_socket(listen_sock);
            server_ready_promise.set_value(false);
            return;
        }

        server_ready_promise.set_value(true);

        SocketHandle client_sock = accept(listen_sock, nullptr, nullptr);
        if (client_sock == kInvalidSocket) {
            close_socket(listen_sock);
            return;
        }

        std::array<uint8_t, 32> rx_token{};
        std::array<uint8_t, 4> rx_len_buf{};
        if (!recv_all(client_sock, rx_token.data(), rx_token.size()) ||
            !recv_all(client_sock, rx_len_buf.data(), rx_len_buf.size())) {
            close_socket(client_sock);
            close_socket(listen_sock);
            return;
        }

        if (rx_token != expected_token) {
            close_socket(client_sock);
            close_socket(listen_sock);
            return;
        }

        const uint32_t req_len = read_le_u32(rx_len_buf.data());
        if (req_len == 0u || req_len > 4096u) {
            close_socket(client_sock);
            close_socket(listen_sock);
            return;
        }

        std::vector<uint8_t> req_payload(req_len);
        if (!recv_all(client_sock, req_payload.data(), req_payload.size())) {
            close_socket(client_sock);
            close_socket(listen_sock);
            return;
        }

        std::array<uint8_t, 4> tx_len_buf{};
        write_le_u32(tx_len_buf.data(), req_len);
        if (send_all(client_sock, tx_len_buf.data(), tx_len_buf.size()) &&
            send_all(client_sock, req_payload.data(), req_payload.size())) {
            server_ok = true;
        }

        close_socket(client_sock);
        close_socket(listen_sock);
    });

    if (!server_ready.get()) {
        server_thread.join();
        std::filesystem::remove(sock_path, ec);
        std::cerr << "[FAIL] AF_UNIX server failed at " << server_stage
                  << " (err=" << server_err << ") on " << sock_path_str << '\n';
        return 1;
    }

    SocketHandle client_sock = socket(AF_UNIX, SOCK_STREAM, 0);
    if (client_sock == kInvalidSocket) {
        server_thread.join();
        std::filesystem::remove(sock_path, ec);
        std::cerr << "[FAIL] Client AF_UNIX socket creation failed\n";
        return 1;
    }

    if (connect(client_sock,
                reinterpret_cast<const sockaddr*>(&addr),
                static_cast<int>(sizeof(addr))) != 0) {
        close_socket(client_sock);
        server_thread.join();
        std::filesystem::remove(sock_path, ec);
        std::cerr << "[FAIL] Client AF_UNIX connect failed\n";
        return 1;
    }

    const std::string message = "gpumesh-v2.1-worker-hello";
    std::array<uint8_t, 4> tx_len_buf{};
    write_le_u32(tx_len_buf.data(), static_cast<uint32_t>(message.size()));

    const bool sent =
        send_all(client_sock, expected_token.data(), expected_token.size()) &&
        send_all(client_sock, tx_len_buf.data(), tx_len_buf.size()) &&
        send_all(client_sock,
                 reinterpret_cast<const uint8_t*>(message.data()),
                 message.size());

    std::array<uint8_t, 4> rx_len_buf{};
    std::vector<uint8_t> rx_payload;
    bool recvd = false;
    if (sent && recv_all(client_sock, rx_len_buf.data(), rx_len_buf.size())) {
        const uint32_t resp_len = read_le_u32(rx_len_buf.data());
        if (resp_len == message.size()) {
            rx_payload.resize(resp_len);
            recvd = recv_all(client_sock, rx_payload.data(), rx_payload.size());
        }
    }

    close_socket(client_sock);
    server_thread.join();
    std::filesystem::remove(sock_path, ec);

    const std::string echoed(rx_payload.begin(), rx_payload.end());
    if (!server_ok || !sent || !recvd || echoed != message) {
        std::cerr << "[FAIL] AF_UNIX bidirectional IPC verification failed\n";
        return 1;
    }

    if (std::filesystem::exists(sock_path, ec)) {
        std::cerr << "[FAIL] Failed to unlink .sock file: " << sock_path_str << '\n';
        return 1;
    }

    std::cout << "[PASS] Windows AF_UNIX UDS qualified (256-bit launch token + bidirectional IPC)\n";
    return 0;
}
