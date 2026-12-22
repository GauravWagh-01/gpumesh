#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gpumesh/wire_protocol.hpp"

namespace gpumesh::net {

using SocketHandle = std::uintptr_t;
inline constexpr SocketHandle kInvalidSocket = ~SocketHandle{0};

class SocketRuntime {
public:
    SocketRuntime() noexcept;
    ~SocketRuntime() noexcept;

    SocketRuntime(const SocketRuntime&) = delete;
    SocketRuntime& operator=(const SocketRuntime&) = delete;

    SocketRuntime(SocketRuntime&& other) noexcept;
    SocketRuntime& operator=(SocketRuntime&& other) noexcept;

    [[nodiscard]] bool initialized() const noexcept { return active_; }

private:
    bool active_ = false;
};

class TcpSocket {
public:
    TcpSocket() noexcept = default;
    explicit TcpSocket(SocketHandle handle) noexcept;
    ~TcpSocket() noexcept;

    TcpSocket(const TcpSocket&) = delete;
    TcpSocket& operator=(const TcpSocket&) = delete;

    TcpSocket(TcpSocket&& other) noexcept;
    TcpSocket& operator=(TcpSocket&& other) noexcept;

    [[nodiscard]] bool valid() const noexcept;
    void close() noexcept;

    bool set_nodelay(bool enabled) noexcept;
    bool set_timeouts(uint32_t recv_ms, uint32_t send_ms) noexcept;
    bool set_socket_buffers(uint32_t recv_buf_bytes, uint32_t send_buf_bytes) noexcept;

    bool send_all(const uint8_t* data, std::size_t size) noexcept;
    bool recv_all(uint8_t* data, std::size_t size) noexcept;

    bool send_frame_view(const FrameHeader& header,
                         const uint8_t* payload,
                         std::size_t payload_size) noexcept;
    bool recv_frame_into(FrameHeader& out_header,
                         std::vector<uint8_t>& out_payload,
                         ValidationError& out_error) noexcept;

    bool send_frame(const FrameHeader& header,
                    const std::vector<uint8_t>& payload) noexcept;
    bool recv_frame(FrameHeader& out_header,
                    std::vector<uint8_t>& out_payload,
                    ValidationError& out_error) noexcept;

private:
    SocketRuntime runtime_{};
    std::atomic<SocketHandle> handle_{kInvalidSocket};
};

class TcpServer {
public:
    TcpServer() noexcept = default;
    ~TcpServer() noexcept;

    TcpServer(const TcpServer&) = delete;
    TcpServer& operator=(const TcpServer&) = delete;

    TcpServer(TcpServer&& other) noexcept;
    TcpServer& operator=(TcpServer&& other) noexcept;

    bool bind_and_listen(const std::string& host, uint16_t port, int backlog = 16);
    [[nodiscard]] uint16_t local_port() const noexcept;
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] TcpSocket accept_one(uint32_t timeout_ms) noexcept;
    void close() noexcept;

private:
    SocketRuntime runtime_{};
    std::atomic<SocketHandle> handle_{kInvalidSocket};
    uint16_t local_port_ = 0;
};

class TcpClient {
public:
    [[nodiscard]] static TcpSocket connect(const std::string& host,
                                           uint16_t port,
                                           uint32_t timeout_ms = 3000,
                                           int max_retries = 20,
                                           uint32_t retry_delay_ms = 50);
};

} // namespace gpumesh::net
