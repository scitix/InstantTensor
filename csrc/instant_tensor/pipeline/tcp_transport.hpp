#pragma once

#include <instant_tensor/constants.hpp>

#include <instant_tensor/pipeline/channel.hpp>
#include <instant_tensor/pipeline/control.hpp>
#include <instant_tensor/tracing/recorder.hpp>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <system_error>
#include <unordered_map>
#include <unordered_set>

namespace instanttensor {

// One coordinator produces messages. Coalesce notifications until the
// transport wakes, clears the flag and starts draining the queue.
class ControlOutbox {
    Channel<RoutedControlMessage> messages;
    std::atomic<bool> notified{false};
    int wake_fd;
public:
    explicit ControlOutbox(bool distributed) : wake_fd(distributed ? eventfd(0, EFD_CLOEXEC) : -1) {
        if (distributed && this->wake_fd < 0) throw std::system_error(errno, std::generic_category(), "eventfd");
    }
    ~ControlOutbox() { if (this->wake_fd >= 0) ::close(this->wake_fd); }
    int fd() const { return this->wake_fd; }
    bool pop(RoutedControlMessage &message) { return this->messages.pop(message); }
    void push(RoutedControlMessage message) {
        this->messages.push(std::move(message));
        if (this->notified.exchange(true)) return;
        while (eventfd_write(this->wake_fd, 1) < 0)
            if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "eventfd_write");
    }
    void acknowledge() {
        eventfd_t count;
        while (eventfd_read(this->wake_fd, &count) < 0)
            if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "eventfd_read");
        this->notified.exchange(false);
    }
};

// The caller owns the listener. The transport owns all peer sockets.
// Data flows in one direction per connection, including the terminal record.
// Only the handshake uses both directions.
using TCPEndpoint = std::pair<std::string, int>;

class TCPTransport {
    using Clock = std::chrono::steady_clock;
    enum class Phase { CONNECTING, SEND_HELLO, RECV_HELLO, SEND, RECEIVE };
    struct Frame {
        ControlPacket header{};
        std::vector<int64_t> claim_ids;
    };
    struct Connection {
        int fd, peer;
        bool outgoing;
        Phase phase;
        Clock::time_point deadline = Clock::now() + std::chrono::seconds(TCP_HANDSHAKE_TIMEOUT_SECONDS);
        std::array<int64_t, 2> hello{};
        ControlPacket incoming_header{};
        std::optional<ControlMessage> incoming;
        std::deque<Frame> pending;
        size_t offset = 0;
        int64_t send_start = 0;

        Connection(int fd, int peer)
            : fd(fd), peer(peer), outgoing(peer >= 0),
              phase(this->outgoing ? Phase::CONNECTING : Phase::RECV_HELLO) {}
        Connection(const Connection&) = delete;
        ~Connection() { ::close(this->fd); }
        bool handshaking() const { return this->phase != Phase::SEND && this->phase != Phase::RECEIVE; }
    };

    int rank, listener;
    int64_t magic;
    const std::vector<TCPEndpoint> &endpoints;
    tracing::ControlTrace *trace;
    size_t max_claim_count;
    int poll_fd;
    std::unordered_map<int, Connection> connections_by_socket;
    std::unordered_map<int, int> send_socket_by_dst_rank;
    std::unordered_set<int> sources;
    std::vector<int> dst_ranks;
    int handshakes = 0;
    bool closing = false, failed = false;

    void watch(int operation, int fd, uint32_t events) {
        epoll_event event{};
        event.data.fd = fd;
        event.events = events;
        if (epoll_ctl(this->poll_fd, operation, fd, &event) < 0)
            throw std::system_error(errno, std::generic_category(), "TCP epoll_ctl");
    }

    static sockaddr_storage address(const TCPEndpoint &endpoint) {
        auto &[ip, port] = endpoint;
        sockaddr_storage storage{};
        if (ip.find(':') == std::string::npos) {
            auto &addr = reinterpret_cast<sockaddr_in&>(storage);
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port);
            if (inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) != 1) throw std::invalid_argument("Invalid IPv4 address");
        } else {
            auto &addr = reinterpret_cast<sockaddr_in6&>(storage);
            addr.sin6_family = AF_INET6;
            addr.sin6_port = htons(port);
            if (inet_pton(AF_INET6, ip.c_str(), &addr.sin6_addr) != 1) throw std::invalid_argument("Invalid IPv6 address");
        }
        return storage;
    }

    Connection &add_socket(int fd, int peer) {
        auto &conn = this->connections_by_socket.try_emplace(fd, fd, peer).first->second;
        int enabled = 1;
        if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled)) < 0)
            throw std::system_error(errno, std::generic_category(), "TCP_NODELAY");
        ++this->handshakes;
        this->watch(EPOLL_CTL_ADD, fd, conn.outgoing ? EPOLLOUT : EPOLLIN);
        return conn;
    }

    Connection &sender(int peer) {
        auto existing = this->send_socket_by_dst_rank.find(peer);
        if (existing != this->send_socket_by_dst_rank.end()) return this->connections_by_socket.at(existing->second);
        auto remote = address(this->endpoints.at(peer));
        auto length = remote.ss_family == AF_INET ? sizeof(sockaddr_in) : sizeof(sockaddr_in6);
        int fd = socket(remote.ss_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "TCP socket");
        auto &conn = this->add_socket(fd, peer);
        // Let Linux select the source IP for this destination, as in the route lookup.
        if (connect(fd, reinterpret_cast<sockaddr*>(&remote), length) < 0 && errno != EINPROGRESS)
            throw std::system_error(errno, std::generic_category(), "TCP connect to rank " + std::to_string(peer));
        this->send_socket_by_dst_rank.emplace(peer, fd);
        this->dst_ranks.push_back(peer);
        return conn;
    }

    void accept_connections() {
        for (;;) {
            int fd = accept4(this->listener, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
            if (fd >= 0) this->add_socket(fd, -1);
            else if (errno == EAGAIN || errno == EWOULDBLOCK) return;
            else if (errno != EINTR && errno != ECONNABORTED)
                throw std::system_error(errno, std::generic_category(), "TCP accept");
        }
    }

    // A single byte offset survives short writes, including writes that
    // stop inside the header or any ID in the variable-length suffix.
    static bool progress(Connection &conn, std::span<int64_t> words, bool writing,
                         std::span<int64_t> suffix = {}) {
        auto data = reinterpret_cast<char*>(words.data());
        size_t total = words.size_bytes() + suffix.size_bytes();
        while (conn.offset < total) {
            ssize_t bytes;
            if (!writing) {
                bytes = ::recv(conn.fd, data + conn.offset, total - conn.offset, 0);
            } else if (suffix.empty()) {
                bytes = ::send(conn.fd, data + conn.offset, total - conn.offset, MSG_NOSIGNAL);
            } else {
                size_t header_offset = std::min(conn.offset, words.size_bytes());
                size_t suffix_offset = conn.offset - header_offset;
                iovec parts[] = {{data + header_offset, words.size_bytes() - header_offset},
                                 {reinterpret_cast<char*>(suffix.data()) + suffix_offset, suffix.size_bytes() - suffix_offset}};
                msghdr message{};
                message.msg_iov = parts;
                message.msg_iovlen = 2;
                bytes = ::sendmsg(conn.fd, &message, MSG_NOSIGNAL);
            }
            if (bytes < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) return false;
                throw std::system_error(errno, std::generic_category(), "TCP peer " + std::to_string(conn.peer));
            }
            if (!bytes) throw std::runtime_error("TCP disconnected before SHUTDOWN from rank " + std::to_string(conn.peer));
            conn.offset += bytes;
        }
        conn.offset = 0;
        return true;
    }

    void handshake(Connection &conn) {
        if (conn.phase == Phase::CONNECTING) {
            int error = 0;
            socklen_t length = sizeof(error);
            if (getsockopt(conn.fd, SOL_SOCKET, SO_ERROR, &error, &length) < 0) error = errno;
            if (error) throw std::system_error(error, std::generic_category(), "TCP connect to rank " + std::to_string(conn.peer));
            conn.phase = Phase::SEND_HELLO;
        }
        if (conn.phase == Phase::SEND_HELLO) {
            conn.hello = {this->magic, this->rank};
            if (!progress(conn, conn.hello, true)) return;
            conn.phase = conn.outgoing ? Phase::RECV_HELLO : Phase::RECEIVE;
            this->watch(EPOLL_CTL_MOD, conn.fd, EPOLLIN);
            if (conn.outgoing) return;
            --this->handshakes;
        } else {
            if (!progress(conn, conn.hello, false)) return;
            auto [magic, peer] = conn.hello;
            if (magic != this->magic || peer < 0 || size_t(peer) >= this->endpoints.size() || peer == this->rank ||
                (conn.outgoing && peer != conn.peer))
                throw std::runtime_error("TCP peer rank or session mismatch");
            if (!conn.outgoing && !this->sources.insert(peer).second)
                throw std::runtime_error("Duplicate incoming TCP connection");
            conn.peer = peer;
            conn.phase = conn.outgoing ? Phase::SEND : Phase::SEND_HELLO;
            this->watch(EPOLL_CTL_MOD, conn.fd, EPOLLOUT);
            if (conn.outgoing) --this->handshakes;
        }
    }

    void flush(Connection &conn, bool watching_writes) {
        while (!conn.pending.empty()) {
            auto &frame = conn.pending.front();
            auto &packet = frame.header;
            if (this->trace && !conn.send_start) conn.send_start = tracing::now();
            if (!progress(conn, packet, true, frame.claim_ids)) {
                if (!watching_writes) this->watch(EPOLL_CTL_MOD, conn.fd, EPOLLOUT);
                return;
            }
            if (packet[0] == SHUTDOWN || packet[0] == FAILED) {
                this->send_socket_by_dst_rank.erase(conn.peer);
                this->connections_by_socket.erase(conn.fd);
                return;
            }
            if (this->trace) this->trace->record_send(packet, conn.peer, conn.send_start, tracing::now());
            conn.pending.pop_front();
            conn.send_start = 0;
        }
        // With the queue empty, drop EPOLLOUT to avoid repeated level-triggered
        // wakeups while the socket stays writable. Keep EPOLLIN to detect peer
        // shutdown on this send-only connection. Immediate sends already watch EPOLLIN.
        if (watching_writes) this->watch(EPOLL_CTL_MOD, conn.fd, EPOLLIN);
    }

    void enqueue(Connection &conn, ControlMessage &message) {
        conn.pending.push_back({message.pack(), std::move(message.claimed_tensor_ids)});
        if (conn.phase == Phase::SEND && conn.pending.size() == 1) this->flush(conn, false);
    }

    void receive(Connection &conn, Channel<ControlMessage> &inbox, const std::function<void(int)> &on_failure) {
        // Return to epoll periodically even when a single peer stays readable.
        for (int i = 0; i < TCP_RECEIVE_BATCH_SIZE; ++i) {
            if (!conn.incoming) {
                if (!progress(conn, conn.incoming_header, false)) return;
                conn.incoming = ControlMessage::unpack(conn.incoming_header, this->max_claim_count);
            }
            auto &message = *conn.incoming;
            if (!progress(conn, message.claimed_tensor_ids, false)) return;
            if (message.kind == SHUTDOWN || message.kind == FAILED) {
                if (message.kind == FAILED) on_failure(conn.peer);
                this->connections_by_socket.erase(conn.fd);
                return;
            }
            if (this->trace) this->trace->record_receive(conn.incoming_header, tracing::now());
            inbox.push(std::move(message));
            conn.incoming.reset();
        }
    }

    void drain(ControlOutbox &outbox, const std::function<void(int)> &on_failure) {
        outbox.acknowledge();
        RoutedControlMessage item;
        while (outbox.pop(item)) {
            if (item.message.kind != SHUTDOWN && item.message.kind != FAILED) {
                this->enqueue(this->sender(item.peer_rank), item.message);
                continue;
            }
            // FINISHED follows global drain. No new streams are needed, and
            // each used direction ends behind its own queued control records.
            this->closing = true;
            this->failed = item.message.kind == FAILED;
            this->watch(EPOLL_CTL_DEL, this->listener, 0);
            for (int peer : this->dst_ranks)
                this->enqueue(this->connections_by_socket.at(this->send_socket_by_dst_rank.at(peer)), item.message);
            if (this->failed) on_failure(this->rank);
            return;
        }
    }

public:
    TCPTransport(int rank, int listener, int64_t magic, const std::vector<TCPEndpoint> &endpoints,
                 tracing::ControlTrace *trace, size_t max_claim_count)
        : rank(rank), listener(listener), magic(magic), endpoints(endpoints), trace(trace), max_claim_count(max_claim_count),
          poll_fd(epoll_create1(EPOLL_CLOEXEC)) {
        if (this->poll_fd < 0) throw std::system_error(errno, std::generic_category(), "epoll_create1");
    }
    TCPTransport(const TCPTransport&) = delete;
    ~TCPTransport() { ::close(this->poll_fd); }

    std::vector<int> run(ControlOutbox &outbox, Channel<ControlMessage> &inbox,
                         const std::function<void(int)> &on_failure, int claim_rank) {
        this->watch(EPOLL_CTL_ADD, outbox.fd(), EPOLLIN);
        this->watch(EPOLL_CTL_ADD, this->listener, EPOLLIN);
        // Every non-root coordinator issues an initial claim. Catch ranks
        // that cannot reach the root before they have any socket to fail.
        auto start = Clock::now();
        auto next_timeout_check = start + std::chrono::milliseconds(TCP_TIMEOUT_CHECK_MS);
        epoll_event events[TCP_EPOLL_BATCH_SIZE];
        while (!this->closing || (this->failed ? !this->send_socket_by_dst_rank.empty()
                                              : !this->connections_by_socket.empty())) {
            bool awaiting_claims = !this->closing && this->rank == claim_rank &&
                                   this->sources.size() + 1 < this->endpoints.size();
            int count = epoll_wait(this->poll_fd, events, TCP_EPOLL_BATCH_SIZE,
                                   this->handshakes || awaiting_claims ? TCP_TIMEOUT_CHECK_MS : -1);
            if (count < 0) {
                if (errno == EINTR) continue;
                throw std::system_error(errno, std::generic_category(), "epoll_wait");
            }
            for (int i = 0; i < count; ++i) {
                int fd = events[i].data.fd;
                if (fd == outbox.fd()) this->drain(outbox, on_failure);
                else if (fd == this->listener) {
                    if (!this->closing) this->accept_connections();
                } else {
                    auto it = this->connections_by_socket.find(fd);
                    if (it == this->connections_by_socket.end()) continue;
                    auto &conn = it->second;
                    if (conn.handshaking()) {
                        try {
                            this->handshake(conn);
                        } catch (const std::runtime_error&) {
                            if (conn.outgoing || conn.peer >= 0) throw;
                            // Discard unrelated incoming connections before admission.
                            --this->handshakes;
                            this->connections_by_socket.erase(it);
                        }
                    } else if (!conn.outgoing) this->receive(conn, inbox, on_failure);
                    else if (events[i].events & (EPOLLERR | EPOLLHUP | EPOLLIN))
                        throw std::runtime_error("TCP receiver disconnected on rank " + std::to_string(conn.peer));
                    else this->flush(conn, true);
                }
            }
            if (!this->handshakes && !awaiting_claims) continue;
            auto now = Clock::now();
            if (now < next_timeout_check) continue;
            next_timeout_check = now + std::chrono::milliseconds(TCP_TIMEOUT_CHECK_MS);
            if (awaiting_claims && !this->closing && this->sources.size() + 1 < this->endpoints.size() &&
                now - start > std::chrono::seconds(TCP_INITIAL_CLAIM_TIMEOUT_SECONDS))
                throw std::runtime_error("Timed out waiting for initial TCP connections to the tensor claim rank");
            if (this->handshakes) {
                for (auto it = this->connections_by_socket.begin(); it != this->connections_by_socket.end();) {
                    auto &conn = it->second;
                    if (!conn.handshaking() || conn.deadline > now) {
                        ++it;
                        continue;
                    }
                    if (conn.outgoing || conn.peer >= 0)
                        throw std::runtime_error("TCP handshake timeout for rank " + std::to_string(conn.peer));
                    --this->handshakes;
                    it = this->connections_by_socket.erase(it);
                }
            }
        }
        return std::move(this->dst_ranks);
    }
};

} // namespace instanttensor
