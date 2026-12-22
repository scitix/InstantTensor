#include <instant_tensor/pipeline/tcp_transport.hpp>
#include <cassert>
#include <thread>

using namespace instanttensor;

constexpr int64_t magic = -123456789;
using Hello = std::array<int64_t, 2>;

struct Listener {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    sockaddr_in address{};

    Listener() {
        this->address.sin_family = AF_INET;
        this->address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t length = sizeof(this->address);
        assert(bind(this->fd, reinterpret_cast<sockaddr*>(&this->address), length) == 0);
        assert(getsockname(this->fd, reinterpret_cast<sockaddr*>(&this->address), &length) == 0);
        assert(listen(this->fd, 8) == 0);
    }
    ~Listener() { close(this->fd); }
    TCPEndpoint endpoint() const { return {"127.0.0.1", ntohs(this->address.sin_port)}; }
    int dial() {
        int client = socket(AF_INET, SOCK_STREAM, 0);
        assert(connect(client, reinterpret_cast<sockaddr*>(&this->address), sizeof(this->address)) == 0);
        return client;
    }
    int accept_sender() {
        for (;;) {
            int client = accept(this->fd, nullptr, nullptr);
            if (client >= 0) return client;
            assert(errno == EAGAIN);
            std::this_thread::yield();
        }
    }
};

template<class Record>
static Record read_record(int fd) {
    Record record;
    assert(recv(fd, record.data(), sizeof(record), MSG_WAITALL) == sizeof(record));
    return record;
}

template<class Record>
static void write_record(int fd, const Record &record) {
    assert(send(fd, record.data(), sizeof(record), MSG_NOSIGNAL) == sizeof(record));
}

static void test_lazy_connections() {
    Listener local, delayed, fast, unused;
    std::vector<TCPEndpoint> endpoints{local.endpoint(), delayed.endpoint(), fast.endpoint(), unused.endpoint()};
    ControlOutbox outbox(true);
    Channel<ControlMessage> inbox;
    TCPTransport transport(0, local.fd, magic, endpoints, nullptr);
    std::vector<int> destinations;
    std::thread worker([&] { destinations = transport.run(outbox, inbox, [] { assert(false); }, 0); });

    // The first peer delays its handshake. Its FIFO must not stall the second.
    constexpr int count = 4096;
    for (int id = 0; id < count; ++id) outbox.push({1, {TRANSFER_REQUEST, id, 0, 1}});
    outbox.push({2, {TRANSFER_REQUEST, count, 0, 2}});
    int from_fast = fast.accept_sender();
    assert((read_record<Hello>(from_fast) == Hello{magic, 0}));
    write_record(from_fast, Hello{magic, 2});
    assert(read_record<ControlPacket>(from_fast)[1] == count);

    // Ignore an unrelated session. Reverse traffic gets a separate connection.
    int wrong = local.dial();
    write_record(wrong, Hello{magic + 1, 1});
    char byte;
    assert(recv(wrong, &byte, 1, 0) == 0);
    close(wrong);
    int to_local = local.dial();
    write_record(to_local, Hello{magic, 1});
    assert((read_record<Hello>(to_local) == Hello{magic, 0}));
    auto packet = ControlMessage{TRANSFER_REQUEST, 99, 1, 0}.pack();
    const auto *bytes = reinterpret_cast<const char*>(packet.data());
    assert(write(to_local, bytes, 11) == 11);

    int from_delayed = delayed.accept_sender();
    assert((read_record<Hello>(from_delayed) == Hello{magic, 0}));
    write_record(from_delayed, Hello{magic, 1});
    assert(read_record<ControlPacket>(from_delayed)[1] == 0);
    assert(write(to_local, bytes + 11, sizeof(packet) - 11) == sizeof(packet) - 11);
    ControlMessage message;
    while (!inbox.pop(message)) std::this_thread::yield();
    assert(message.tensor_id == 99);

    write_record(to_local, ControlMessage{SHUTDOWN}.pack());
    outbox.push({-1, {SHUTDOWN}});
    assert(read_record<ControlPacket>(from_fast)[0] == SHUTDOWN);
    for (int id = 1; id < count; ++id) assert(read_record<ControlPacket>(from_delayed)[1] == id);
    assert(read_record<ControlPacket>(from_delayed)[0] == SHUTDOWN);
    worker.join();
    assert((destinations == std::vector<int>{1, 2}));
    assert(accept(unused.fd, nullptr, nullptr) < 0 && errno == EAGAIN);
    for (int fd : {from_fast, from_delayed, to_local}) close(fd);
}

static void test_disconnect() {
    Listener local, remote;
    std::vector<TCPEndpoint> endpoints{local.endpoint(), remote.endpoint()};
    ControlOutbox outbox(true);
    Channel<ControlMessage> inbox;
    TCPTransport transport(0, local.fd, magic, endpoints, nullptr);
    std::thread sender([&] {
        int fd = local.dial();
        write_record(fd, Hello{magic, 1});
        read_record<Hello>(fd);
        close(fd);
    });
    try {
        transport.run(outbox, inbox, [] {}, 0);
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()).find("disconnected") != std::string::npos);
    }
    sender.join();
}

int main() {
    test_lazy_connections();
    test_disconnect();
}
