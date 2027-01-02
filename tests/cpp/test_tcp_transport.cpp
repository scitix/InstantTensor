#include <instant_tensor/pipeline/tcp_transport.hpp>
#include <cassert>
#include <numeric>
#include <thread>

using namespace instanttensor;

constexpr int64_t magic = -123456789;
using Hello = std::array<int64_t, 2>;

struct Listener {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    sockaddr_in address{};
    std::string ip;

    explicit Listener(std::string ip = "127.0.0.1") : ip(std::move(ip)) {
        this->address.sin_family = AF_INET;
        assert(inet_pton(AF_INET, this->ip.c_str(), &this->address.sin_addr) == 1);
        socklen_t length = sizeof(this->address);
        assert(bind(this->fd, reinterpret_cast<sockaddr*>(&this->address), length) == 0);
        assert(getsockname(this->fd, reinterpret_cast<sockaddr*>(&this->address), &length) == 0);
        assert(listen(this->fd, 8) == 0);
    }
    ~Listener() { close(this->fd); }
    TCPEndpoint endpoint() const { return {this->ip, ntohs(this->address.sin_port)}; }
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
    Listener local("127.0.0.2"), delayed, fast, unused;
    std::vector<TCPEndpoint> endpoints{local.endpoint(), delayed.endpoint(), fast.endpoint(), unused.endpoint()};
    ControlOutbox outbox(true);
    Channel<ControlMessage> inbox;
    TCPTransport transport(0, local.fd, magic, endpoints, nullptr, 32768);
    std::vector<int> dst_ranks;
    std::thread worker([&] { dst_ranks = transport.run(outbox, inbox, [](int) { assert(false); }, 0); });

    // The first peer delays its handshake. Its FIFO must not stall the second.
    constexpr int count = 4096;
    for (int id = 0; id < count; ++id) outbox.push({1, {TRANSFER_REQUEST, id, 0, 1}});
    outbox.push({2, {TRANSFER_REQUEST, count, 0, 2}});
    int from_fast = fast.accept_sender();
    // Rank 0 advertises 127.0.0.2 but Linux chooses the source for the
    // connection to rank 2. The handshake identifies the sender by rank.
    sockaddr_in sender{};
    socklen_t length = sizeof(sender);
    assert(getpeername(from_fast, reinterpret_cast<sockaddr*>(&sender), &length) == 0);
    assert(sender.sin_addr.s_addr != local.address.sin_addr.s_addr);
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
    assert((dst_ranks == std::vector<int>{1, 2}));
    assert(accept(unused.fd, nullptr, nullptr) < 0 && errno == EAGAIN);
    for (int fd : {from_fast, from_delayed, to_local}) close(fd);
}

static void test_claim_frames() {
    Listener local, remote;
    std::vector<TCPEndpoint> endpoints{local.endpoint(), remote.endpoint()};
    ControlOutbox outbox(true);
    Channel<ControlMessage> inbox;
    std::vector<int64_t> ids(32768);
    std::iota(ids.begin(), ids.end(), 0);
    TCPTransport transport(0, local.fd, magic, endpoints, nullptr, ids.size());
    std::thread worker([&] { transport.run(outbox, inbox, [](int) { assert(false); }, 0); });

    int sender = local.dial();
    write_record(sender, Hello{magic, 1});
    assert((read_record<Hello>(sender) == Hello{magic, 0}));
    // Pause in the middle of the first ID while the opposite direction progresses.
    write_record(sender, ControlMessage::claim_response(1, 0, {8, 3, 7}).pack());
    int64_t payload[] = {8, 3, 7};
    auto bytes = reinterpret_cast<const char*>(payload);
    assert(write(sender, bytes, 5) == 5);

    // Queue enough variable-length frames to back up the sender's socket.
    constexpr int frames = 24;
    for (int i = 0; i < frames; ++i) outbox.push({1, ControlMessage::claim_response(0, 1, ids)});
    outbox.push({1, ControlMessage::claim_response(0, 1, {9})});
    outbox.push({1, ControlMessage::claim_response(0, 1, {})});
    int receiver = remote.accept_sender();
    assert((read_record<Hello>(receiver) == Hello{magic, 0}));
    write_record(receiver, Hello{magic, 1});
    auto header = read_record<ControlPacket>(receiver);
    ControlMessage message;
    assert(!inbox.pop(message));
    constexpr size_t rest = sizeof(payload) - 5;
    assert(write(sender, bytes + 5, rest) == rest);
    write_record(sender, ControlMessage::claim_response(1, 0, {9}).pack());
    using SingleID = std::array<int64_t, 1>;
    write_record(sender, SingleID{9});
    write_record(sender, ControlMessage::claim_response(1, 0, {}).pack());
    for (std::vector<int64_t> expected : std::vector<std::vector<int64_t>>{{8, 3, 7}, {9}, {}}) {
        while (!inbox.pop(message)) std::this_thread::yield();
        assert(message.kind == TENSOR_CLAIM_RESPONSE && message.tensor_id == -1);
        assert(message.claimed_tensor_ids == expected);
    }
    write_record(sender, ControlMessage{SHUTDOWN}.pack());
    outbox.push({-1, {SHUTDOWN}});
    std::vector<int64_t> received_ids(ids.size());
    size_t length = received_ids.size() * sizeof(int64_t);
    for (int i = 0; i < frames; ++i) {
        if (i) header = read_record<ControlPacket>(receiver);
        assert(header[0] == TENSOR_CLAIM_RESPONSE && header[1] == -1 && header[4] == ids.size());
        assert(recv(receiver, received_ids.data(), length, MSG_WAITALL) == length);
        assert(received_ids == ids);
    }
    auto single = read_record<ControlPacket>(receiver);
    assert(single[0] == TENSOR_CLAIM_RESPONSE && single[1] == -1 && single[4] == 1);
    assert(read_record<SingleID>(receiver)[0] == 9);
    auto empty = read_record<ControlPacket>(receiver);
    assert(empty[0] == TENSOR_CLAIM_RESPONSE && empty[1] == -1 && empty[4] == 0);
    assert(read_record<ControlPacket>(receiver)[0] == SHUTDOWN);
    worker.join();
    close(sender);
    close(receiver);

    // Reject an oversized header before allocating or waiting for a suffix.
    try {
        ControlMessage::unpack(header, ids.size() - 1);
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()).find("claim response length") != std::string::npos);
    }
    // Accepting a legacy inline ID would consume the start of the next frame.
    single[1] = 9;
    try {
        ControlMessage::unpack(single, ids.size());
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()).find("inline tensor ID") != std::string::npos);
    }
}

static void test_remote_failure() {
    Listener local, remote;
    std::vector<TCPEndpoint> endpoints{local.endpoint(), remote.endpoint()};
    ControlOutbox outbox(true);
    Channel<ControlMessage> inbox;
    TCPTransport transport(0, local.fd, magic, endpoints, nullptr, 0);
    int sender = local.dial();
    write_record(sender, Hello{magic, 1});
    write_record(sender, ControlMessage{FAILED, 0, 1}.pack());

    // No coordinator consumes the inbox. The TCP worker must report the
    // failed peer immediately, before the local terminal record is queued.
    std::vector<int> failures;
    transport.run(outbox, inbox, [&](int rank) {
        failures.push_back(rank);
        if (rank == 1) outbox.push({-1, {FAILED, 0, 0}});
    }, 0);
    assert((failures == std::vector<int>{1, 0}));
    close(sender);
}

static void test_disconnect() {
    Listener local, remote;
    std::vector<TCPEndpoint> endpoints{local.endpoint(), remote.endpoint()};
    ControlOutbox outbox(true);
    Channel<ControlMessage> inbox;
    TCPTransport transport(0, local.fd, magic, endpoints, nullptr, 32768);
    std::thread sender([&] {
        int fd = local.dial();
        write_record(fd, Hello{magic, 1});
        read_record<Hello>(fd);
        close(fd);
    });
    try {
        transport.run(outbox, inbox, [](int) {}, 0);
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()).find("disconnected") != std::string::npos);
    }
    sender.join();
}

static void test_transfer_packets() {
    ControlMessage grant{TRANSFER_MSN_GRANT, 42, 1, 2};
    grant.transfer_msn_grant.msn = {11, 5, 7, 1};
    auto decoded = ControlMessage::unpack(grant.pack(), 0);
    const auto &msn = decoded.transfer_msn_grant.msn;
    assert(msn.source == 5 && msn.destination == 7 && msn.global == 11 && msn.comm_index == 1);
    ControlMessage put{TRANSFER_READY, 42, 1, 2};
    put.transfer_ready.destination_offset = 4096;
    assert(ControlMessage::unpack(put.pack(), 0).transfer_ready.destination_offset == 4096);
    ControlMessage written{TRANSFER_WRITTEN, 42, 1, 2};
    assert((written.pack() == ControlPacket{TRANSFER_WRITTEN, 42, 1, 2, 0, 0, 0}));
    written.transfer_written.peer_sequence = 9;
    assert((written.pack() == ControlPacket{TRANSFER_WRITTEN, 42, 1, 2, 9, 0, 0}));
    assert(ControlMessage::unpack(written.pack(), 0).transfer_written.peer_sequence == 9);
}

int main() {
    test_transfer_packets();
    test_lazy_connections();
    test_claim_frames();
    test_remote_failure();
    test_disconnect();
}
