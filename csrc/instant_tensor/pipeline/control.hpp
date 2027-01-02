#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace instanttensor {

// Ranks are communicator-local. Claim responses carry all IDs after the header.
enum ControlKind {
    TENSOR_CLAIM_REQUEST = 1, TENSOR_CLAIM_RESPONSE,
    TRANSFER_REQUEST, TRANSFER_MSN_REQUEST, TRANSFER_MSN_GRANT,
    RANK_DONE, FINISHED, FAILED, SHUTDOWN, TRANSFER_READY, TRANSFER_WRITTEN
};

struct MessageSequence {
    int64_t global, source, destination;
    int64_t comm_index;
};

struct ControlHeader {
    int64_t kind, tensor_id, source_rank, destination_rank;
    union {
        struct { int64_t bytes; } tensor_claim_request;
        struct { int64_t count; } tensor_claim_response;
        struct { int64_t origin_rank, buffer_phase; } transfer_request;
        struct { MessageSequence msn; } transfer_msn_grant;
        struct { int64_t destination_offset; } transfer_ready;
        struct { int64_t peer_sequence; } transfer_written;
        std::array<int64_t, sizeof(MessageSequence) / sizeof(int64_t)> empty;
    };
};

using ControlPacket = std::array<int64_t, sizeof(ControlHeader) / sizeof(int64_t)>;
static_assert(sizeof(ControlHeader) == sizeof(ControlPacket));

struct ControlMessage : ControlHeader {
    std::vector<int64_t> claimed_tensor_ids{};

    // Zero unused words so short messages never send stale payload bytes.
    ControlMessage(int64_t kind = 0, int64_t tensor_id = 0, int64_t source_rank = 0, int64_t destination_rank = 0)
        : ControlHeader{kind, tensor_id, source_rank, destination_rank, {.empty = {}}} {}

    static ControlMessage claim_response(int source, int destination, std::vector<int64_t> ids) {
        ControlMessage response{TENSOR_CLAIM_RESPONSE, -1, source, destination};
        response.tensor_claim_response.count = static_cast<int64_t>(ids.size());
        response.claimed_tensor_ids = std::move(ids);
        return response;
    }

    ControlPacket pack() const {
        return std::bit_cast<ControlPacket>(static_cast<const ControlHeader&>(*this));
    }

    static ControlMessage unpack(const ControlPacket &packet, size_t max_claim_count) {
        ControlHeader header;
        std::memcpy(&header, packet.data(), sizeof(header));
        ControlMessage message;
        static_cast<ControlHeader&>(message) = header;
        if (header.kind == TENSOR_CLAIM_RESPONSE) {
            if (header.tensor_id != -1)
                throw std::runtime_error("Unexpected inline tensor ID in TCP claim response");
            auto count = header.tensor_claim_response.count;
            if (count < 0 || size_t(count) > max_claim_count)
                throw std::runtime_error("Invalid TCP claim response length");
            message.claimed_tensor_ids.resize(count);
        }
        return message;
    }
};
struct RoutedControlMessage { int peer_rank; ControlMessage message; };

} // namespace instanttensor
