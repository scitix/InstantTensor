#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace instanttensor {

using ControlPacket = std::array<int64_t, 9>;

// Ranks are communicator-local. The fixed header keeps the first claim ID
// inline; only a multi-tensor response appends more int64 IDs.
enum ControlKind {
    TENSOR_CLAIM_REQUEST = 1, TENSOR_CLAIM_RESPONSE,
    TRANSFER_REQUEST, TRANSFER_MSN_REQUEST, TRANSFER_MSN_GRANT,
    RANK_DONE, FINISHED, FAILED, SHUTDOWN, TRANSFER_READY, TRANSFER_WRITTEN
};
struct ControlMessage {
    int64_t kind, tensor_id, source_rank, destination_rank, origin_rank, buffer_phase;
    int64_t source_msn, destination_msn, global_msn;
    // READY and WRITTEN reuse the unused MSN slots on the wire.
    int64_t peer_sequence = 0, destination_offset = 0;
    int64_t claim_bytes = 0;
    std::vector<int64_t> claimed_tensor_ids{};

    static ControlMessage claim_response(int source, int destination, std::vector<int64_t> ids) {
        ControlMessage response{TENSOR_CLAIM_RESPONSE, ids.empty() ? -1 : ids.front(), source, destination};
        response.claimed_tensor_ids = std::move(ids);
        return response;
    }

    ControlPacket pack() const {
        if (this->kind == TENSOR_CLAIM_REQUEST)
            return {this->kind, 0, this->source_rank, this->destination_rank, this->claim_bytes};
        if (this->kind == TENSOR_CLAIM_RESPONSE)
            return {this->kind, this->tensor_id, this->source_rank, this->destination_rank,
                    static_cast<int64_t>(this->claimed_tensor_ids.size())};
        return {this->kind, this->tensor_id, this->source_rank, this->destination_rank,
                this->origin_rank, this->buffer_phase,
                this->uses_peer_fields() ? this->peer_sequence : this->source_msn,
                this->uses_peer_fields() ? this->destination_offset : this->destination_msn,
                this->global_msn};
    }
    static ControlMessage unpack(const ControlPacket &packet, size_t max_claim_count) {
        const auto &[kind, id, src, dst, origin, phase, first, second, global] = packet;
        // Claims reuse the origin slot for the request budget or response count.
        if (kind == TENSOR_CLAIM_REQUEST) {
            ControlMessage request{kind, id, src, dst};
            request.claim_bytes = origin;
            return request;
        }
        if (kind == TENSOR_CLAIM_RESPONSE) {
            int64_t count = origin;
            if (count < 0 || size_t(count) > max_claim_count || (count == 0 ? id != -1 : id < 0))
                throw std::runtime_error("Invalid TCP claim response length");
            ControlMessage response{kind, id, src, dst};
            if (count) {
                response.claimed_tensor_ids.resize(count);
                response.claimed_tensor_ids.front() = id;
            }
            return response;
        }
        ControlMessage message{kind, id, src, dst, origin, phase, 0, 0, global};
        if (message.uses_peer_fields()) {
            message.peer_sequence = first;
            message.destination_offset = second;
        } else {
            message.source_msn = first;
            message.destination_msn = second;
        }
        return message;
    }
    bool uses_peer_fields() const {
        return this->kind == TRANSFER_READY || this->kind == TRANSFER_WRITTEN;
    }
};
struct RoutedControlMessage { int peer_rank; ControlMessage message; };

} // namespace instanttensor
