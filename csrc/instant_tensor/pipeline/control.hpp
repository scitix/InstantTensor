#pragma once

#include <array>
#include <cstdint>

namespace instanttensor {

using ControlPacket = std::array<int64_t, 9>;

// Ranks are communicator-local, never global IDs. TCP serializes
// these named fields as nine int64 values; pipeline code never indexes a record.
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
    ControlPacket pack() const {
        return {this->kind, this->tensor_id, this->source_rank, this->destination_rank,
                this->origin_rank, this->buffer_phase,
                this->uses_peer_fields() ? this->peer_sequence : this->source_msn,
                this->uses_peer_fields() ? this->destination_offset : this->destination_msn,
                this->global_msn};
    }
    static ControlMessage unpack(const ControlPacket &packet) {
        const auto &[kind, id, src, dst, origin, phase, first, second, global] = packet;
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
