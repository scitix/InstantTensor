#pragma once

#include <instant_tensor/constants.hpp>

#include <instant_tensor/pipeline/control.hpp>
#include <charconv>
#include <string>
#include <vector>

namespace instanttensor::tracing {

// One writer per vector. Convert to the original nested JSON arrays only
// after the transport worker joins, without creating a Python object per packet.
class ControlTrace {
    template<size_t N>
    struct Record {
        ControlPacket packet;
        std::array<int64_t, N> metadata;
    };
    alignas(CACHE_LINE_SIZE) std::vector<Record<3>> sent;
    alignas(CACHE_LINE_SIZE) std::vector<Record<1>> received;

    template<size_t N>
    static std::string serialize(const std::vector<Record<N>> &records) {
        std::string json = "[";
        auto append = [&](int64_t value) {
            char digits[24];
            auto end = std::to_chars(digits, digits + sizeof(digits), value).ptr;
            json.append(digits, end);
        };
        for (const auto &record : records) {
            if (json.size() > 1) json += ',';
            json += "[[";
            for (size_t i = 0; i < record.packet.size(); ++i) {
                if (i) json += ',';
                append(record.packet[i]);
            }
            json += ']';
            for (auto value : record.metadata) {
                json += ',';
                append(value);
            }
            json += ']';
        }
        json += ']';
        return json;
    }

public:
    void record_send(const ControlPacket &packet, int peer, int64_t start, int64_t end) {
        this->sent.push_back({packet, {peer, start, end}});
    }
    void record_receive(const ControlPacket &packet, int64_t timestamp) {
        this->received.push_back({packet, {timestamp}});
    }
    std::string sent_json() const { return serialize(this->sent); }
    std::string received_json() const { return serialize(this->received); }
};

} // namespace instanttensor::tracing
