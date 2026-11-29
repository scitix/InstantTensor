#pragma once
#include <atomic>
#include <optional>
#include <utility>

namespace instanttensor {

// SPSC mailbox for tensor/control descriptors (never payload). An unconsumed
// result must not block the producer from handling a release or a close request.
// Nodes are reclaimed by the consumer; destroy only after both owners stop.
template<class T> class Channel {
    struct Node {
        std::atomic<Node*> next{nullptr};
        std::optional<T> value;
        Node() = default;
        explicit Node(T value) : value(std::move(value)) {}
    };
    alignas(64) Node *head = new Node();
    alignas(64) Node *tail = this->head;
public:
    Channel() = default;
    Channel(const Channel&) = delete;
    ~Channel() {
        while (auto next = this->head->next.load()) {
            delete this->head;
            this->head = next;
        }
        delete this->head;
    }
    void push(T value) {
        Node *next = new Node(std::move(value));
        this->tail->next.store(next, std::memory_order_release);
        this->tail = next;
    }
    bool pop(T &value) {
        Node *next = this->head->next.load(std::memory_order_acquire);
        if (!next) return false;
        value = std::move(*next->value);
        next->value.reset();
        delete this->head;
        this->head = next;
        return true;
    }
};
} // namespace instanttensor
