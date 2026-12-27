#pragma once

#include <algorithm>
#include <iterator>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace instanttensor {

enum class TransferPolicy { MEMORY_FIRST = 1, NETWORK_FIRST = 2 };

// Reserve one region for the initial phase and one per possible logical wrap.
constexpr int reserved_buffer_count(TransferPolicy policy) {
    switch (policy) {
        case TransferPolicy::MEMORY_FIRST: return 2;
        case TransferPolicy::NETWORK_FIRST: return 3;
    }
    throw std::invalid_argument("invalid transfer policy");
}

struct TransferDestinations {
    int remote = -1;
    int local = -1;
};

// Owned by the device manager. Reuse the routing scratch space across tensors.
class TransferTopology {
    struct Node {
        std::vector<int> targets;
        int recv_rank = -1;
        int send_rank = -1;
    };
    const std::vector<int> &node_id_by_rank;
    TransferPolicy policy;
    std::vector<Node> nodes;
    std::vector<int> local_rank, logical_order, node_order, sorted_targets;

public:
    TransferTopology(const std::vector<int> &node_id_by_rank, TransferPolicy policy)
        : node_id_by_rank(node_id_by_rank), policy(policy),
          nodes(*std::max_element(node_id_by_rank.begin(), node_id_by_rank.end()) + 1),
          local_rank(node_id_by_rank.size()), logical_order(node_id_by_rank.size()) {
        // Local ranks follow group rank order within each node, including subgroups.
        std::vector<int> node_sizes(this->nodes.size());
        for (size_t rank = 0; rank < node_id_by_rank.size(); ++rank)
            this->local_rank[rank] = node_sizes[node_id_by_rank[rank]]++;
        std::iota(this->logical_order.begin(), this->logical_order.end(), 0);
        this->sort_by_logical_rank(this->logical_order);
    }

    size_t logical_rank(int rank) const {
        return this->local_rank[rank] * this->nodes.size() + this->node_id_by_rank[rank];
    }

    TransferDestinations destinations(std::span<const int> targets, int origin, int rank) {
        if (this->nodes.size() == 1) {
            // Target ranks already follow the local ring.
            return {-1, local_successor(targets, origin, rank)};
        }
        if (targets.size() == this->logical_order.size()) {
            targets = this->logical_order;
        } else {
            this->sorted_targets.assign(targets.begin(), targets.end());
            this->sort_by_logical_rank(this->sorted_targets);
            targets = this->sorted_targets;
        }
        this->build_rings(targets, origin);
        if (this->policy == TransferPolicy::NETWORK_FIRST) this->align_first_receiver();

        const auto &node = this->nodes[this->node_id_by_rank[rank]];
        TransferDestinations next;
        if (rank == node.send_rank) {
            auto current = std::find(this->node_order.begin(), this->node_order.end(), this->node_id_by_rank[rank]);
            next.remote = this->nodes[*std::next(current)].recv_rank;
        }
        next.local = local_successor(node.targets, node.recv_rank, rank);
        return next;
    }

private:
    void sort_by_logical_rank(std::vector<int> &ranks) const {
        std::sort(ranks.begin(), ranks.end(), [this](int a, int b) {
            return this->logical_rank(a) < this->logical_rank(b);
        });
    }

    static int local_successor(std::span<const int> targets, int first, int rank) {
        auto current = std::find(targets.begin(), targets.end(), rank);
        if (current == targets.end()) throw std::logic_error("unsolicited tensor");
        ++current;
        int next = current == targets.end() ? targets.front() : *current;
        return next == first ? -1 : next;
    }

    void build_rings(std::span<const int> targets, int origin) {
        for (int id : this->node_order) {
            this->nodes[id].targets.clear();
            this->nodes[id].send_rank = -1;
        }
        this->node_order.clear();
        auto first = std::find(targets.begin(), targets.end(), origin);
        if (first == targets.end()) throw std::logic_error("tensor origin is not a target");
        size_t origin_index = first - targets.begin();
        for (auto segment : {targets.subspan(origin_index), targets.first(origin_index)}) {
            for (int rank : segment) {
                int id = this->node_id_by_rank[rank];
                auto &node = this->nodes[id];
                if (node.targets.empty()) {
                    // The previous node's most recent target is the greatest
                    // predecessor of this receiver in the rotated order.
                    if (!this->node_order.empty()) {
                        auto &previous = this->nodes[this->node_order.back()];
                        previous.send_rank = previous.targets.back();
                    }
                    node.recv_rank = rank;
                    this->node_order.push_back(id);
                }
                node.targets.push_back(rank);
            }
        }
    }

    void align_first_receiver() {
        // Keep all senders fixed. Rotating just one local ring adds at most
        // one extra logical wrap to any path from the origin.
        for (size_t i = 1; i < this->node_order.size(); ++i) {
            int sender = this->nodes[this->node_order[i - 1]].send_rank;
            auto &node = this->nodes[this->node_order[i]];
            if (this->local_rank[sender] == this->local_rank[node.recv_rank]) continue;
            for (int rank : node.targets) {
                if (this->local_rank[rank] == this->local_rank[sender]) {
                    node.recv_rank = rank;
                    return;
                }
            }
        }
    }
};

} // namespace instanttensor
