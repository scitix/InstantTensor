#pragma once

#include <cstddef>
#include <cstdint>

namespace instanttensor {

// Native limits and buffer alignment.
inline constexpr std::size_t MAX_IO_DEPTH = 1024;
inline constexpr std::size_t MAX_CHUNK_SIZE = 1ULL << 30;
inline constexpr std::size_t MAX_TENSOR_ALIGNMENT = 16;
inline constexpr std::size_t URING_REGISTRATION_CHUNK_SIZE = 1ULL << 30;
inline constexpr std::size_t CUDA_HOST_REGISTRATION_CHUNK_SIZE = 64ULL << 20;

// Scheduling and GPU submission.
inline constexpr std::size_t CLAIM_LIMIT_DIVISOR = 8;
inline constexpr std::size_t MIN_CLAIM_LIMIT_BYTES = 128ULL << 20;
inline constexpr std::size_t MAX_SUBMITTING_FUSED_TENSORS = 8;
inline constexpr std::size_t STAGING_COPY_DEPTH = 2;
inline constexpr std::size_t STAGING_COPY_SLICE_SIZE = 16ULL << 20;
inline constexpr std::size_t TWO_SIDED_COMM_COUNT = 2;
inline constexpr std::size_t ONE_SIDED_TRANSFER_DEPTH = 2; // Per put/wait stream.
inline constexpr std::size_t TWO_SIDED_TRANSFER_DEPTH = 8; // Shared across communicators.

// Queues and control transport.
inline constexpr std::size_t CACHE_LINE_SIZE = 64;
inline constexpr std::size_t CHANNEL_BLOCK_SIZE = 4;
inline constexpr std::size_t DEFAULT_EXECUTOR_QUEUE_CAPACITY = 1024;
inline constexpr int TCP_HANDSHAKE_TIMEOUT_SECONDS = 10;
inline constexpr int TCP_INITIAL_CLAIM_TIMEOUT_SECONDS = 30;
inline constexpr int TCP_TIMEOUT_CHECK_MS = 1000;
inline constexpr int TCP_RECEIVE_BATCH_SIZE = 64;
inline constexpr int TCP_EPOLL_BATCH_SIZE = 64;

} // namespace instanttensor
