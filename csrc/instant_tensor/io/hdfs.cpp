#include <instant_tensor/io/context.hpp>
#include <instant_tensor/dl_binding/hdfs_binding.hpp>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace instanttensor {

// Reference-counted wrapper around an isolated hdfsFS handle so active HDFSBackend readers
// keep the connection alive even if cleanup_hdfs() clears the cache while a Loader is open.
struct HdfsConnection {
    hdfs_binding::hdfsFS fs = nullptr;

    explicit HdfsConnection(hdfs_binding::hdfsFS fs) : fs(fs) {}
    ~HdfsConnection() {
        if (this->fs && hdfs_binding::hdfsDisconnect_fn) {
            hdfs_binding::hdfsDisconnect(this->fs);
        }
    }
    HdfsConnection(const HdfsConnection&) = delete;
    HdfsConnection& operator=(const HdfsConnection&) = delete;
};

namespace {

// Cap individual JNI hdfsPread calls to 64 MiB: default 8 MiB chunks still complete in a
// single call, while fallback streams without ByteBufferPositionedReadable (e.g., Hadoop < 3.3
// or wrapped ViewFS streams that allocate a temporary jbyteArray per call) avoid huge JVM heap spikes.
constexpr size_t HDFS_MAX_SINGLE_READ = 64ULL << 20;
constexpr size_t HDFS_INITIAL_HEADER_READ = 64ULL << 10;
constexpr size_t HDFS_MAX_HEADER_SIZE = 100ULL << 20;
constexpr size_t HDFS_MAX_OPEN_WORKERS = 16;
// Apache Hadoop libhdfs private error code set when getJNIEnv() / JVM initialization fails.
constexpr int LIBHDFS_EINTERNAL = 255;

struct ParsedHdfsUri {
    string namenode;
    string user;
    string path;
};

ParsedHdfsUri parse_hdfs_uri(const string &uri) {
    if (uri.empty()) {
        throw std::invalid_argument("HDFS file path cannot be empty");
    }

    ParsedHdfsUri parsed;
    size_t scheme_pos = uri.find("://");
    if (scheme_pos != string::npos) {
        string scheme = uri.substr(0, scheme_pos);
        if (scheme != "hdfs" && scheme != "viewfs") {
            throw std::invalid_argument("Unsupported URI scheme for HDFS backend: " + uri);
        }
        size_t authority_start = scheme_pos + 3;
        size_t slash_pos = uri.find('/', authority_start);
        if (slash_pos == string::npos) {
            throw std::invalid_argument("HDFS URI must include a file path: " + uri);
        }
        string authority = uri.substr(authority_start, slash_pos - authority_start);
        parsed.path = uri.substr(slash_pos);
        if (parsed.path.empty() || parsed.path == "/") {
            throw std::invalid_argument("HDFS URI path must point to a file, not root: " + uri);
        }

        size_t at_pos = authority.find('@');
        if (at_pos != string::npos) {
            parsed.user = authority.substr(0, at_pos);
            authority = authority.substr(at_pos + 1);
        }

        if (authority.empty()) {
            parsed.namenode = (scheme == "viewfs") ? "viewfs:///" : "default";
        } else {
            parsed.namenode = scheme + "://" + authority;
        }
    } else {
        parsed.namenode = "default";
        parsed.path = uri;
    }

    if (parsed.user.empty()) {
        if (const char *env_user = std::getenv("HADOOP_USER_NAME"); env_user && *env_user) {
            parsed.user = env_user;
        }
    }
    return parsed;
}

string format_hdfs_error(const char *fallback) {
    int err = errno;
    string msg;
    if (err == LIBHDFS_EINTERNAL) {
        msg = "libhdfs internal/JNI error (errno 255; verify CLASSPATH includes Hadoop JARs, "
              "HADOOP_HOME, and JAVA_HOME)";
    } else if (err != 0) {
        msg = std::system_category().message(err);
    } else {
        msg = fallback;
    }
    if (const char *root_cause = hdfs_binding::hdfsGetLastExceptionRootCause();
        root_cause && *root_cause) {
        msg += " (root cause: ";
        msg += root_cause;
        msg += ")";
    }
    return msg;
}

void ensure_hdfs_ready() {
    if (!hdfs_binding::is_ready() && !hdfs_binding::init()) {
        throw std::runtime_error(hdfs_binding::unavailable_reason());
    }
}

class HdfsConnectionCache {
    std::mutex mutex;
    std::map<std::pair<string, string>, std::shared_ptr<HdfsConnection>> connections;

public:
    ~HdfsConnectionCache() {
        // Never invoke JNI hdfsDisconnect() during C++ static teardown (__cxa_finalize),
        // because the embedded JVM may already be shutting down. Active sessions are
        // disconnected earlier via cleanup_hdfs() (registered with Python atexit).
        std::lock_guard<std::mutex> lock(this->mutex);
        for (auto &[key, conn] : this->connections) {
            if (conn) {
                conn->fs = nullptr;
            }
        }
        this->connections.clear();
    }

    std::shared_ptr<HdfsConnection> get_or_connect(const string &namenode, const string &user) {
        std::lock_guard<std::mutex> lock(this->mutex);
        auto key = std::make_pair(namenode, user);
        auto it = this->connections.find(key);
        if (it != this->connections.end()) {
            return it->second;
        }

        errno = 0;
        hdfs_binding::hdfsBuilder *builder = hdfs_binding::hdfsNewBuilder();
        if (!builder) {
            throw std::runtime_error("hdfsNewBuilder failed: " + format_hdfs_error("null builder"));
        }
        // Own an isolated FileSystem instance per cache entry (matching Apache Arrow's
        // HadoopFileSystem and Meta Velox) so hdfsDisconnect() on cleanup never closes a
        // JVM-global FileSystem shared with PyArrow/Spark or an aliased "default" cache key.
        hdfs_binding::hdfsBuilderSetForceNewInstance(builder);
        hdfs_binding::hdfsBuilderSetNameNode(builder, namenode.c_str());
        if (!user.empty()) {
            hdfs_binding::hdfsBuilderSetUserName(builder, user.c_str());
        }
        errno = 0;
        // Note: Apache Hadoop libhdfs always frees the builder inside hdfsBuilderConnect.
        hdfs_binding::hdfsFS fs = hdfs_binding::hdfsBuilderConnect(builder);
        if (!fs) {
            throw std::runtime_error("Failed to connect to HDFS NameNode '" + namenode +
                                     "': " + format_hdfs_error("hdfsBuilderConnect returned null"));
        }
        auto conn = std::make_shared<HdfsConnection>(fs);
        this->connections.emplace(std::move(key), conn);
        return conn;
    }

    void clear() {
        // Move connections out before dropping shared_ptr references so any synchronous
        // hdfsDisconnect() runs outside this->mutex.
        std::map<std::pair<string, string>, std::shared_ptr<HdfsConnection>> to_release;
        {
            std::lock_guard<std::mutex> lock(this->mutex);
            to_release.swap(this->connections);
        }
        to_release.clear();
    }
};

auto hdfs_connection_cache = std::make_unique<HdfsConnectionCache>();

void pread_exact(hdfs_binding::hdfsFS fs, hdfs_binding::hdfsFile file,
                 size_t file_offset, char *destination, size_t size) {
    size_t completed = 0;
    while (completed < size) {
        size_t remaining = size - completed;
        auto request_size = static_cast<hdfs_binding::tSize>(
            std::min<size_t>(remaining, HDFS_MAX_SINGLE_READ));
        errno = 0;
        hdfs_binding::tSize result = hdfs_binding::hdfsPread(
            fs,
            file,
            static_cast<hdfs_binding::tOffset>(file_offset + completed),
            destination + completed,
            request_size);
        if (result < 0) {
            if (errno == EINTR || errno == EAGAIN) {
                continue;
            }
            throw std::runtime_error("hdfsPread failed: " + format_hdfs_error("libhdfs pread error"));
        }
        if (result == 0 || static_cast<size_t>(result) > remaining) {
            throw std::runtime_error("Unexpected HDFS short read at EOF or invalid read length");
        }
        completed += static_cast<size_t>(result);
    }
}

int64_t stat_hdfs_regular_file(hdfs_binding::hdfsFS fs, const string &path, const string &display_uri) {
    errno = 0;
    hdfs_binding::hdfsFileInfo *info = hdfs_binding::hdfsGetPathInfo(fs, path.c_str());
    if (!info) {
        throw std::runtime_error("Failed to stat HDFS file '" + display_uri +
                                 "': " + format_hdfs_error("path not found"));
    }
    auto kind = info->mKind;
    int64_t size = static_cast<int64_t>(info->mSize);
    hdfs_binding::hdfsFreeFileInfo(info, 1);

    if (kind == hdfs_binding::kObjectKindDirectory) {
        throw std::runtime_error("HDFS path is a directory, expected a file: " + display_uri);
    }
    if (size < 0) {
        throw std::runtime_error("Invalid negative file size reported by HDFS for: " + display_uri);
    }
    return size;
}

} // namespace

void cleanup_hdfs() {
    if (hdfs_connection_cache) {
        hdfs_connection_cache->clear();
    }
}

BackendStatus hdfs_status() {
    if (hdfs_binding::is_ready() || hdfs_binding::init()) {
        return {true, "", ""};
    }
    return {false, hdfs_binding::unavailable_reason(), ""};
}

bool hdfs_available() {
    return hdfs_status().available;
}

std::pair<int64_t, string> hdfs_read_header_bytes(const string &filename) {
    ensure_hdfs_ready();
    ParsedHdfsUri parsed = parse_hdfs_uri(filename);
    std::shared_ptr<HdfsConnection> conn = hdfs_connection_cache->get_or_connect(parsed.namenode, parsed.user);
    int64_t file_size = stat_hdfs_regular_file(conn->fs, parsed.path, filename);
    if (file_size < 8) {
        return {file_size, {}};
    }

    errno = 0;
    hdfs_binding::hdfsFile file = hdfs_binding::hdfsOpenFile(
        conn->fs, parsed.path.c_str(), O_RDONLY, 0, 0, 0);
    if (!file) {
        throw std::runtime_error("Failed to open HDFS file '" + filename +
                                 "': " + format_hdfs_error("hdfsOpenFile returned null"));
    }

    struct FileCloser {
        std::shared_ptr<HdfsConnection> conn;
        hdfs_binding::hdfsFile file;
        ~FileCloser() {
            if (file && conn) hdfs_binding::hdfsCloseFile(conn->fs, file);
        }
    } closer{conn, file};

    size_t initial_read = std::min<size_t>(static_cast<size_t>(file_size), HDFS_INITIAL_HEADER_READ);
    string buffer(initial_read, '\0');
    pread_exact(conn->fs, file, 0, buffer.data(), initial_read);

    uint64_t metadata_size = 0;
    for (int i = 0; i < 8; ++i) {
        metadata_size |= static_cast<uint64_t>(static_cast<unsigned char>(buffer[i])) << (8 * i);
    }

    // Defer format error reporting to Python validation without allocating an unbounded buffer.
    if (metadata_size > static_cast<uint64_t>(file_size - 8) ||
        metadata_size > HDFS_MAX_HEADER_SIZE) {
        buffer.resize(8);
        return {file_size, std::move(buffer)};
    }

    size_t total_header_size = 8 + static_cast<size_t>(metadata_size);
    if (total_header_size <= initial_read) {
        buffer.resize(total_header_size);
    } else {
        buffer.resize(total_header_size);
        pread_exact(conn->fs, file, initial_read, buffer.data() + initial_read,
                    total_header_size - initial_read);
    }
    return {file_size, std::move(buffer)};
}

class HDFSBackend final : public WorkerIOBackend {
public:
    using WorkerIOBackend::WorkerIOBackend;

    struct OpenHandle {
        std::shared_ptr<HdfsConnection> conn;
        hdfs_binding::hdfsFile file = nullptr;
    };

    vector<OpenHandle> file_handles;

    bool needs_host_buffer() const override { return true; }
    void open_files() override;
    void close_files() override;
    IOSubmitStatus start_read_chunk(int slot_id) override;
};

void HDFSBackend::open_files() {
    ensure_hdfs_ready();
    const size_t num_files = this->context.file_info.size();
    this->file_handles.assign(num_files, {});
    if (num_files == 0) {
        return;
    }

    auto open_one = [this](size_t i) {
        FileInfo &f = this->context.file_info[i];
        ParsedHdfsUri parsed = parse_hdfs_uri(f.filename);
        std::shared_ptr<HdfsConnection> conn = hdfs_connection_cache->get_or_connect(parsed.namenode, parsed.user);
        int64_t size = stat_hdfs_regular_file(conn->fs, parsed.path, f.filename);

        errno = 0;
        hdfs_binding::hdfsFile file = hdfs_binding::hdfsOpenFile(
            conn->fs, parsed.path.c_str(), O_RDONLY, 0, 0, 0);
        if (!file) {
            throw std::runtime_error("Failed to open HDFS file '" + f.filename +
                                     "': " + format_hdfs_error("hdfsOpenFile returned null"));
        }
        f.size = static_cast<off_t>(size);
        this->file_handles[i] = {std::move(conn), file};
    };

    if (num_files == 1) {
        open_one(0);
        return;
    }

    std::atomic<size_t> next_index{0};
    std::atomic<bool> failed{false};
    std::mutex error_mutex;
    std::exception_ptr first_error;

    const size_t num_workers = std::min<size_t>(HDFS_MAX_OPEN_WORKERS, num_files);
    std::vector<std::thread> workers;
    workers.reserve(num_workers);
    for (size_t w = 0; w < num_workers; ++w) {
        workers.emplace_back([&]() {
            while (!failed.load(std::memory_order_relaxed)) {
                size_t i = next_index.fetch_add(1, std::memory_order_relaxed);
                if (i >= num_files) {
                    break;
                }
                try {
                    open_one(i);
                } catch (...) {
                    failed.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!first_error) {
                        first_error = std::current_exception();
                    }
                    break;
                }
            }
        });
    }
    for (auto &worker : workers) {
        worker.join();
    }
    if (first_error) {
        this->close_files();
        std::rethrow_exception(first_error);
    }
}

void HDFSBackend::close_files() {
    for (auto &handle : this->file_handles) {
        if (handle.file && handle.conn) {
            hdfs_binding::hdfsCloseFile(handle.conn->fs, handle.file);
            handle.file = nullptr;
        }
        handle.conn.reset();
    }
    this->file_handles.clear();
}

IOSubmitStatus HDFSBackend::start_read_chunk(int slot_id) {
    const auto &chunk = this->context.chunks[slot_id];
    if (!chunk.logical_size) return IOSubmitStatus::Completed;
    OpenHandle handle = this->file_handles.at(chunk.file_index);
    size_t file_offset = chunk.file_offset;
    size_t staging_offset = chunk.staging_buffer_offset;
    size_t logical_size = chunk.logical_size;
    char *destination = static_cast<char*>(this->context.host_staging_buffer_entry.ptr) + staging_offset;
    this->submit_read(slot_id, [handle = std::move(handle), file_offset, destination, logical_size]() {
        pread_exact(handle.conn->fs, handle.file, file_offset, destination, logical_size);
    });
    return IOSubmitStatus::Submitted;
}

std::unique_ptr<IOBackend> make_hdfs_backend(IOContext &context) {
    return std::make_unique<HDFSBackend>(context);
}

} // namespace instanttensor
