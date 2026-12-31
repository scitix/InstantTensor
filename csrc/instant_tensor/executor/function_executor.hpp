#pragma once

#include <any>
#include <functional>
#include <memory>
#include <optional>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <instant_tensor/executor/async_executor.hpp>

namespace instanttensor {

class FunctionWorkerDriver : public WorkerDriver<std::function<std::any()>, std::any> {
public:
    using TaskFn = std::function<std::any()>;
    using Base = WorkerDriver<TaskFn, std::any>;
    using TaskItem = typename Base::TaskItem;
    using ResultItem = typename Base::ResultItem;

    FunctionWorkerDriver() = default;

    bool can_add_task() const override {
        return !this->pending_task.has_value();
    }

    void add_task(TaskItem&& task) override {
        this->pending_task.emplace(std::move(task));
    }

    std::vector<ResultItem> process_tasks() override {
        if (!this->pending_task) {
            return {};
        }

        TaskItem task = std::move(*this->pending_task);
        this->pending_task.reset();

        std::any result;
        try {
            result = (*task.payload)();
        }
        catch (...) {
            result = std::current_exception();
        }
        if (!task.needs_result) {
            return {};
        }
        return {ResultItem{task.request_id, std::move(result)}};
    }

    bool has_pending_tasks() const override {
        return this->pending_task.has_value();
    }

private:
    std::optional<TaskItem> pending_task;
};

template<size_t TaskQueueCapacity = DEFAULT_EXECUTOR_QUEUE_CAPACITY, size_t ResultQueueCapacity = DEFAULT_EXECUTOR_QUEUE_CAPACITY>
class SingleWorkerFunctionExecutor
  : public SingleWorkerDriverExecutor<std::function<std::any()>, std::any,
                                      TaskQueueCapacity, ResultQueueCapacity> {
public:
    using TaskFn = std::function<std::any()>;
    using Base = SingleWorkerDriverExecutor<TaskFn, std::any,
                                            TaskQueueCapacity, ResultQueueCapacity>;
    using DriverFactory = typename Base::DriverFactory;

    static DriverFactory default_driver_factory() {
        return []() {
            return std::make_unique<FunctionWorkerDriver>();
        };
    }

    explicit SingleWorkerFunctionExecutor(DriverFactory driver_factory = default_driver_factory(),
                                          bool start_executor = true)
      : Base(std::move(driver_factory))
    {
        if (start_executor) {
            this->Base::start();
        }
    }

    template<typename F>
    void submit(int request_id, F&& fn, bool needs_result = true) {
        this->Base::submit(request_id, this->make_task_fn(std::forward<F>(fn)), needs_result);
    }

    using Base::reap;

    template<typename R>
    void reap(int request_id, R& result) {
        std::any result_any;
        this->Base::reap(request_id, result_any);
        this->rethrow_if_error(result_any);
        result = std::any_cast<R>(std::move(result_any));
    }

    void reap(int request_id) {
        std::any result;
        this->Base::reap(request_id, result);
        this->rethrow_if_error(result);
    }

    bool try_reap(int request_id, std::any& result) {
        bool ready = this->Base::try_reap(request_id, result);
        if (ready) {
            this->rethrow_if_error(result);
        }
        return ready;
    }

private:
    static void rethrow_if_error(const std::any& result) {
        if (result.type() == typeid(std::exception_ptr)) {
            std::rethrow_exception(std::any_cast<std::exception_ptr>(result));
        }
    }

    template<typename F>
    static TaskFn make_task_fn(F&& fn) {
        return [fn = std::forward<F>(fn)]() mutable -> std::any {
            using R = std::invoke_result_t<decltype(fn)>;
            if constexpr (std::is_void_v<R>) {
                fn();
                return std::any{};
            }
            else {
                return std::any{ fn() };
            }
        };
    }
};

template<size_t TaskQueueCapacity = DEFAULT_EXECUTOR_QUEUE_CAPACITY, size_t ResultQueueCapacity = DEFAULT_EXECUTOR_QUEUE_CAPACITY>
class MultiWorkerFunctionExecutor
  : public MultiWorkerDriverExecutor<std::function<std::any()>, std::any,
                                     TaskQueueCapacity, ResultQueueCapacity> {
public:
    using TaskFn = std::function<std::any()>;
    using Base = MultiWorkerDriverExecutor<TaskFn, std::any,
                                           TaskQueueCapacity, ResultQueueCapacity>;
    using DriverFactory = typename Base::DriverFactory;

    static DriverFactory default_driver_factory() {
        return []() {
            return std::make_unique<FunctionWorkerDriver>();
        };
    }

    explicit MultiWorkerFunctionExecutor(size_t num_workers,
                                         DriverFactory driver_factory = default_driver_factory(),
                                         bool start_executor = true)
      : Base(std::move(driver_factory))
    {
        if (start_executor) {
            this->Base::start(num_workers);
        }
    }

    template<typename F>
    void submit(int request_id, F&& fn, bool needs_result = true) {
        this->Base::submit(request_id, this->make_task_fn(std::forward<F>(fn)), needs_result);
    }

    using Base::reap;

    template<typename R>
    void reap(int request_id, R& result) {
        std::any result_any;
        this->Base::reap(request_id, result_any);
        this->rethrow_if_error(result_any);
        result = std::any_cast<R>(std::move(result_any));
    }

    void reap(int request_id) {
        std::any result;
        this->Base::reap(request_id, result);
        this->rethrow_if_error(result);
    }

    bool try_reap(int request_id, std::any& result) {
        bool ready = this->Base::try_reap(request_id, result);
        if (ready) {
            this->rethrow_if_error(result);
        }
        return ready;
    }

private:
    static void rethrow_if_error(const std::any& result) {
        if (result.type() == typeid(std::exception_ptr)) {
            std::rethrow_exception(std::any_cast<std::exception_ptr>(result));
        }
    }

    template<typename F>
    static TaskFn make_task_fn(F&& fn) {
        return [fn = std::forward<F>(fn)]() mutable -> std::any {
            using R = std::invoke_result_t<decltype(fn)>;
            if constexpr (std::is_void_v<R>) {
                fn();
                return std::any{};
            }
            else {
                return std::any{ fn() };
            }
        };
    }
};

} // namespace instanttensor
