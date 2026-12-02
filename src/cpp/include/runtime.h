#pragma once

#include <cstddef>
#include <functional>

namespace cpgeo
{
    /// Sets the process-wide thread limit used by subsequent operations on all surfaces.
    ///
    /// @param[in] p_max_threads Zero selects the runtime default, one selects serial execution,
    ///     and larger values cap the number of workers per operation, including the caller.
    void set_max_threads(std::size_t p_max_threads) noexcept;

    /// Reads the configured process-wide thread limit.
    ///
    /// @return The configured value, including zero for the runtime default.
    [[nodiscard]] std::size_t get_max_threads() noexcept;

    /// Resolves the thread budget once at the start of a parallel operation.
    ///
    /// @return A positive worker count to share among the operation and its nested tasks.
    [[nodiscard]] std::size_t thread_budget() noexcept;

    /// Runs a task synchronously with a one-thread budget for nested kernel operations.
    /// @param[in] p_task Work to execute on the calling thread.
    /// @throws Any exception from the task after restoring the caller's previous budget.
    void run_serially(const std::function<void()> &p_task);
}
