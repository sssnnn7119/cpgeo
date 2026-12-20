#pragma once

#include "../runtime.h"
#include <algorithm>
#include <exception>
#include <future>
#include <limits>
#include <type_traits>
#include <vector>

namespace cpgeo::utils
{
    /// Visits independent rows, propagating worker exceptions to the caller.
    /// @param[in] p_count Number of rows.
    /// @param[in] p_compute Callable writing to one independent row by index.
    /// @tparam RowsPerWorker Minimum row count per worker; use one for whole-patch tasks.
    template <std::size_t RowsPerWorker = 64, class Function> void for_each_row(const std::size_t p_count, const Function &p_compute)
    {
        static_assert(RowsPerWorker > 0);
        const auto workers = std::min(thread_budget(), p_count / RowsPerWorker);
        const auto fill = [&](const std::size_t p_begin, const std::size_t p_end) {
            for (auto row_index = p_begin; row_index < p_end; ++row_index)
                p_compute(row_index);
        };
        if (workers < 2) {
            fill(0, p_count);
        }
        else {
            const auto block = p_count / workers;
            const auto fill_block = [&](const std::size_t p_worker_index) {
                const auto remainder = p_count % workers;
                const auto begin = p_worker_index * block + std::min(p_worker_index, remainder);
                fill(begin, begin + block + (p_worker_index < remainder));
            };
#ifdef _OPENMP
            std::vector<std::exception_ptr> errors(workers);
            const auto team_size = static_cast<int>(std::min(workers, std::size_t(std::numeric_limits<int>::max())));
#pragma omp parallel for schedule(static) num_threads(team_size)
            for (std::ptrdiff_t worker_index = 0; worker_index < static_cast<std::ptrdiff_t>(workers);
                 ++worker_index) {
                try {
                    fill_block(worker_index);
                } catch (...) {
                    errors[worker_index] = std::current_exception();
                }
            }
            for (const auto &error : errors)
                if (error) std::rethrow_exception(error);
#else
            std::vector<std::future<void>> tasks;
            for (std::size_t worker_index = 1; worker_index < workers; ++worker_index)
                tasks.push_back(std::async(std::launch::async, fill_block, worker_index));
            fill_block(0);
            for (auto &task : tasks)
                task.get();
#endif
        }
    }

    /// Collect independent results in input order.
    /// @param[in] p_count Number of rows.
    /// @param[in] p_compute Callable returning one owned row from its index.
    /// @tparam RowsPerWorker Minimum row count per worker.
    /// @return All computed rows in index order.
    template <std::size_t RowsPerWorker = 64, class Function> auto map_rows(const std::size_t p_count, const Function &p_compute)
    {
        using Row = std::invoke_result_t<Function, std::size_t>;
        std::vector<Row> result(p_count);
        for_each_row<RowsPerWorker>(p_count, [&](std::size_t p_index) { result[p_index] = p_compute(p_index); });
        return result;
    }
} // namespace cpgeo::utils
