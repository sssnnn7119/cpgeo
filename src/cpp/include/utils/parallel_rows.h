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
    /// Evaluates independent rows into input order, propagating worker exceptions to the caller.
    /// @param[in] count Number of rows.
    /// @param[in] compute Callable returning one owned row from its index.
    /// @return All computed rows in index order.
    template <class Function> auto map_rows(const std::size_t count, const Function &compute)
    {
        using Row = std::invoke_result_t<Function, std::size_t>;
        std::vector<Row> result(count);
        constexpr std::size_t grain = 64;
        const auto workers = std::min(thread_budget(), count / grain);
        const auto fill = [&](const std::size_t begin, const std::size_t end) {
            for (auto i = begin; i < end; ++i)
                result[i] = compute(i);
        };
        if (workers < 2) {
            fill(0, count);
        }
        else {
            const auto block = count / workers;
            const auto fill_block = [&](const std::size_t i) {
                fill(i * block, i + 1 == workers ? count : (i + 1) * block);
            };
#ifdef _OPENMP
            std::vector<std::exception_ptr> errors(workers);
            const auto team_size = static_cast<int>(std::min(workers, std::size_t(std::numeric_limits<int>::max())));
#pragma omp parallel for schedule(static) num_threads(team_size)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(workers); ++i) {
                try {
                    fill_block(i);
                } catch (...) {
                    errors[i] = std::current_exception();
                }
            }
            for (const auto &error : errors)
                if (error) std::rethrow_exception(error);
#else
            std::vector<std::future<void>> tasks;
            for (std::size_t i = 1; i < workers; ++i)
                tasks.push_back(std::async(std::launch::async, fill_block, i));
            fill_block(0);
            for (auto &task : tasks)
                task.get();
#endif
        }
        return result;
    }
} // namespace cpgeo::utils
