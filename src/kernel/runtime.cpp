#include "runtime.h"

#include <atomic>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#else
#include <thread>
#endif

namespace cpgeo
{
    namespace
    {
        std::atomic<std::size_t> configured_max_threads{0};
        thread_local bool serial_task_active = false;
    }

    void set_max_threads(const std::size_t p_max_threads) noexcept
    {
        configured_max_threads.store(p_max_threads, std::memory_order_relaxed);
    }

    std::size_t get_max_threads() noexcept
    {
        return configured_max_threads.load(std::memory_order_relaxed);
    }

    std::size_t thread_budget() noexcept
    {
        if (serial_task_active)
            return 1;
        const auto limit = get_max_threads();
        if (limit != 0)
            return limit;
#ifdef _OPENMP
        return static_cast<std::size_t>(omp_get_max_threads());
#else
        const auto available = std::thread::hardware_concurrency();
        return available == 0 ? 1 : available;
#endif
    }

    void run_serially(const std::function<void()> &p_task)
    {
        const bool previously_serial = std::exchange(serial_task_active, true);
        try
        {
            p_task();
        }
        catch (...)
        {
            serial_task_active = previously_serial;
            throw;
        }
        serial_task_active = previously_serial;
    }
}
