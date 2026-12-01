#include "runtime.h"
#include "detail/serial_region.h"

#include <atomic>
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
        if (detail::SerialRegion::active()) return 1;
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
}
