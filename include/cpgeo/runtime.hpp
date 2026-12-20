#pragma once

#include "detail/handle.hpp"

namespace cpgeo::api
{
    /// Configure the process-wide CPGEO worker limit.
    /// @param[in] p_max_threads Thread limit, or zero to use runtime defaults.
    inline void set_max_threads(std::size_t p_max_threads)
    {
        detail::call(__func__, cpgeo_set_max_threads, p_max_threads);
    }

    /// Read the process-wide CPGEO worker limit.
    /// @return Configured maximum, or zero for the runtime default.
    [[nodiscard]] inline std::size_t get_max_threads()
    {
        std::size_t limit{};
        detail::call(__func__, cpgeo_get_max_threads, &limit);
        return limit;
    }
}
