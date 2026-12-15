#pragma once

#include <cstddef>

namespace cpgeo
{
    struct SamplingOptions
    {
        double m_seed_size = 1.0;            // Target physical edge length in model units.
        std::size_t m_smoothing_sweeps = 10; // Zero performs seed insertion/deletion only.
    };
} // namespace cpgeo
