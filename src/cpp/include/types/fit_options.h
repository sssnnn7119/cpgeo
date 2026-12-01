#pragma once

#include <cstddef>

namespace cpgeo
{
    struct FitOptions
    {
        double m_tolerance = 0.01;       // Sampled maximum position error in model units.
        std::size_t m_max_spans = 64;    // Per patch axis, in [1, 128].
        std::size_t m_target_nodes = 64; // Desired reference nodes per initial patch.
    };
} // namespace cpgeo
