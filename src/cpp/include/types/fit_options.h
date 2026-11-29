#pragma once

#include <cstddef>

namespace cpgeo
{
    struct FitOptions
    {
        double tolerance = 0.01;       // Sampled maximum position error in model units.
        std::size_t max_spans = 64;    // Per patch axis, in [1, 128].
        std::size_t target_nodes = 64; // Desired reference nodes per initial patch.
    };
} // namespace cpgeo
