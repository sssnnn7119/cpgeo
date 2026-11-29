#pragma once

#include <cstddef>

namespace cpgeo
{
    struct CgOptions
    {
        std::size_t max_iterations = 1000;
        double residual_tolerance = 1e-6; // Absolute L2 norm of b - A*x.
        double curvature_floor = 1e-20;   // Breakdown threshold for |p^T A p|.
    };
} // namespace cpgeo
