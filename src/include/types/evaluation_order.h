#pragma once

namespace cpgeo
{
    // Highest order to evaluate. Order zero returns positions for surface queries and weights for basis queries.
    // Each order includes all lower orders.
    enum class EvaluationOrder
    {
        position = 0,
        first = 1,
        second = 2
    };
} // namespace cpgeo
