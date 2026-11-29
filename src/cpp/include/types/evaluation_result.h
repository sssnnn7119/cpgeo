#pragma once

#include "coordinates.h"

#include <vector>

namespace cpgeo
{
    // One row per query through the requested order. Higher-order vectors stay empty.
    struct EvaluationResult
    {
        std::vector<Point3> m_positions;
        std::vector<FirstDerivative> m_first;
        std::vector<SecondDerivative> m_second;
    };
} // namespace cpgeo
