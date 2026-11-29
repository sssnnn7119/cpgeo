#pragma once

#include "coordinates.h"

#include <vector>

namespace cpgeo
{
    // One row per query through the requested order. Higher-order vectors stay empty.
    struct EvaluationResult
    {
        std::vector<Point3> positions;
        std::vector<FirstDerivative> first;
        std::vector<SecondDerivative> second;
    };
} // namespace cpgeo
