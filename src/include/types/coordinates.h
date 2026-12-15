#pragma once

#include <array>
#include <cstdint>

namespace cpgeo
{
    using Index = std::int32_t;
    using Point2 = std::array<double, 2>;
    using Point3 = std::array<double, 3>;
    using Triangle = std::array<Index, 3>;
    // Row-major 3 x 4 affine transform. The last column is the translation.
    using AffineTransform = std::array<double, 12>;
    // One derivative row per query, indexed by physical component and UV direction(s).
    using FirstDerivative = std::array<std::array<double, 2>, 3>;
    using SecondDerivative = std::array<std::array<std::array<double, 2>, 2>, 3>;
} // namespace cpgeo
