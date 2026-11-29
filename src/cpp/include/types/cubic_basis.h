#pragma once
#include "coordinates.h"

namespace cpgeo::detail
{
    struct CubicBasis
    {
        Index m_first;
        std::array<double,4> m_value;
        std::array<double,4> m_derivative;
    };
}
