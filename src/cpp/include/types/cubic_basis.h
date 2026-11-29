#pragma once
#include "coordinates.h"

namespace cpgeo::detail
{
    struct CubicBasis
    {
        Index first;
        std::array<double,4> value;
        std::array<double,4> derivative;
    };
}
