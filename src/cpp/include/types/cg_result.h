#pragma once

#include "cg_stop.h"

#include <vector>

namespace cpgeo
{
    struct CgResult
    {
        CgStop stop;
        std::vector<double> solution; // Last finite iterate for every stop reason.
    };
} // namespace cpgeo
