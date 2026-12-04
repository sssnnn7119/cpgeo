#pragma once

#include "cg_stop.h"

#include <vector>

namespace cpgeo
{
    struct CgResult
    {
        CgStop m_stop;
        std::vector<double> m_solution; // Last finite iterate for every stop reason.
    };
} // namespace cpgeo
