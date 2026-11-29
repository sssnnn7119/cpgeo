#pragma once

#include "surface_state.h"
#include "coordinates.h"

#include <vector>

namespace cpgeo::detail
{
    struct Reconstruction
    {
        SurfaceState m_candidate;
        std::vector<Index> m_new_fixed_control_indices; // Candidate indices in input order.
    };
} // namespace cpgeo::detail
