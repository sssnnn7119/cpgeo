#pragma once

#include "coordinates.h"

#include <array>
#include <map>
#include <utility>
#include <vector>

namespace cpgeo::detail
{
    /// Existing edge incidence and physical face bounds near one stitching region.
    struct StitchingContext
    {
        std::map<std::pair<Index, Index>, std::vector<Index>> m_incident_faces;
        std::vector<Index> m_face_indices;
        /// Matching face bounds: minimum X/Y/Z followed by maximum X/Y/Z.
        std::vector<std::array<double, 6>> m_face_bounds;
    };
} // namespace cpgeo::detail
