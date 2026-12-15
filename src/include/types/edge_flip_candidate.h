#pragma once

#include "coordinates.h"

namespace cpgeo
{
    /// Oriented faces of an interior edge before and after exchanging its diagonal.
    struct EdgeFlipCandidate
    {
        Index m_half_edge, m_twin;
        std::array<Triangle, 2> m_original_faces, m_replacement_faces;
    };
} // namespace cpgeo
