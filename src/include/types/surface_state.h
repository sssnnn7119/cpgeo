#pragma once

#include "../detail/support_index.h"
#include "surface_snapshot.h"

namespace cpgeo::detail
{
    // Publish the geometry and its matching index together after a topology
    // change. A control-point-only update reuses the reference nodes and index.
    struct SurfaceState
    {
        SurfaceSnapshot m_geometry;
        SupportIndex m_support_index;
    };
} // namespace cpgeo::detail
