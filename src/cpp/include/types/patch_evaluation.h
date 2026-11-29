#pragma once
#include "coordinates.h"

namespace cpgeo::detail
{
    struct PatchEvaluation
    {
        Point3 m_position;
        Point3 m_tangent_u;
        Point3 m_tangent_v;
    };
}
