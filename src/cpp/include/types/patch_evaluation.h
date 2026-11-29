#pragma once
#include "coordinates.h"

namespace cpgeo::detail
{
    struct PatchEvaluation
    {
        Point3 position;
        Point3 tangent_u;
        Point3 tangent_v;
    };
}
