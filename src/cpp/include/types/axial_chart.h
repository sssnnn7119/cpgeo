#pragma once

#include "coordinates.h"

namespace cpgeo
{
    struct AxialChart
    {
        Point3 north;
        Point3 tangent;
        Point3 bitangent;
        double inverse_pole;
        double north_radius;
        double south_radius;
    };
} // namespace cpgeo
