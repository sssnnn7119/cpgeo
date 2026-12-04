#pragma once

#include "coordinates.h"

namespace cpgeo
{
    struct AxialChart
    {
        Point3 m_north;
        Point3 m_tangent;
        Point3 m_bitangent;
        double m_inverse_pole;
        double m_north_radius;
        double m_south_radius;
    };
} // namespace cpgeo
