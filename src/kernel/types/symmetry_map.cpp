#include "types/symmetry_map.h"
#include <cmath>
#include <stdexcept>

void cpgeo::SymmetryMap::copy_images(std::vector<Point3> &p_vertices, const bool p_include_fixed) const
{
    for (const auto &[primary, image, action] : m_relations)
    {
        if (action == 0 || (!p_include_fixed && static_cast<std::size_t>(image) < m_fixed_count))
            continue;
        const auto &matrix = m_transforms[action];
        const auto &point = p_vertices[primary];
        for (int d = 0; d < 3; ++d)
        {
            double value = 0.;
            for (int j = 0; j < 3; ++j)
                value += matrix[4*d+j] * point[j];
            value += matrix[4*d+3];
            if (!std::isfinite(value))
                throw std::invalid_argument("Nonfinite symmetry image");
            p_vertices[image][d] = value;
        }
    }
}
