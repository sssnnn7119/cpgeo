#include "utils/symmetry_generators.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace cpgeo::utils
{
    /// Normalizes a finite nonzero direction using scaled components.
    /// @param[in] p_direction Physical direction vector.
    /// @return Unit direction.
    static Point3 normalized_direction(const Point3 &p_direction)
    {
        double scale = 0.;
        for (const double component : p_direction)
        {
            if (!std::isfinite(component))
                throw std::invalid_argument("Symmetry direction must be finite");
            scale = std::max(scale, std::abs(component));
        }
        if (scale == 0.)
            throw std::invalid_argument("Symmetry direction must be nonzero");
        Point3 direction = p_direction;
        for (double &component : direction)
            component /= scale;
        const double magnitude = std::hypot(direction[0], direction[1], direction[2]);
        for (double &component : direction)
            component /= magnitude;
        return direction;
    }

    /// Selects a positive coordinate-axis direction.
    /// @param[in] p_axis X = 0, Y = 1 or Z = 2.
    /// @return Unit coordinate vector.
    static Point3 coordinate_direction(const std::size_t p_axis)
    {
        if (p_axis > 2)
            throw std::invalid_argument("Invalid coordinate axis");
        Point3 direction{};
        direction[p_axis] = 1.;
        return direction;
    }

    /// Checks that generated coefficients fit the coordinate representation.
    /// @param[in] p_matrix Owned homogeneous transformation.
    /// @return The validated transformation.
    static std::array<double, 16> checked_matrix(const std::array<double, 16> &p_matrix)
    {
        if (!std::ranges::all_of(p_matrix, [](const double p_value) { return std::isfinite(p_value); }))
            throw std::invalid_argument("Symmetry matrix exceeds the finite coordinate range");
        return p_matrix;
    }

    std::array<double, 16> symmetry_mirror_plane(const Point3 &p_normal, const double p_offset)
    {
        if (!std::isfinite(p_offset))
            throw std::invalid_argument("Mirror offset must be finite");
        const auto normal = normalized_direction(p_normal);
        std::array<double, 16> matrix{};
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
                matrix[4 * row + column] = (row == column ? 1. : 0.) - 2 * normal[row] * normal[column];
            matrix[4 * row + 3] = p_offset * (2 * normal[row]);
        }
        matrix[15] = 1.;
        return checked_matrix(matrix);
    }

    std::array<double, 16> symmetry_mirror_axis(const std::size_t p_axis, const double p_offset)
    {
        return symmetry_mirror_plane(coordinate_direction(p_axis), p_offset);
    }

    std::array<double, 16> symmetry_rotation(const Point3 &p_direction, const Point3 &p_point,
                                             const std::size_t p_periods)
    {
        if (p_periods < 2 ||
            !std::ranges::all_of(p_point, [](const double p_value) { return std::isfinite(p_value); }))
            throw std::invalid_argument("Expected a finite axis point and at least two rotation periods");
        const auto direction = normalized_direction(p_direction);
        const double angle = 2 * std::numbers::pi / p_periods;
        const double cosine = std::cos(angle), sine = std::sin(angle);
        std::array<double, 16> matrix{};
        for (std::size_t row = 0; row < 3; ++row)
            for (std::size_t column = 0; column < 3; ++column)
            {
                const double skew = direction[(row + 1) % 3] * (column == (row + 2) % 3) -
                                    direction[(row + 2) % 3] * (column == (row + 1) % 3);
                matrix[4 * row + column] =
                    cosine * (row == column) + (1 - cosine) * direction[row] * direction[column] + sine * skew;
                matrix[4 * row + 3] += ((row == column ? 1. : 0.) - matrix[4 * row + column]) * p_point[column];
            }
        matrix[15] = 1.;
        return checked_matrix(matrix);
    }

    std::array<double, 16> symmetry_rotation_axis(const std::size_t p_axis, const Point3 &p_point,
                                                  const std::size_t p_periods)
    {
        return symmetry_rotation(coordinate_direction(p_axis), p_point, p_periods);
    }
} // namespace cpgeo::utils
