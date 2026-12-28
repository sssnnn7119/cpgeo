#include "utils/mesh_quality.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace cpgeo::utils
{
    /// Scales the two edges from the first corner by their largest absolute component.
    /// @param[in] p_vertices Physical positions indexed by the triangle.
    /// @param[in] p_triangle Oriented triangle.
    /// @return Ordered scaled edges, or two zero vectors for a zero or nonfinite scale.
    static std::array<Point3, 2> scaled_triangle_edges(const std::span<const Point3> p_vertices,
                                                           const Triangle &p_triangle)
    {
        Point3 first_edge{}, second_edge{};
        double scale = 0.;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            first_edge[axis] = p_vertices[p_triangle[1]][axis] - p_vertices[p_triangle[0]][axis];
            second_edge[axis] = p_vertices[p_triangle[2]][axis] - p_vertices[p_triangle[0]][axis];
            scale = std::max({scale, std::abs(first_edge[axis]), std::abs(second_edge[axis])});
        }
        if (!(scale > 0.) || !std::isfinite(scale))
            return {};
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            first_edge[axis] /= scale;
            second_edge[axis] /= scale;
        }
        return {first_edge, second_edge};
    }

    /// Computes the oriented double-area normal from scale-normalized triangle edges.
    /// @param[in] p_edges Two scaled edge vectors from the first corner.
    /// @return Oriented cross product.
    static Point3 scaled_normal(const std::array<Point3, 2> &p_edges)
    {
        const auto &[first_edge, second_edge] = p_edges;
        return {first_edge[1] * second_edge[2] - first_edge[2] * second_edge[1],
                first_edge[2] * second_edge[0] - first_edge[0] * second_edge[2],
                first_edge[0] * second_edge[1] - first_edge[1] * second_edge[0]};
    }

    double triangle_minimum_angle(const std::span<const Point3> p_vertices,
                                   const Triangle &p_triangle)
    {
        const auto edges = scaled_triangle_edges(p_vertices, p_triangle);
        const auto &[first_edge, second_edge] = edges;
        double first_squared = 0., second_squared = 0., scalar_product = 0.;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            first_squared += first_edge[axis] * first_edge[axis];
            second_squared += second_edge[axis] * second_edge[axis];
            scalar_product += first_edge[axis] * second_edge[axis];
        }
        const auto normal = scaled_normal(edges);
        const double area = std::hypot(normal[0], normal[1], normal[2]);
        if (!(area > 0.))
            return 0.;
        // Every corner has the same cross-product magnitude; its largest dot gives the least angle.
        return std::atan2(area, std::max({scalar_product, first_squared - scalar_product,
                                         second_squared - scalar_product}));
    }

    double triangle_quality_cost(const std::span<const Point3> p_vertices,
                                  const Triangle &p_triangle, const MeshQualityOptions &p_options)
    {
        const double minimum_angle = triangle_minimum_angle(p_vertices, p_triangle);
        if (!(minimum_angle > 0.))
            return std::numeric_limits<double>::infinity();
        const double angle_ratio = (std::numbers::pi / 3.) / minimum_angle;
        const double angle_deficit = p_options.m_minimum_angle > 0.
                                         ? std::max(0., 1. - minimum_angle / p_options.m_minimum_angle)
                                         : 0.;
        // Keep the usual inverse-square score down to 10 degrees. Below that
        // angle the score approaches 108 smoothly, so a sliver cannot buy a fold.
        constexpr double transition = 6.;
        const double shape_cost = p_options.m_balance_slivers && angle_ratio > transition
            ? transition * transition * (3. - 2. * transition / angle_ratio)
            : angle_ratio * angle_ratio;
        double cost = shape_cost + 8. * angle_deficit * angle_deficit;
        if (p_options.m_target_edge_length > 0.)
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto &first = p_vertices[p_triangle[corner]];
                const auto &second = p_vertices[p_triangle[(corner + 1) % 3]];
                const double edge_length = std::hypot(first[0] - second[0], first[1] - second[1],
                                                       first[2] - second[2]);
                const double excess = std::max(0., edge_length / (1.5 * p_options.m_target_edge_length) - 1.);
                cost += .5 * excess * excess;
            }
        return cost;
    }

    double normal_difference_cost(const std::span<const Point3> p_vertices,
                                   const Triangle &p_first, const Triangle &p_second,
                                   const MeshQualityOptions &p_options)
    {
        const auto first_normal = scaled_normal(scaled_triangle_edges(p_vertices, p_first));
        const auto second_normal = scaled_normal(scaled_triangle_edges(p_vertices, p_second));
        const double magnitude = std::hypot(first_normal[0], first_normal[1], first_normal[2]) *
                                 std::hypot(second_normal[0], second_normal[1], second_normal[2]);
        if (!(magnitude > 0.))
            return std::numeric_limits<double>::infinity();
        double scalar_product = 0.;
        for (std::size_t axis = 0; axis < 3; ++axis)
            scalar_product += first_normal[axis] * second_normal[axis];
        const double cosine = std::clamp(scalar_product / magnitude, -1., 1.);
        const double fold_denominator = std::max(1e-3, 1. + cosine);
        const double target_deficit = std::max(0., p_options.m_normal_cosine - cosine) / fold_denominator;
        // Opposing normals signal a fold even before it exceeds the configured soft angle.
        const double opposing_cosine = std::max(0., -cosine);
        return 1. - cosine + 32. * opposing_cosine * opposing_cosine / fold_denominator
                           + 8. * target_deficit * target_deficit;
    }
} // namespace cpgeo::utils
