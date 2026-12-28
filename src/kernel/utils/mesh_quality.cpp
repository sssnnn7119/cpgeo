#include "utils/mesh_quality.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace cpgeo::utils
{
    MeshQualityOptions mesh_quality_options(const SymmetryGroup &p_constraints, const double p_spacing)
    {
        constexpr double radians = std::numbers::pi / 180.;
        return {p_constraints.m_min_triangle_angle_degrees * radians,
                std::cos(p_constraints.m_max_normal_angle_degrees * radians), p_spacing};
    }

    /// Subtracts physical positions or vectors.
    /// @param[in] p_first_point Minuend.
    /// @param[in] p_second_point Subtrahend.
    /// @return Component-wise difference.
    Point3 difference(const Point3 &p_first_point, const Point3 &p_second_point)
    {
        return {p_first_point[0] - p_second_point[0], p_first_point[1] - p_second_point[1],
                p_first_point[2] - p_second_point[2]};
    }

    /// Computes a Euclidean scalar product.
    /// @param[in] p_first_point First vector.
    /// @param[in] p_second_point Second vector.
    /// @return Sum of the component products.
    double dot_product(const Point3 &p_first_point, const Point3 &p_second_point)
    {
        return p_first_point[0] * p_second_point[0] + p_first_point[1] * p_second_point[1] +
               p_first_point[2] * p_second_point[2];
    }

    /// Measures a physical vector.
    /// @param[in] p_vector_components Vector components.
    /// @return Euclidean length.
    double length(const Point3 &p_vector_components)
    {
        return std::sqrt(dot_product(p_vector_components, p_vector_components));
    }

    /// Computes a three-dimensional cross product.
    /// @param[in] p_left Left operand.
    /// @param[in] p_right Right operand.
    /// @return Oriented product vector.
    Point3 cross_product(const Point3 p_left, const Point3 p_right)
    {
        return {p_left[1] * p_right[2] - p_left[2] * p_right[1],
                p_left[2] * p_right[0] - p_left[0] * p_right[2],
                p_left[0] * p_right[1] - p_left[1] * p_right[0]};
    }
    /// Tests intersections away from a shared topological vertex or edge.
    /// @param[in] p_points Physical control coordinates.
    /// @param[in] p_first First oriented triangle.
    /// @param[in] p_second Second oriented triangle.
    /// @return Whether their interiors overlap beyond a shared simplex, within geometric tolerance.
    bool intersecting_interiors(std::span<const Point3> p_points, const Triangle &p_first,
                                const Triangle &p_second)
    {
        const bool shares_control = std::ranges::any_of(p_first, [&](const Index p_vertex_index) {
            return std::ranges::find(p_second, p_vertex_index) != p_second.end();
        });
        std::array<Point3, 3> first_edges{}, second_edges{};
        double scale = 1.;
        for (std::size_t edge = 0; edge < 3; ++edge)
        {
            first_edges[edge] = difference(p_points[p_first[(edge + 1) % 3]], p_points[p_first[edge]]);
            second_edges[edge] = difference(p_points[p_second[(edge + 1) % 3]], p_points[p_second[edge]]);
            scale = std::max({scale, length(first_edges[edge]), length(second_edges[edge])});
        }
        const auto separates = [&](Point3 p_axis) {
            const double magnitude = length(p_axis);
            if (magnitude == 0.)
                return false;
            for (auto &component : p_axis)
                component /= magnitude;
            double first_min = std::numeric_limits<double>::infinity(), first_max = -first_min;
            double second_min = first_min, second_max = first_max;
            const auto &origin = p_points[p_first[0]];
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const double first = dot_product(p_axis, difference(p_points[p_first[corner]], origin));
                const double second = dot_product(p_axis, difference(p_points[p_second[corner]], origin));
                first_min = std::min(first_min, first);
                first_max = std::max(first_max, first);
                second_min = std::min(second_min, second);
                second_max = std::max(second_max, second);
            }
            const double tolerance = 1e-10 * scale;
            if (shares_control &&
                std::max(first_max, second_max) - std::min(first_min, second_min) > tolerance)
                return first_max <= second_min + tolerance || second_max <= first_min + tolerance;
            return first_max < second_min - tolerance || second_max < first_min - tolerance;
        };
        const auto first_normal = cross_product(first_edges[0], first_edges[1]);
        const auto second_normal = cross_product(second_edges[0], second_edges[1]);
        if (separates(first_normal) || separates(second_normal))
            return false;
        for (const auto &first : first_edges)
        {
            if (separates(cross_product(first_normal, first)))
                return false;
            for (const auto &second : second_edges)
                if (separates(cross_product(first, second)))
                    return false;
        }
        for (const auto &second : second_edges)
            if (separates(cross_product(second_normal, second)))
                return false;
        return true;
    }

    /// Measures a physical triangle's axis-aligned bounds.
    /// @param[in] p_points Physical vertices.
    /// @param[in] p_triangle Triangle vertex indices.
    /// @return Minimum X/Y/Z followed by maximum X/Y/Z.
    std::array<double, 6> triangle_bounds(std::span<const Point3> p_points, const Triangle &p_triangle)
    {
        std::array<double, 6> bounds{};
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            bounds[axis] = std::min({p_points[p_triangle[0]][axis], p_points[p_triangle[1]][axis],
                                     p_points[p_triangle[2]][axis]});
            bounds[axis + 3] = std::max({p_points[p_triangle[0]][axis], p_points[p_triangle[1]][axis],
                                         p_points[p_triangle[2]][axis]});
        }
        return bounds;
    }

    /// Tests whether two physical face boxes are disjoint.
    /// @param[in] p_first First box.
    /// @param[in] p_second Second box.
    /// @return Whether one coordinate axis separates the boxes.
    bool separated_bounds(const std::array<double, 6> &p_first, const std::array<double, 6> &p_second)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
            if (p_first[axis] > p_second[axis + 3] || p_second[axis] > p_first[axis + 3])
                return true;
        return false;
    }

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
        const double shape_cost = angle_ratio > transition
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
                // Each incident face contributes half the symmetric edge penalty.
                const double ratio = edge_length / p_options.m_target_edge_length;
                const double residual = ratio - 1.;
                constexpr double length_weight = 16.;
                cost += .5 * length_weight * residual * residual / ratio;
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

    double patch_quality_cost(const std::span<const Point3> p_positions, const std::span<const Triangle> p_faces,
                              const std::span<const Triangle> p_existing,
                              const std::map<std::pair<Index, Index>, Index> &p_boundary,
                              const MeshQualityOptions &p_quality)
    {
        if (p_faces.empty())
            return std::numeric_limits<double>::infinity();
        std::map<std::pair<Index, Index>, Triangle> interior;
        double cost = 0.;
        for (const auto &face : p_faces)
        {
            cost += triangle_quality_cost(p_positions, face, p_quality);
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto edge = std::minmax(face[corner], face[(corner + 1) % 3]);
                const auto neighbor = p_boundary.find(edge);
                if (neighbor != p_boundary.end() && neighbor->second >= 0)
                {
                    cost += normal_difference_cost(p_positions, face, p_existing[neighbor->second], p_quality);
                    continue;
                }
                const auto [other, inserted] = interior.emplace(edge, face);
                if (!inserted)
                {
                    cost += normal_difference_cost(p_positions, face, other->second, p_quality);
                    interior.erase(other);
                }
            }
        }
        return cost / p_faces.size();
    }
} // namespace cpgeo::utils
