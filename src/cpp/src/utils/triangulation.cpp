#include "utils/triangulation.h"
#include "types/numerical_error.h"
#include "utils/chart_derivatives.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace cpgeo::utils
{
    /// Computes a product difference with double-precision FMA roundoff compensation.
    /// @param[in] p_first_left Left factor of the first product.
    /// @param[in] p_first_right Right factor of the first product.
    /// @param[in] p_second_left Left factor of the subtracted product.
    /// @param[in] p_second_right Right factor of the subtracted product.
    /// @return Compensated difference, rounded to double precision.
    static double difference_of_products(const double p_first_left, const double p_first_right,
                                         const double p_second_left, const double p_second_right)
    {
        const double second_product = p_second_left * p_second_right;
        return std::fma(p_first_left, p_first_right, -second_product) -
               std::fma(p_second_left, p_second_right, -second_product);
    }

    double planar_determinant(const Point2 p_first_point, const Point2 p_second_point,
                              const Point2 p_third_point)
    {
        const double first_x = p_second_point[0] - p_first_point[0];
        const double first_y = p_second_point[1] - p_first_point[1];
        const double second_x = p_third_point[0] - p_first_point[0];
        const double second_y = p_third_point[1] - p_first_point[1];
        return difference_of_products(first_x, second_y, first_y, second_x);
    }

    /// Classifies circle membership with a scale-dependent double roundoff band.
    /// @param[in] p_first_point First counterclockwise triangle corner.
    /// @param[in] p_second_point Second triangle corner.
    /// @param[in] p_third_point Third triangle corner.
    /// @param[in] p_query_point Insertion site in normalized planar coordinates.
    /// @return Whether the insertion removes this triangle from its Delaunay cavity.
    static bool inside_circle(Point2 p_first_point, const Point2 p_second_point, const Point2 p_third_point,
                              Point2 p_query_point)
    {
        // Translate to a triangle corner for distant insertions. Subtracting
        // three almost identical lifted rows loses the small cavity determinant.
        const auto distance2 = [](Point2 p_first_site, Point2 p_second_site) {
            const double x_distance = p_first_site[0] - p_second_site[0],
                         y_distance = p_first_site[1] - p_second_site[1];
            return x_distance * x_distance + y_distance * y_distance;
        };
        const bool swap_origin =
            distance2(p_first_point, p_query_point) >
            4 * (distance2(p_first_point, p_second_point) + distance2(p_first_point, p_third_point));
        if (swap_origin)
            std::swap(p_first_point, p_query_point);
        const double first_relative_x = p_first_point[0] - p_query_point[0],
                          first_relative_y = p_first_point[1] - p_query_point[1];
        const double second_relative_x = p_second_point[0] - p_query_point[0],
                          second_relative_y = p_second_point[1] - p_query_point[1];
        const double third_relative_x = p_third_point[0] - p_query_point[0],
                          third_relative_y = p_third_point[1] - p_query_point[1];
        const double signed_determinant =
            (first_relative_x * first_relative_x + first_relative_y * first_relative_y) *
                difference_of_products(second_relative_x, third_relative_y, second_relative_y, third_relative_x) +
            (second_relative_x * second_relative_x + second_relative_y * second_relative_y) *
                difference_of_products(third_relative_x, first_relative_y, third_relative_y, first_relative_x) +
            (third_relative_x * third_relative_x + third_relative_y * third_relative_y) *
                difference_of_products(first_relative_x, second_relative_y, first_relative_y, second_relative_x);
        const double magnitude =
            (first_relative_x * first_relative_x + first_relative_y * first_relative_y) *
                (std::abs(second_relative_x * third_relative_y) + std::abs(second_relative_y * third_relative_x)) +
            (second_relative_x * second_relative_x + second_relative_y * second_relative_y) *
                (std::abs(third_relative_x * first_relative_y) + std::abs(third_relative_y * first_relative_x)) +
            (third_relative_x * third_relative_x + third_relative_y * third_relative_y) *
                (std::abs(first_relative_x * second_relative_y) + std::abs(first_relative_y * second_relative_x));
        const double uncertainty = 64 * std::numeric_limits<double>::epsilon() * magnitude;
        // Near-cocircular diagonals are equivalent at double precision. Use the same
        // tie rule for every insertion instead of classifying roundoff as geometry.
        const double predicate = std::abs(signed_determinant) > uncertainty ? signed_determinant : 0.;
        return swap_origin ? predicate <= 0 : predicate >= 0;
    }

    std::vector<Triangle> triangulate_delaunay(const std::span<const Point2> p_point_input)
    {
        if (p_point_input.size() < 3 || p_point_input.size() > std::numeric_limits<Index>::max() - 3)
            throw std::invalid_argument("Invalid planar site count");
        double scale = 0;
        std::set<Point2> distinct;
        for (const auto &site : p_point_input)
        {
            if (!std::isfinite(site[0]) || !std::isfinite(site[1]) || !distinct.insert(site).second)
                throw std::invalid_argument("Expected distinct finite planar sites");
            scale = std::max({scale, std::abs(site[0]), std::abs(site[1])});
        }
        std::vector<Point2> sites(p_point_input.begin(), p_point_input.end());
        for (auto &site : sites)
            for (auto &coordinate : site)
                coordinate /= scale;
        const Index site_count = static_cast<Index>(sites.size());
        sites.insert(sites.end(), {{-1e8, -1e8}, {1e8, -1e8}, {0, 1e8}});
        std::vector<Triangle> faces{{site_count, site_count + 1, site_count + 2}};
        for (Index site_index = 0; site_index < site_count; ++site_index)
        {
            std::map<std::pair<Index, Index>, int> boundary;
            std::erase_if(faces, [&](const Triangle &p_triangle) {
                if (!inside_circle(sites[p_triangle[0]], sites[p_triangle[1]], sites[p_triangle[2]],
                                   sites[site_index]))
                    return false;
                for (int corner_index = 0; corner_index < 3; ++corner_index)
                    ++boundary[std::minmax(p_triangle[corner_index], p_triangle[(corner_index + 1) % 3])];
                return true;
            });
            for (const auto &[edge, count] : boundary)
            {
                if (count != 1)
                    continue;
                auto [edge_start, edge_end] = edge;
                const auto sign = planar_determinant(sites[edge_start], sites[edge_end], sites[site_index]);
                if (sign == 0)
                    continue;
                if (sign < 0)
                    std::swap(edge_start, edge_end);
                faces.push_back({edge_start, edge_end, site_index});
            }
        }
        std::erase_if(faces, [site_count](const Triangle &p_triangle) {
            return *std::max_element(p_triangle.begin(), p_triangle.end()) >= site_count;
        });
        if (faces.empty())
            throw std::invalid_argument("Collinear planar sites");
        return faces;
    }

    static double determinant(const Point3 &p_first_point, const Point3 &p_second_point,
                              const Point3 &p_third_point)
    {
        double signed_determinant = 0;
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
        {
            const int next_axis = (coordinate_axis + 1) % 3, remaining_axis = (coordinate_axis + 2) % 3;
            signed_determinant += p_first_point[coordinate_axis] *
                                  ((p_second_point[next_axis] - p_first_point[next_axis]) *
                                       (p_third_point[remaining_axis] - p_first_point[remaining_axis]) -
                                   (p_second_point[remaining_axis] - p_first_point[remaining_axis]) *
                                       (p_third_point[next_axis] - p_first_point[next_axis]));
        }
        return signed_determinant;
    }

    std::vector<Triangle> triangulate_unit_sphere(const std::span<const Point3> p_points)
    {
        if (p_points.size() < 4)
            throw std::invalid_argument("A spherical mesh needs four sites");
        for (const auto &sphere_point : p_points)
            validate_query(sphere_point, EvaluationOrder::position);
        // Project from an actual site. Its incident triangles are exactly the planar hull fan.
        const auto pole = p_points.back();
        const int axis =
            std::min_element(pole.begin(), pole.end(),
                             [](double p_first_component, double p_second_component) {
                                 return std::abs(p_first_component) < std::abs(p_second_component);
                             }) -
            pole.begin();
        Point3 tangent_axis{};
        tangent_axis[(axis + 1) % 3] = -pole[(axis + 2) % 3];
        tangent_axis[(axis + 2) % 3] = pole[(axis + 1) % 3];
        const double length = std::hypot(tangent_axis[0], tangent_axis[1], tangent_axis[2]);
        for (auto &component : tangent_axis)
            component /= length;
        std::vector<Point2> projected_sites;
        for (const auto &sphere_point : p_points.first(p_points.size() - 1))
        {
            double squared = 0;
            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                squared += (sphere_point[coordinate_axis] - pole[coordinate_axis]) *
                           (sphere_point[coordinate_axis] - pole[coordinate_axis]);
            if (squared == 0)
                throw std::invalid_argument("Duplicate reference site");
            projected_sites.push_back(
                {std::inner_product(sphere_point.begin(), sphere_point.end(), tangent_axis.begin(), 0.) /
                     squared,
                 determinant(sphere_point, pole, tangent_axis) / squared});
        }
        auto faces = triangulate_delaunay(projected_sites);
        const HalfEdgeMesh disk(projected_sites.size(), faces);
        const auto loops = disk.boundary_loops();
        if (loops.size() != 1)
            throw NumericalError("Invalid stereographic hull");
        const auto &loop = loops.front();
        for (std::size_t boundary_index = 0; boundary_index < loop.size(); ++boundary_index)
            faces.push_back({loop[boundary_index], loop[(boundary_index + 1) % loop.size()],
                             static_cast<Index>(projected_sites.size())});
        for (auto &triangle : faces)
        {
            const auto sign =
                determinant(p_points[triangle[0]], p_points[triangle[1]], p_points[triangle[2]]);
            if (sign == 0)
                throw NumericalError("Degenerate spherical face");
            if (sign < 0)
                std::swap(triangle[0], triangle[1]);
        }
        const HalfEdgeMesh closed(p_points.size(), faces);
        if (!closed.boundary_loops().empty() || faces.size() != 2 * p_points.size() - 4)
            throw NumericalError("Reference sites do not triangulate the sphere");
        return faces;
    }

    // Negative largest angle, in radians, increases with triangle quality.
    static double quality(const Point3 &p_first_point, const Point3 &p_second_point,
                          const Point3 &p_third_point)
    {
        const auto length = [](const Point3 &p_first_endpoint, const Point3 &p_second_endpoint) {
            return std::hypot(p_first_endpoint[0] - p_second_endpoint[0],
                              p_first_endpoint[1] - p_second_endpoint[1],
                              p_first_endpoint[2] - p_second_endpoint[2]);
        };
        std::array<double, 3> sides{length(p_first_point, p_second_point),
                                    length(p_second_point, p_third_point),
                                    length(p_third_point, p_first_point)};
        std::sort(sides.begin(), sides.end());
        if (sides[0] * sides[1] < 1e-12)
            return -std::acos(-1.);
        return -std::acos(std::clamp((sides[0] * sides[0] + sides[1] * sides[1] - sides[2] * sides[2]) /
                                         (2 * sides[0] * sides[1]),
                                     -1., 1.));
    }

    static Point3 normal(const Point3 &p_first_point, const Point3 &p_second_point,
                         const Point3 &p_third_point)
    {
        Point3 result{};
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
        {
            const int next_axis = (coordinate_axis + 1) % 3, remaining_axis = (coordinate_axis + 2) % 3;
            result[coordinate_axis] = (p_second_point[next_axis] - p_first_point[next_axis]) *
                                          (p_third_point[remaining_axis] - p_first_point[remaining_axis]) -
                                      (p_second_point[remaining_axis] - p_first_point[remaining_axis]) *
                                          (p_third_point[next_axis] - p_first_point[next_axis]);
        }
        const auto norm = std::hypot(result[0], result[1], result[2]);
        if (norm > 0)
            for (auto &normal_component : result)
                normal_component /= norm;
        return result;
    }

    HalfEdgeMesh optimize_edge_flips(const std::span<const Point3> p_positions, HalfEdgeMesh p_mesh,
                                     const std::size_t p_limit,
                                     const std::span<const Point3> p_reference_points,
                                     const std::size_t p_fixed)
    {
        if (p_positions.size() != p_mesh.vertex_count() ||
            (!p_reference_points.empty() && p_positions.size() != p_reference_points.size()))
            throw std::invalid_argument("Edge flip geometry size mismatch");
        for (std::size_t pass = 0; pass < p_limit; ++pass)
        {
            bool changed = false;
            for (Index half_edge_index = 0;
                 half_edge_index < static_cast<Index>(3 * p_mesh.triangles().size()); ++half_edge_index)
            {
                const Index opposite = p_mesh.twin(half_edge_index);
                if (opposite < half_edge_index)
                    continue;
                const Index edge_start = p_mesh.origin(half_edge_index), edge_end = p_mesh.origin(opposite);
                if (std::size_t(edge_start) < p_fixed && std::size_t(edge_end) < p_fixed)
                    continue;
                const Index first_opposite_vertex = p_mesh.origin(p_mesh.next(p_mesh.next(half_edge_index))),
                            second_opposite_vertex = p_mesh.origin(p_mesh.next(p_mesh.next(opposite)));
                if (!p_reference_points.empty() && (determinant(p_reference_points[first_opposite_vertex],
                                                                p_reference_points[second_opposite_vertex],
                                                                p_reference_points[edge_end]) <= 1e-14 ||
                                                    determinant(p_reference_points[second_opposite_vertex],
                                                                p_reference_points[first_opposite_vertex],
                                                                p_reference_points[edge_start]) <= 1e-14))
                    continue;
                const auto before_first_normal = normal(p_positions[edge_start], p_positions[edge_end],
                                                        p_positions[first_opposite_vertex]),
                           before_second_normal = normal(p_positions[edge_end], p_positions[edge_start],
                                                         p_positions[second_opposite_vertex]);
                const auto after_destination_normal =
                               normal(p_positions[first_opposite_vertex], p_positions[second_opposite_vertex],
                                      p_positions[edge_end]),
                           after_origin_normal =
                               normal(p_positions[second_opposite_vertex], p_positions[first_opposite_vertex],
                                      p_positions[edge_start]);
                if (std::inner_product(after_origin_normal.begin(), after_origin_normal.end(),
                                       after_destination_normal.begin(), 0.) < .2)
                    continue;
                const auto compatible = [&](Index p_edge, const Point3 &p_before, const Point3 &p_after) {
                    const auto twin = p_mesh.twin(p_edge);
                    if (twin < 0)
                        return true;
                    const auto &neighbor_triangle = p_mesh.triangles()[twin / 3];
                    const auto adjoining =
                        normal(p_positions[neighbor_triangle[0]], p_positions[neighbor_triangle[1]],
                               p_positions[neighbor_triangle[2]]);
                    const auto previous =
                        std::inner_product(p_before.begin(), p_before.end(), adjoining.begin(), 0.);
                    const auto next =
                        std::inner_product(p_after.begin(), p_after.end(), adjoining.begin(), 0.);
                    return next >= .2 && next >= previous - .05;
                };
                if (!compatible(p_mesh.next(half_edge_index), before_first_normal,
                                after_destination_normal) ||
                    !compatible(p_mesh.next(p_mesh.next(half_edge_index)), before_first_normal,
                                after_origin_normal) ||
                    !compatible(p_mesh.next(opposite), before_second_normal, after_origin_normal) ||
                    !compatible(p_mesh.next(p_mesh.next(opposite)), before_second_normal,
                                after_destination_normal))
                    continue;
                if (std::min(quality(p_positions[first_opposite_vertex], p_positions[second_opposite_vertex],
                                     p_positions[edge_end]),
                             quality(p_positions[second_opposite_vertex], p_positions[first_opposite_vertex],
                                     p_positions[edge_start])) >
                    std::min(quality(p_positions[edge_start], p_positions[edge_end],
                                     p_positions[first_opposite_vertex]),
                             quality(p_positions[edge_end], p_positions[edge_start],
                                     p_positions[second_opposite_vertex])) +
                        1e-6)
                    changed |= p_mesh.flip_edge(half_edge_index);
            }
            if (!changed)
                break;
        }
        return p_mesh;
    }
} // namespace cpgeo::utils
