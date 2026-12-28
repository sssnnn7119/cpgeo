#include "utils/triangulation.h"
#include "detail/face_index.h"
#include <optional>
#include "types/numerical_error.h"
#include "utils/chart_derivatives.h"
#include "utils/mesh_quality.h"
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

    HalfEdgeMesh triangulate_delaunay(const std::span<const Point2> p_point_input)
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
        HalfEdgeMesh topology(sites.size(), {{site_count, site_count + 1, site_count + 2}});
        for (Index site_index = 0; site_index < site_count; ++site_index)
        {
            std::vector<Index> removed;
            std::vector<char> inside(topology.triangles().size());
            for (std::size_t face = 0; face < topology.triangles().size(); ++face)
            {
                const auto &triangle = topology.triangles()[face];
                if (inside_circle(sites[triangle[0]], sites[triangle[1]], sites[triangle[2]], sites[site_index]))
                {
                    inside[face] = true;
                    removed.push_back(static_cast<Index>(face));
                }
            }
            std::map<std::pair<Index, Index>, int> boundary;
            for (const Index face : removed)
                for (Index corner = 0; corner < 3; ++corner)
                {
                    const Index edge = 3 * face + corner;
                    const Index opposite = topology.twin(edge);
                    if (opposite < 0 || !inside[opposite / 3])
                        boundary[std::minmax(topology.origin(edge), topology.origin(topology.next(edge)))] = 1;
                }
            std::vector<Triangle> inserted;
            for (const auto &[edge, count] : boundary)
            {
                auto [edge_start, edge_end] = edge;
                const auto sign = planar_determinant(sites[edge_start], sites[edge_end], sites[site_index]);
                if (sign == 0)
                    continue;
                if (sign < 0)
                    std::swap(edge_start, edge_end);
                inserted.push_back({edge_start, edge_end, site_index});
            }
            topology.replace_cavity(removed, inserted);
        }
        std::vector<Index> outer_faces;
        for (std::size_t face = 0; face < topology.triangles().size(); ++face)
            if (*std::max_element(topology.triangles()[face].begin(), topology.triangles()[face].end()) >= site_count)
                outer_faces.push_back(static_cast<Index>(face));
        topology.replace_cavity(outer_faces, {});
        if (topology.triangles().empty())
            throw std::invalid_argument("Collinear planar sites");
        std::vector<Index> numbering(sites.size(), HalfEdgeMesh::m_invalid);
        std::iota(numbering.begin(), numbering.begin() + site_count, 0);
        topology.remap_vertices(numbering, p_point_input.size());
        topology.validate();
        return topology;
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

    HalfEdgeMesh triangulate_unit_sphere(const std::span<const Point3> p_points)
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
        auto topology = triangulate_delaunay(projected_sites);
        const auto loops = topology.boundary_loops();
        if (loops.size() != 1)
            throw NumericalError("Invalid stereographic hull");
        const auto &loop = loops.front();
        std::vector<Triangle> pole_faces;
        for (std::size_t boundary_index = 0; boundary_index < loop.size(); ++boundary_index)
            pole_faces.push_back({loop[(boundary_index + 1) % loop.size()], loop[boundary_index],
                                  static_cast<Index>(projected_sites.size())});
        topology.append_faces(pole_faces, p_points.size());
        const auto first_triangle = topology.triangles().front();
        if (determinant(p_points[first_triangle[0]], p_points[first_triangle[1]], p_points[first_triangle[2]]) < 0.)
            topology.reverse_winding();
        for (const auto &triangle : topology.triangles())
            if (!(determinant(p_points[triangle[0]], p_points[triangle[1]], p_points[triangle[2]]) > 0.))
                throw NumericalError("Degenerate spherical face");
        if (!topology.boundary_loops().empty() || topology.triangles().size() != 2 * p_points.size() - 4)
            throw NumericalError("Reference sites do not triangulate the sphere");
        return topology;
    }

    bool improves_edge_flip(std::span<const Point3> p_positions, const HalfEdgeMesh &p_mesh, const EdgeFlipCandidate &p_candidate,
                    std::span<const Point3> p_reference_points, const MeshQualityOptions &p_quality)
    {
        const auto &[first_original, second_original] = p_candidate.m_original_faces;
        const auto &[first_candidate, second_candidate] = p_candidate.m_replacement_faces;
        if (!p_reference_points.empty())
            for (const Triangle &face : p_candidate.m_replacement_faces)
                if (determinant(p_reference_points[face[0]], p_reference_points[face[1]],
                                p_reference_points[face[2]]) <= 1e-14)
                    return false;
        double previous_cost = triangle_quality_cost(p_positions, first_original, p_quality) +
                               triangle_quality_cost(p_positions, second_original, p_quality) +
                               normal_difference_cost(p_positions, first_original, second_original, p_quality);
        double candidate_cost = triangle_quality_cost(p_positions, first_candidate, p_quality) +
                                triangle_quality_cost(p_positions, second_candidate, p_quality) +
                                normal_difference_cost(p_positions, first_candidate, second_candidate, p_quality);
        if (!std::isfinite(candidate_cost))
            return false;
        const Index half_edge_index = p_candidate.m_half_edge, opposite = p_candidate.m_twin;
        const std::array<Index, 4> perimeter_edges{
            p_mesh.next(half_edge_index), p_mesh.next(p_mesh.next(half_edge_index)),
            p_mesh.next(opposite), p_mesh.next(p_mesh.next(opposite))};
        for (const Index perimeter_edge : perimeter_edges)
        {
            const Index neighbor_edge = p_mesh.twin(perimeter_edge);
            if (neighbor_edge < 0)
                continue;
            const auto &neighbor = p_mesh.triangles()[neighbor_edge / 3];
            const auto &original = p_mesh.triangles()[perimeter_edge / 3];
            const Index first_vertex = p_mesh.origin(perimeter_edge);
            const Index second_vertex = p_mesh.origin(p_mesh.next(perimeter_edge));
            const bool belongs_to_first =
                std::ranges::find(first_candidate, first_vertex) != first_candidate.end() &&
                std::ranges::find(first_candidate, second_vertex) != first_candidate.end();
            const auto &candidate = belongs_to_first ? first_candidate : second_candidate;
            previous_cost += normal_difference_cost(p_positions, original, neighbor, p_quality);
            candidate_cost += normal_difference_cost(p_positions, candidate, neighbor, p_quality);
        }
        return std::isfinite(previous_cost) && candidate_cost < previous_cost -
               1e-10 * std::max(1., std::abs(previous_cost));
    }

    void optimize_edge_flips(const std::span<const Point3> p_positions, HalfEdgeMesh &p_mesh,
                                     const std::size_t p_limit,
                                     const std::span<const Point3> p_reference_points,
                                     const std::size_t p_fixed,
                                     const MeshQualityOptions &p_quality, const std::size_t p_copy_vertex_count)
    {
        if (p_positions.size() != p_mesh.vertex_count() ||
            (!p_reference_points.empty() && p_positions.size() != p_reference_points.size()))
            throw std::invalid_argument("Edge flip geometry size mismatch");
        if (!std::isfinite(p_quality.m_minimum_angle) || p_quality.m_minimum_angle < 0. ||
            p_quality.m_minimum_angle >= std::acos(-1.) / 3. ||
            !std::isfinite(p_quality.m_normal_cosine) || p_quality.m_normal_cosine < -1. ||
            p_quality.m_normal_cosine > 1. || !std::isfinite(p_quality.m_target_edge_length) ||
            p_quality.m_target_edge_length < 0.)
            throw std::invalid_argument("Invalid mesh quality targets");
        std::optional<detail::FaceIndex> collisions;
        for (std::size_t pass = 0; pass < p_limit; ++pass)
        {
            bool changed = false;
            for (Index half_edge_index = 0;
                 half_edge_index < static_cast<Index>(3 * p_mesh.triangles().size()); ++half_edge_index)
            {
                const Index opposite = p_mesh.twin(half_edge_index);
                if (opposite < half_edge_index)
                    continue;
                const auto candidate = p_mesh.edge_flip_candidate(half_edge_index);
                const auto &first_original = candidate.m_original_faces.front();
                if (std::size_t(first_original[0]) < p_fixed && std::size_t(first_original[1]) < p_fixed)
                    continue;
                if (p_copy_vertex_count)
                {
                    // Every original and replacement triangle must remain part of the seam.
                    const auto within_copy = [p_copy_vertex_count](const Triangle &face) {
                        return face[0] / p_copy_vertex_count == face[1] / p_copy_vertex_count &&
                               face[0] / p_copy_vertex_count == face[2] / p_copy_vertex_count;
                    };
                    if (std::ranges::any_of(candidate.m_original_faces, within_copy) ||
                        std::ranges::any_of(candidate.m_replacement_faces, within_copy))
                        continue;
                }
                if (!improves_edge_flip(p_positions, p_mesh, candidate, p_reference_points, p_quality))
                    continue;
                if (!collisions)
                    collisions.emplace(p_positions, p_mesh);
                const std::array<Index, 2> slots{half_edge_index / 3, opposite / 3};
                if (!collisions->intersects(p_positions, slots, candidate.m_replacement_faces) &&
                    p_mesh.flip_edge(candidate))
                {
                    collisions->refresh(p_positions, candidate);
                    changed = true;
                }
            }
            if (!changed)
                break;
        }
    }

    std::vector<Index> move_vertices_to_front(TriangleMesh &p_mesh, const std::span<const Index> p_first_vertices)
    {
        const auto vertex_count = p_mesh.m_vertices.size();
        std::vector<Index> new_indices(vertex_count, HalfEdgeMesh::m_invalid);
        Index next_index = 0;
        for (const Index vertex : p_first_vertices)
        {
            if (vertex < 0 || static_cast<std::size_t>(vertex) >= vertex_count ||
                new_indices[vertex] != HalfEdgeMesh::m_invalid)
                throw std::invalid_argument("Invalid fixed index");
            new_indices[vertex] = next_index++;
        }
        for (Index &new_index : new_indices)
            if (new_index == HalfEdgeMesh::m_invalid)
                new_index = next_index++;
        if (std::ranges::is_sorted(new_indices))
            return new_indices;

        std::vector<Point3> positions(vertex_count);
        for (std::size_t vertex = 0; vertex < vertex_count; ++vertex)
            positions[new_indices[vertex]] = p_mesh.m_vertices[vertex];
        p_mesh.m_topology.remap_vertices(new_indices, vertex_count);
        p_mesh.m_vertices.swap(positions);
        return new_indices;
    }
} // namespace cpgeo::utils
