#include "detail/surface_symmetry.h"
#include "half_edge_mesh.h"
#include "runtime.h"
#include "types/numerical_error.h"
#include "utils/conjugate_gradient.h"
#include "utils/triangulation.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <set>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace cpgeo::detail
{
    namespace
    {
        /// Visits the original incident faces around a closed source vertex.
        /// @param[in] p_topology Closed source half-edge topology.
        /// @param[in] p_vertex Source vertex index.
        /// @return Outgoing source half-edges in circular fan order.
        std::vector<Index> vertex_fan(const HalfEdgeMesh &p_topology, const Index p_vertex)
        {
            std::vector<Index> fan;
            const Index first_edge = p_topology.outgoing(p_vertex);
            if (first_edge < 0)
                return fan;
            Index current_edge = first_edge;
            do
            {
                fan.push_back(current_edge);
                current_edge = p_topology.twin(HalfEdgeMesh::next(HalfEdgeMesh::next(current_edge)));
                if (current_edge < 0)
                    throw std::invalid_argument("Symmetry cutting requires a closed source mesh");
            } while (current_edge != first_edge);
            return fan;
        }

        /// Measures signed double area in a harmonic parameter chart.
        /// @param[in] p_first First chart point.
        /// @param[in] p_second Second chart point.
        /// @param[in] p_third Third chart point.
        /// @return Positive area for a counterclockwise chart triangle.
        double chart_area(const Point2 &p_first, const Point2 &p_second, const Point2 &p_third)
        {
            return (p_second[0] - p_first[0]) * (p_third[1] - p_first[1]) -
                   (p_second[1] - p_first[1]) * (p_third[0] - p_first[0]);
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

        /// Computes an oriented double-area triangle normal.
        /// @param[in] p_first_point First corner.
        /// @param[in] p_second_point Second corner.
        /// @param[in] p_third_point Third corner.
        /// @return Cross product of the two corner edges.
        Point3 normal(const Point3 &p_first_point, const Point3 &p_second_point, const Point3 &p_third_point)
        {
            const auto first_edge_vector = difference(p_second_point, p_first_point),
                       second_edge_vector = difference(p_third_point, p_first_point);
            return {
                first_edge_vector[1] * second_edge_vector[2] - first_edge_vector[2] * second_edge_vector[1],
                first_edge_vector[2] * second_edge_vector[0] - first_edge_vector[0] * second_edge_vector[2],
                first_edge_vector[0] * second_edge_vector[1] - first_edge_vector[1] * second_edge_vector[0]};
        }

        constexpr AffineTransform identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};

        /// Offsets a point along a direction.
        /// @param[in] p_point Base physical point.
        /// @param[in] p_scale Signed displacement factor.
        /// @param[in] p_direction Displacement vector.
        /// @return Translated physical point.
        Point3 add_scaled(Point3 p_point, const double p_scale, const Point3 p_direction)
        {
            for (int axis = 0; axis < 3; ++axis)
                p_point[axis] += p_scale * p_direction[axis];
            return p_point;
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
        /// Normalizes a nonzero vector.
        /// @param[in] p_vector Physical direction.
        /// @return Unit direction.
        Point3 unit_direction(const Point3 p_vector)
        {
            return add_scaled({}, 1. / std::sqrt(dot_product(p_vector, p_vector)), p_vector);
        }
        /// Applies an affine symmetry to a point or direction.
        /// @param[in] p_transform Row-major physical isometry.
        /// @param[in] p_point Point or direction.
        /// @param[in] p_direction_only Omit the translation for a direction.
        /// @return Transformed coordinates.
        Point3 apply_transform(const AffineTransform &p_transform, const Point3 p_point,
                               const bool p_direction_only = false)
        {
            Point3 transformed{};
            for (int row = 0; row < 3; ++row)
                transformed[row] =
                    dot_product({p_transform[row * 4], p_transform[row * 4 + 1], p_transform[row * 4 + 2]},
                                p_point) +
                    (p_direction_only ? 0 : p_transform[row * 4 + 3]);
            return transformed;
        }
        /// Composes two affine transformations.
        /// @param[in] p_outer Transform applied last.
        /// @param[in] p_inner Transform applied first.
        /// @return Combined transform.
        AffineTransform compose(const AffineTransform &p_outer, const AffineTransform &p_inner)
        {
            AffineTransform product{};
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 4; ++column)
                {
                    for (int inner_axis = 0; inner_axis < 3; ++inner_axis)
                        product[4 * row + column] +=
                            p_outer[4 * row + inner_axis] * p_inner[4 * inner_axis + column];
                    if (column == 3)
                        product[4 * row + column] += p_outer[4 * row + 3];
                }
            return product;
        }
        /// Compares two numerically computed group elements.
        /// @param[in] p_first First affine transform.
        /// @param[in] p_second Second affine transform.
        /// @return Whether the coefficients agree within numerical tolerance.
        bool equivalent_transform(const AffineTransform &p_first, const AffineTransform &p_second)
        {
            for (int component = 0; component < 12; ++component)
                if (std::abs(p_first[component] - p_second[component]) >
                    1e-9 * (1 + std::abs(p_first[component])))
                    return false;
            return true;
        }
        /// Computes the determinant of the linear part of an isometry.
        /// @param[in] p_transform Row-major affine transformation.
        /// @return Signed orientation factor.
        double determinant(const AffineTransform &p_transform)
        {
            return dot_product({p_transform[0], p_transform[1], p_transform[2]},
                               cross_product({p_transform[4], p_transform[5], p_transform[6]},
                                             {p_transform[8], p_transform[9], p_transform[10]}));
        }
        /// Enumerates the finite closure, rejecting translations and non-isometric generators.
        /// @param[in] p_generators Physical mirror and rotation generators.
        /// @return Distinct transformations with identity first.
        std::vector<AffineTransform> symmetry_group(const std::span<const AffineTransform> p_generators)
        {
            if (p_generators.empty())
                throw std::invalid_argument("At least one symmetry is required");
            for (const auto &transform : p_generators)
            {
                if (!std::ranges::all_of(transform,
                                         [](const double p_component) { return std::isfinite(p_component); }))
                    throw std::invalid_argument("Symmetry transform must be finite");
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column <= row; ++column)
                    {
                        double inner_product = 0;
                        for (int axis = 0; axis < 3; ++axis)
                            inner_product += transform[4 * row + axis] * transform[4 * column + axis];
                        if (std::abs(inner_product - (row == column)) > 1e-9)
                            throw std::invalid_argument("Expected an orthogonal symmetry transform");
                    }
            }
            std::vector<AffineTransform> group{identity};
            for (std::size_t group_index = 0; group_index < group.size(); ++group_index)
                for (const auto &generator : p_generators)
                {
                    const auto transform = compose(generator, group[group_index]);
                    if (std::ranges::none_of(group, [&](const auto &p_existing) {
                            return equivalent_transform(p_existing, transform);
                        }))
                    {
                        if (group.size() >= 1024)
                            throw std::invalid_argument("Unsupported or non-finite symmetry group");
                        group.push_back(transform);
                    }
                }
            return group;
        }

        /// Finds a composed group element using transformation coefficients.
        /// @param[in] p_group Enumerated group.
        /// @param[in] p_transform Composed physical transformation.
        /// @return Index of the matching group element.
        Index transform_index(std::span<const AffineTransform> p_group, const AffineTransform &p_transform)
        {
            const auto found = std::ranges::find_if(
                p_group, [&](const auto &p_element) { return equivalent_transform(p_element, p_transform); });
            if (found == p_group.end())
                throw NumericalError("Symmetry group composition is incomplete");
            return static_cast<Index>(found - p_group.begin());
        }

        /// Measures the minimum angle in a physical triangle.
        /// @param[in] p_vertices Physical coordinates.
        /// @param[in] p_triangle Triangle to score.
        /// @return Minimum interior angle in radians.
        double triangle_quality(std::span<const Point3> p_vertices, const Triangle &p_triangle)
        {
            std::array<double, 3> sides{};
            for (std::size_t corner = 0; corner < 3; ++corner)
                sides[corner] = length(
                    difference(p_vertices[p_triangle[corner]], p_vertices[p_triangle[(corner + 1) % 3]]));
            std::ranges::sort(sides);
            if (sides.front() == 0.)
                return 0.;
            return std::acos(std::clamp((sides[1] * sides[1] + sides[2] * sides[2] - sides[0] * sides[0]) /
                                            (2 * sides[1] * sides[2]),
                                        -1., 1.));
        }

        /// Orders all directed boundary edges facing one neighboring tile into chains.
        /// @param[in] p_edges Directed boundary rows in primary numbering.
        /// @param[in] p_neighbor Group element labeling the requested seam.
        /// @return Open chains or closed chains with the first vertex repeated.
        std::vector<std::vector<Index>> seam_chains(std::span<const std::array<Index, 3>> p_edges,
                                                    const Index p_neighbor)
        {
            std::multimap<Index, Index> remaining;
            std::map<Index, int> incoming;
            for (const auto &[start, end, neighbor] : p_edges)
                if (neighbor == p_neighbor)
                {
                    remaining.emplace(start, end);
                    ++incoming[end];
                }
            std::vector<std::vector<Index>> chains;
            while (!remaining.empty())
            {
                auto first = remaining.begin();
                for (auto position = remaining.begin(); position != remaining.end(); ++position)
                    if (incoming[position->first] == 0)
                    {
                        first = position;
                        break;
                    }
                std::vector<Index> chain{first->first};
                auto vertex = first->first;
                do
                {
                    const auto next = remaining.find(vertex);
                    if (next == remaining.end())
                        break;
                    vertex = next->second;
                    --incoming[vertex];
                    remaining.erase(next);
                    chain.push_back(vertex);
                } while (vertex != chain.front());
                chains.push_back(std::move(chain));
            }
            return chains;
        }

        /// Records the currently incident faces of each undirected physical edge.
        /// @param[in] p_mesh Existing source faces and previously committed seams.
        /// @return Edge-to-face lookup for incidence and boundary-normal constraints.
        std::map<std::pair<Index, Index>, std::vector<Index>> incident_faces(const TriangleMesh &p_mesh)
        {
            std::map<std::pair<Index, Index>, std::vector<Index>> edges;
            for (std::size_t face = 0; face < p_mesh.m_triangles.size(); ++face)
                for (std::size_t corner = 0; corner < 3; ++corner)
                    edges[std::minmax(p_mesh.m_triangles[face][corner],
                                      p_mesh.m_triangles[face][(corner + 1) % 3])]
                        .push_back(static_cast<Index>(face));
            return edges;
        }

        /// Checks positive physical area for two adjoining faces.
        /// @param[in] p_mesh Physical coordinates for both triangles.
        /// @param[in] p_first First triangle.
        /// @param[in] p_second Second triangle.
        /// @return Whether both physical triangles have positive area.
        bool nondegenerate_faces(const TriangleMesh &p_mesh, const Triangle &p_first,
                                 const Triangle &p_second)
        {
            const auto &points = p_mesh.m_vertices;
            const auto first_normal = normal(points[p_first[0]], points[p_first[1]], points[p_first[2]]);
            const auto second_normal = normal(points[p_second[0]], points[p_second[1]], points[p_second[2]]);
            // Normal targets contribute to candidate costs; positive area remains mandatory.
            return length(first_normal) > 0. && length(second_normal) > 0.;
        }

        /// Tests overlap of two closed physical triangles with separating axes.
        /// @param[in] p_points Physical vertices.
        /// @param[in] p_first First triangle.
        /// @param[in] p_second Second triangle sharing no vertex with the first.
        /// @param[in] p_allow_shared_boundary Permits supporting-axis contact at a shared simplex.
        /// @return Whether the triangles intersect, including coplanar contact.
        bool intersecting_triangles(std::span<const Point3> p_points, const Triangle &p_first,
                                    const Triangle &p_second, const bool p_allow_shared_boundary = false)
        {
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
                if (p_allow_shared_boundary &&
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
            return intersecting_triangles(p_points, p_first, p_second, shares_control);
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

        /// Canonicalizes a triangle for connectivity-independent local rejection caching.
        /// @param[in] p_triangle Three physical control indices.
        /// @return The same indices sorted in ascending order.
        Triangle triangle_key(Triangle p_triangle)
        {
            std::ranges::sort(p_triangle);
            return p_triangle;
        }

        /// Scores one triangle by normalized shape distortion.
        /// @param[in] p_mesh Physical control mesh.
        /// @param[in] p_triangle Proposed triangle.
        /// @return Reciprocal distortion cost, with value one for an equilateral triangle.
        double triangle_score(const TriangleMesh &p_mesh, const Triangle &p_triangle)
        {
            const auto &points = p_mesh.m_vertices;
            double squared_edges = 0.;
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto edge =
                    difference(points[p_triangle[corner]], points[p_triangle[(corner + 1) % 3]]);
                squared_edges += dot_product(edge, edge);
            }
            const double double_area =
                length(normal(points[p_triangle[0]], points[p_triangle[1]], points[p_triangle[2]]));
            const double distortion = squared_edges / (2. * std::sqrt(3.) * double_area);
            return 1. / (distortion * distortion);
        }

    } // namespace

    std::vector<SurfaceSymmetry::PlanarSeamFeature> SurfaceSymmetry::planar_features(const TriangleMesh &p_mesh)
    {
        const auto &vertices = p_mesh.m_vertices;
        double physical_scale = 1.;
        for (const auto &position : vertices)
            physical_scale = std::max(physical_scale, length(difference(position, vertices.front())));
        const double tolerance = 1e-8 * physical_scale;
        std::map<std::array<long long, 4>, std::vector<Index>> planar_groups;
        for (std::size_t face_index = 0; face_index < p_mesh.m_triangles.size(); ++face_index)
        {
            const auto &triangle = p_mesh.m_triangles[face_index];
            const auto face_normal =
                normal(vertices[triangle[0]], vertices[triangle[1]], vertices[triangle[2]]);
            if (length(face_normal) == 0.)
                continue;
            const auto unit_normal = unit_direction(face_normal);
            planar_groups[{std::llround(unit_normal[0] * 1e8), std::llround(unit_normal[1] * 1e8),
                           std::llround(unit_normal[2] * 1e8),
                           std::llround(dot_product(unit_normal,
                                                    difference(vertices[triangle[0]], vertices.front())) /
                                        tolerance)}]
                .push_back(static_cast<Index>(face_index));
        }
        std::vector<PlanarSeamFeature> features;
        for (const auto &[plane_key, face_indices] : planar_groups)
        {
            if (face_indices.size() < 4)
                continue;
            const auto &triangle = p_mesh.m_triangles[face_indices.front()];
            const auto unit_normal = unit_direction(
                normal(vertices[triangle[0]], vertices[triangle[1]], vertices[triangle[2]]));
            const double plane_offset = dot_product(unit_normal, vertices[triangle[0]]);
            double minimum_distance = 0., maximum_distance = 0.;
            for (const auto &position : vertices)
            {
                const double distance = dot_product(unit_normal, position) - plane_offset;
                minimum_distance = std::min(minimum_distance, distance);
                maximum_distance = std::max(maximum_distance, distance);
            }
            if (minimum_distance >= -tolerance || maximum_distance <= tolerance)
                features.push_back({unit_normal, plane_offset});
        }
        return features;
    }

    SurfaceSymmetry::SeamConflict SurfaceSymmetry::seam_conflict(const TriangleMesh &p_mesh, std::span<const Triangle> p_triangles)
    {
        std::vector<std::array<double, 6>> bounds;
        for (const auto &triangle : p_triangles)
            bounds.push_back(triangle_bounds(p_mesh.m_vertices, triangle));
        std::map<std::pair<Index, Index>, std::vector<Index>> edge_faces;
        for (std::size_t face_index = 0; face_index < p_triangles.size(); ++face_index)
            for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
            {
                const Index first_control = p_triangles[face_index][corner_index];
                const Index second_control = p_triangles[face_index][(corner_index + 1) % 3];
                auto &incidents = edge_faces[std::minmax(first_control, second_control)];
                for (const Index previous_face : incidents)
                    for (std::size_t previous_corner = 0; previous_corner < 3; ++previous_corner)
                        if (p_triangles[previous_face][previous_corner] == first_control &&
                            p_triangles[previous_face][(previous_corner + 1) % 3] == second_control)
                            return {static_cast<Index>(face_index), previous_face};
                if (incidents.size() >= 2)
                    return {static_cast<Index>(face_index), incidents.back()};
                incidents.push_back(static_cast<Index>(face_index));
            }
        for (std::size_t first_index = 0; first_index < p_triangles.size(); ++first_index)
            for (std::size_t second_index = 0; second_index < first_index; ++second_index)
                if (!separated_bounds(bounds[first_index], bounds[second_index]) &&
                    intersecting_interiors(p_mesh.m_vertices, p_triangles[first_index],
                                           p_triangles[second_index]))
                    return {static_cast<Index>(first_index), static_cast<Index>(second_index)};
        return {};
    }

    SurfaceSymmetry::StitchingContext SurfaceSymmetry::stitching_context(const TriangleMesh &p_mesh, std::span<const Index> p_first,
                                       std::span<const Index> p_second)
    {
        StitchingContext context;
        const auto &origin = p_mesh.m_vertices[p_first.front()];
        std::array<double, 6> region{origin[0], origin[1], origin[2], origin[0], origin[1], origin[2]};
        for (const auto rim : {p_first, p_second})
            for (const auto vertex : rim)
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    region[axis] = std::min(region[axis], p_mesh.m_vertices[vertex][axis]);
                    region[axis + 3] = std::max(region[axis + 3], p_mesh.m_vertices[vertex][axis]);
                }
        for (std::size_t face = 0; face < p_mesh.m_triangles.size(); ++face)
        {
            const auto bounds = triangle_bounds(p_mesh.m_vertices, p_mesh.m_triangles[face]);
            if (!separated_bounds(region, bounds))
            {
                context.m_face_indices.push_back(static_cast<Index>(face));
                context.m_face_bounds.push_back(bounds);
                const auto &triangle = p_mesh.m_triangles[face];
                // Every candidate edge lies within the rim bounds. All existing
                // faces incident to that edge therefore survive this broad phase.
                for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                    context
                        .m_incident_faces[std::minmax(triangle[corner_index],
                                                      triangle[(corner_index + 1) % 3])]
                        .push_back(static_cast<Index>(face));
            }
        }
        return context;
    }

    bool SurfaceSymmetry::boundary_compatible(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                             const Triangle &p_triangle, const StitchingLimits &p_limits)
    {
        if (p_triangle[0] == p_triangle[1] || p_triangle[1] == p_triangle[2] ||
            p_triangle[2] == p_triangle[0])
            return false;
        const auto &points = p_mesh.m_vertices;
        const auto face_normal =
            normal(points[p_triangle[0]], points[p_triangle[1]], points[p_triangle[2]]);
        const double edge_scale =
            std::max({length(difference(points[p_triangle[0]], points[p_triangle[1]])),
                      length(difference(points[p_triangle[1]], points[p_triangle[2]])),
                      length(difference(points[p_triangle[2]], points[p_triangle[0]]))});
        if (length(face_normal) <= 1e-12 * edge_scale * edge_scale)
            return false;
        for (std::size_t corner = 0; corner < 3; ++corner)
        {
            const auto start = p_triangle[corner], end = p_triangle[(corner + 1) % 3];
            const auto found = p_context.m_incident_faces.find(std::minmax(start, end));
            if (found == p_context.m_incident_faces.end())
                continue;
            if (found->second.size() != 1)
                return false;
            const auto &existing = p_mesh.m_triangles[found->second.front()];
            bool reversed = false;
            for (std::size_t adjacent = 0; adjacent < 3; ++adjacent)
                if (existing[adjacent] == end && existing[(adjacent + 1) % 3] == start)
                    reversed = true;
            if (!reversed || !nondegenerate_faces(p_mesh, p_triangle, existing))
                return false;
        }
        const auto bounds = triangle_bounds(points, p_triangle);
        for (std::size_t candidate = 0; candidate < p_context.m_face_indices.size(); ++candidate)
        {
            if (separated_bounds(bounds, p_context.m_face_bounds[candidate]))
                continue;
            const auto &existing = p_mesh.m_triangles[p_context.m_face_indices[candidate]];
            if (intersecting_interiors(points, p_triangle, existing))
                return false;
        }
        return true;
    }

    double SurfaceSymmetry::normal_transition_cost(const TriangleMesh &p_mesh, const Triangle &p_first,
                                  const Triangle &p_second, const StitchingLimits &p_limits)
    {
        const auto &positions = p_mesh.m_vertices;
        const auto first_normal =
            normal(positions[p_first[0]], positions[p_first[1]], positions[p_first[2]]);
        const auto second_normal =
            normal(positions[p_second[0]], positions[p_second[1]], positions[p_second[2]]);
        const double magnitude = length(first_normal) * length(second_normal);
        if (!(magnitude > 0.))
            return 0.;
        const double cosine = std::clamp(dot_product(first_normal, second_normal) / magnitude, -1., 1.);
        const double deficit = std::max(0., p_limits.m_normal_cosine - cosine);
        const double relative_deficit = deficit / std::max(1e-3, 1. + cosine);
        return 8. * relative_deficit * relative_deficit;
    }

    double SurfaceSymmetry::candidate_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                          const Triangle &p_triangle, const StitchingLimits &p_limits)
    {
        const double shape_score = triangle_score(p_mesh, p_triangle);
        if (!(shape_score > 0.) || !std::isfinite(shape_score))
            return std::numeric_limits<double>::infinity();
        const double minimum_angle = triangle_quality(p_mesh.m_vertices, p_triangle);
        const double angle_deficit = p_limits.m_minimum_angle > 0.
                                         ? std::max(0., 1. - minimum_angle / p_limits.m_minimum_angle)
                                         : 0.;
        double penalty = 8. * angle_deficit * angle_deficit;
        for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
        {
            const auto found = p_context.m_incident_faces.find(
                std::minmax(p_triangle[corner_index], p_triangle[(corner_index + 1) % 3]));
            if (found == p_context.m_incident_faces.end() || found->second.size() != 1)
                continue;
            const auto &existing = p_mesh.m_triangles[found->second.front()];
            penalty += normal_transition_cost(p_mesh, p_triangle, existing, p_limits);
        }
        return (1. + penalty) / shape_score;
    }

    std::vector<Triangle> SurfaceSymmetry::stitch_strip_path(std::span<const Index> p_first,
                                            std::span<const Index> p_second, const TriangleMesh &p_mesh,
                                            const bool p_reverse, const StitchingLimits &p_limits)
    {
        const auto first_count = p_first.size(), second_count = p_second.size();
        if (first_count < 2 || second_count < 2 ||
            first_count > std::numeric_limits<std::size_t>::max() / second_count / 2)
            throw NumericalError("Invalid periodic seam chain");
        const bool closed = p_first.front() == p_first.back() && p_second.front() == p_second.back();
        const auto context = stitching_context(p_mesh, p_first, p_second);
        const auto triangle_at = [&](const std::size_t p_first_index, const std::size_t p_second_index,
                                     const std::size_t p_step) {
            Triangle triangle = p_step == 0 ? Triangle{p_first[p_first_index - 1], p_first[p_first_index],
                                                       p_second[p_second_index]}
                                            : Triangle{p_first[p_first_index], p_second[p_second_index],
                                                       p_second[p_second_index - 1]};
            if (p_reverse)
                std::swap(triangle[0], triangle[2]);
            return triangle;
        };
        std::set<Triangle> forbidden_triangles;
        // Existing geometry and quality targets remain fixed throughout this path solve.
        // Share lazy candidate checks between initial states and local conflict repairs.
        std::vector<std::optional<double>> candidate_scores(first_count * second_count * 2);
        for (std::size_t repair_index = 0; repair_index < 8; ++repair_index)
        {
            double best_score = -1.;
            std::vector<Triangle> best_strip;
            for (std::size_t initial_step = 0; initial_step < 2; ++initial_step)
            {
                std::vector<std::array<double, 2>> scores(first_count * second_count, {-1., -1.});
                std::vector<std::array<int, 2>> previous(scores.size(), {-1, -1});
                const auto initial =
                    triangle_at(initial_step == 0 ? 1 : 0, initial_step == 1 ? 1 : 0, initial_step);
                for (std::size_t first = 0; first < first_count; ++first)
                    for (std::size_t second = 0; second < second_count; ++second)
                    {
                        if (closed && ((first == first_count - 1 && second == 0) ||
                                       (second == second_count - 1 && first == 0)))
                            continue;
                        for (std::size_t step = 0; step < 2; ++step)
                        {
                            if ((step == 0 && first == 0) || (step == 1 && second == 0))
                                continue;
                            const auto before_first = first - (step == 0),
                                       before_second = second - (step == 1);
                            if ((before_first || before_second) &&
                                scores[before_first * second_count + before_second][0] < 0 &&
                                scores[before_first * second_count + before_second][1] < 0)
                                continue;
                            const auto triangle = triangle_at(first, second, step);
                            if (forbidden_triangles.contains(triangle_key(triangle)))
                                continue;
                            auto &cached_score =
                                candidate_scores[(first * second_count + second) * 2 + step];
                            if (!cached_score.has_value())
                                cached_score =
                                    boundary_compatible(p_mesh, context, triangle, p_limits)
                                        ? 1. / candidate_cost(p_mesh, context, triangle, p_limits)
                                        : -1.;
                            if (cached_score.value() < 0.)
                                continue;
                            const double quality = cached_score.value();
                            const auto position = first * second_count + second;
                            if (before_first == 0 && before_second == 0)
                            {
                                if (step == initial_step)
                                    scores[position][step] = quality;
                                continue;
                            }
                            for (std::size_t prior = 0; prior < 2; ++prior)
                            {
                                const double before =
                                    scores[before_first * second_count + before_second][prior];
                                if (before < 0)
                                    continue;
                                const auto preceding = triangle_at(before_first, before_second, prior);
                                const double score =
                                    1. / (1. / quality + 1. / before +
                                          normal_transition_cost(p_mesh, triangle, preceding, p_limits));
                                if (score <= scores[position][step])
                                    continue;
                                if (!nondegenerate_faces(p_mesh, triangle, preceding))
                                    continue;
                                scores[position][step] = score;
                                previous[position][step] = static_cast<int>(prior);
                            }
                        }
                    }
                for (std::size_t final_step = 0; final_step < 2; ++final_step)
                {
                    const double path_score = scores.back()[final_step];
                    if (!(path_score > 0.))
                        continue;
                    const double closing_cost =
                        closed ? normal_transition_cost(
                                     p_mesh, initial,
                                     triangle_at(first_count - 1, second_count - 1, final_step), p_limits)
                               : 0.;
                    const double score = 1. / (1. / path_score + closing_cost);
                    if (score <= best_score ||
                        (closed && !nondegenerate_faces(
                                       p_mesh, initial,
                                       triangle_at(first_count - 1, second_count - 1, final_step))))
                        continue;
                    std::vector<Triangle> strip;
                    auto first = first_count - 1, second = second_count - 1;
                    auto step = static_cast<int>(final_step);
                    while (first || second)
                    {
                        strip.push_back(triangle_at(first, second, static_cast<std::size_t>(step)));
                        const auto prior = previous[first * second_count + second][step];
                        if (step == 0)
                            --first;
                        else
                            --second;
                        step = prior;
                    }
                    std::ranges::reverse(strip);
                    best_score = score;
                    best_strip = std::move(strip);
                }
            }
            if (best_strip.empty())
                throw NumericalError(
                    "No positive-area seam path respects the existing boundary geometry");
            const auto conflict = seam_conflict(p_mesh, best_strip);
            if (conflict.m_first_face < 0)
                return best_strip;
            const auto &first_triangle = best_strip[conflict.m_first_face];
            const auto &second_triangle = best_strip[conflict.m_second_face];
            forbidden_triangles.insert(
                triangle_key(candidate_cost(p_mesh, context, first_triangle, p_limits) >=
                                     candidate_cost(p_mesh, context, second_triangle, p_limits)
                                 ? first_triangle
                                 : second_triangle));
        }
        throw NumericalError("Strip candidates exhaust the local intersection repairs");
    }

    std::vector<Triangle> SurfaceSymmetry::stitch_small_disk(std::span<const Index> p_loop, const TriangleMesh &p_mesh,
                                            const StitchingLimits &p_limits,
                                            const std::set<Triangle> &p_forbidden_triangles,
                                            const StitchingContext &p_context)
    {
        const auto control_count = p_loop.size();
        if (control_count < 3 ||
            control_count > std::numeric_limits<std::size_t>::max() / control_count / control_count)
            throw NumericalError("Invalid symmetry junction polygon");
        const auto state_position = [&](std::size_t p_first, std::size_t p_last, std::size_t p_split) {
            return (p_first * control_count + p_last) * control_count + p_split;
        };
        const auto triangle_at = [&](std::size_t p_first, std::size_t p_last,
                                     std::size_t p_split) -> Triangle {
            return {p_loop[p_last], p_loop[p_split], p_loop[p_first]};
        };
        std::vector<double> state_scores(control_count * control_count * control_count, -1.);
        std::vector<std::array<Index, 2>> child_states(state_scores.size(), {-1, -1});
        for (std::size_t width = 2; width < control_count; ++width)
            for (std::size_t first_index = 0; first_index + width < control_count; ++first_index)
            {
                const auto last_index = first_index + width;
                for (std::size_t split_index = first_index + 1; split_index < last_index; ++split_index)
                {
                    const auto triangle = triangle_at(first_index, last_index, split_index);
                    if (p_forbidden_triangles.contains(triangle_key(triangle)) ||
                        !boundary_compatible(p_mesh, p_context, triangle, p_limits))
                        continue;
                    double combined_score = 1. / candidate_cost(p_mesh, p_context, triangle, p_limits);
                    std::array<Index, 2> selected_children{-1, -1};
                    bool valid_children = true;
                    for (std::size_t side_index = 0; side_index < 2; ++side_index)
                    {
                        const auto begin_index = side_index == 0 ? first_index : split_index,
                                   end_index = side_index == 0 ? split_index : last_index;
                        if (end_index == begin_index + 1)
                            continue;
                        double best_score = -1.;
                        for (std::size_t child_index = begin_index + 1; child_index < end_index;
                             ++child_index)
                        {
                            const double child_score =
                                state_scores[state_position(begin_index, end_index, child_index)];
                            if (!(child_score > 0.))
                                continue;
                            const double candidate_score =
                                1. / (1. / child_score +
                                      normal_transition_cost(
                                          p_mesh, triangle,
                                          triangle_at(begin_index, end_index, child_index), p_limits));
                            if (candidate_score <= best_score)
                                continue;
                            best_score = candidate_score;
                            selected_children[side_index] = static_cast<Index>(child_index);
                        }
                        if (best_score < 0)
                        {
                            valid_children = false;
                            break;
                        }
                        combined_score = 1. / (1. / combined_score + 1. / best_score);
                    }
                    if (valid_children)
                    {
                        state_scores[state_position(first_index, last_index, split_index)] =
                            combined_score;
                        child_states[state_position(first_index, last_index, split_index)] =
                            selected_children;
                    }
                }
            }
        Index best_split = -1;
        double best_score = -1.;
        for (std::size_t split_index = 1; split_index + 1 < control_count; ++split_index)
            if (state_scores[state_position(0, control_count - 1, split_index)] > best_score)
            {
                best_score = state_scores[state_position(0, control_count - 1, split_index)];
                best_split = static_cast<Index>(split_index);
            }
        if (best_split < 0)
            throw NumericalError("No positive-area small disk respects the existing boundary geometry");
        std::vector<std::array<std::size_t, 3>> pending_states{
            {0, control_count - 1, static_cast<std::size_t>(best_split)}};
        std::vector<Triangle> disk_triangles;
        while (!pending_states.empty())
        {
            const auto [first_index, last_index, split_index] = pending_states.back();
            pending_states.pop_back();
            disk_triangles.push_back(triangle_at(first_index, last_index, split_index));
            const auto selected_children =
                child_states[state_position(first_index, last_index, split_index)];
            if (selected_children[0] >= 0)
                pending_states.push_back(
                    {first_index, split_index, static_cast<std::size_t>(selected_children[0])});
            if (selected_children[1] >= 0)
                pending_states.push_back(
                    {split_index, last_index, static_cast<std::size_t>(selected_children[1])});
        }
        return disk_triangles;
    }

            std::vector<Triangle> SurfaceSymmetry::stitch_complete_loop(std::span<const Index> p_loop, const TriangleMesh &p_mesh,
                                                       const StitchingLimits &p_limits)
            {
                const auto count = p_loop.size();
                if (count < 3 || count > std::numeric_limits<std::size_t>::max() / count)
                    throw NumericalError("Invalid complete seam boundary");
                const auto context = stitching_context(p_mesh, p_loop);
                std::vector<double> costs(count * count, std::numeric_limits<double>::infinity());
                std::vector<Index> splits(count * count, -1);
                for (std::size_t first = 0; first + 1 < count; ++first)
                    costs[first * count + first + 1] = 0.;
    #ifdef _OPENMP
                const int worker_count =
                    count < 128 || omp_in_parallel()
                        ? 1
                        : static_cast<int>(std::min({thread_budget(), count / 32, std::size_t{8}}));
    #pragma omp parallel num_threads(worker_count) if (worker_count > 1)
    #endif
                {
                    // Intervals of equal width depend only on completed shorter widths.
                    // Each row owns one cost/split cell; the work-sharing barrier publishes it.
                    for (std::size_t width = 2; width < count; ++width)
                    {
    #ifdef _OPENMP
    #pragma omp for schedule(static)
    #endif
                        for (std::ptrdiff_t row_index = 0; row_index < static_cast<std::ptrdiff_t>(count - width);
                             ++row_index)
                        {
                            const std::size_t first = static_cast<std::size_t>(row_index);
                            const auto last = first + width;
                            for (std::size_t split = first + 1; split < last; ++split)
                            {
                                const double children =
                                    costs[first * count + split] + costs[split * count + last];
                                if (!std::isfinite(children))
                                    continue;
                                const Triangle triangle{p_loop[last], p_loop[split], p_loop[first]};
                                const double score = triangle_score(p_mesh, triangle);
                                const double cost = children + 1. / score;
                                if (!(cost < costs[first * count + last]) ||
                                    !boundary_compatible(p_mesh, context, triangle, p_limits))
                                    continue;
                                costs[first * count + last] = cost;
                                splits[first * count + last] = static_cast<Index>(split);
                            }
                        }
                    }
                }
                if (splits[count - 1] < 0)
                    throw NumericalError("No valid triangulation spans the complete seam boundary");
                std::vector<Triangle> triangles;
                std::vector<std::array<std::size_t, 2>> pending{{0, count - 1}};
                while (!pending.empty())
                {
                    const auto [first, last] = pending.back();
                    pending.pop_back();
                    if (last == first + 1)
                        continue;
                    const auto split = static_cast<std::size_t>(splits[first * count + last]);
                    triangles.push_back({p_loop[last], p_loop[split], p_loop[first]});
                    pending.push_back({first, split});
                    pending.push_back({split, last});
                }
                return triangles;
            }

    void SurfaceSymmetry::validate_seams(const TriangleMesh &p_mesh, const std::size_t p_preserved_faces,
                        const StitchingLimits &p_limits)
    {
        const HalfEdgeMesh topology(p_mesh.m_vertices.size(), p_mesh.m_triangles);
        std::vector<char> visited(p_mesh.m_vertices.size());
        std::vector<Index> pending{0};
        visited[0] = true;
        for (std::size_t cursor = 0; cursor < pending.size(); ++cursor)
        {
            const auto first = topology.outgoing(pending[cursor]);
            if (first < 0)
                throw NumericalError("A symmetry control is isolated");
            auto edge = first;
            do
            {
                const auto next = topology.origin(topology.next(edge));
                if (!visited[next])
                {
                    visited[next] = true;
                    pending.push_back(next);
                }
                const auto twin = topology.twin(edge);
                if (twin < 0)
                    throw NumericalError("A symmetry seam is open");
                edge = topology.next(twin);
            } while (edge != first);
        }
        if (pending.size() != p_mesh.m_vertices.size())
            throw NumericalError("The stitched symmetry mesh is disconnected");
        for (std::size_t face = p_preserved_faces; face < p_mesh.m_triangles.size(); ++face)
            if (!(triangle_quality(p_mesh.m_vertices, p_mesh.m_triangles[face]) > 0.))
                throw NumericalError("A seam triangle is degenerate");
        for (std::size_t face = p_preserved_faces; face < p_mesh.m_triangles.size(); ++face)
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto adjacent = topology.twin(static_cast<Index>(3 * face + corner)) / 3;
                if (!nondegenerate_faces(p_mesh, p_mesh.m_triangles[face], p_mesh.m_triangles[adjacent]))
                    throw NumericalError("A stitched seam adjoins a degenerate triangle");
            }
        std::vector<std::array<double, 6>> bounds;
        for (const auto &triangle : p_mesh.m_triangles)
        {
            std::array<double, 6> box{};
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                box[axis] =
                    std::min({p_mesh.m_vertices[triangle[0]][axis], p_mesh.m_vertices[triangle[1]][axis],
                              p_mesh.m_vertices[triangle[2]][axis]});
                box[axis + 3] =
                    std::max({p_mesh.m_vertices[triangle[0]][axis], p_mesh.m_vertices[triangle[1]][axis],
                              p_mesh.m_vertices[triangle[2]][axis]});
            }
            bounds.push_back(box);
        }
        for (std::size_t face = p_preserved_faces; face < p_mesh.m_triangles.size(); ++face)
            for (std::size_t other = 0; other < face; ++other)
            {
                bool separated = false;
                for (std::size_t axis = 0; axis < 3; ++axis)
                    separated |= bounds[face][axis] > bounds[other][axis + 3] ||
                                 bounds[other][axis] > bounds[face][axis + 3];
                if (separated)
                    continue;
                const auto &first = p_mesh.m_triangles[face], &second = p_mesh.m_triangles[other];
                if (intersecting_interiors(p_mesh.m_vertices, first, second))
                    throw NumericalError("A stitched seam intersects a nonadjacent triangle");
            }
    }

    std::vector<Triangle> SurfaceSymmetry::triangulate_constrained(const std::span<const Point2> p_points,
                                                  const std::span<const std::array<Index, 2>> p_segments)
    {
        // Preserve the extended-precision predicate used by planar Delaunay construction.
        const auto signed_area = [](const Point2 p_first_point, const Point2 p_second_point,
                                    const Point2 p_third_point) {
            return (static_cast<long double>(p_second_point[0]) - p_first_point[0]) *
                       (p_third_point[1] - p_first_point[1]) -
                   (static_cast<long double>(p_second_point[1]) - p_first_point[1]) *
                       (p_third_point[0] - p_first_point[0]);
        };
        auto triangles = utils::triangulate_delaunay(p_points);
        std::set<std::pair<Index, Index>> prescribed_edges;
        /// Tests a proper segment crossing using extended-precision planar predicates.
        /// @param[in] p_first First segment endpoint pair.
        /// @param[in] p_second Second segment endpoint pair.
        /// @return Whether both segment interiors cross.
        const auto proper_crossing = [&](const std::pair<Index, Index> &p_first,
                                         const std::pair<Index, Index> &p_second) {
            return signed_area(p_points[p_first.first], p_points[p_first.second], p_points[p_second.first]) *
                           signed_area(p_points[p_first.first], p_points[p_first.second],
                                p_points[p_second.second]) <
                       0. &&
                   signed_area(p_points[p_second.first], p_points[p_second.second], p_points[p_first.first]) *
                           signed_area(p_points[p_second.first], p_points[p_second.second],
                                p_points[p_first.second]) <
                       0.;
        };
        /// Triangulates a simple cavity side while retaining collinear boundary sites.
        /// @param[in] p_boundary Counterclockwise cavity polygon with distinct vertex indices.
        /// @return Interior ear triangles using every boundary edge.
        const auto triangulate_cavity = [&](std::vector<Index> p_boundary) {
            std::vector<Triangle> result;
            while (p_boundary.size() > 2)
            {
                bool clipped = false;
                for (std::size_t corner_index = 0; corner_index < p_boundary.size(); ++corner_index)
                {
                    const Index first_index =
                        p_boundary[(corner_index + p_boundary.size() - 1) % p_boundary.size()];
                    const Index middle_index = p_boundary[corner_index];
                    const Index last_index = p_boundary[(corner_index + 1) % p_boundary.size()];
                    if (!(signed_area(p_points[first_index], p_points[middle_index], p_points[last_index]) > 0.))
                        continue;
                    const bool contains_site = std::ranges::any_of(p_boundary, [&](const Index p_site_index) {
                        return p_site_index != first_index && p_site_index != middle_index &&
                               p_site_index != last_index &&
                               signed_area(p_points[first_index], p_points[middle_index], p_points[p_site_index]) >=
                                   0. &&
                               signed_area(p_points[middle_index], p_points[last_index], p_points[p_site_index]) >=
                                   0. &&
                               signed_area(p_points[last_index], p_points[first_index], p_points[p_site_index]) >=
                                   0.;
                    });
                    if (contains_site)
                        continue;
                    result.push_back({first_index, middle_index, last_index});
                    p_boundary.erase(p_boundary.begin() + static_cast<std::ptrdiff_t>(corner_index));
                    clipped = true;
                    break;
                }
                if (!clipped)
                    throw NumericalError("A constrained segment cavity has no positive-area ear");
            }
            return result;
        };
        std::set<std::pair<Index, Index>> requested_edges;
        for (const auto &segment : p_segments)
        {
            if (segment[0] < 0 || segment[1] < 0 || segment[0] == segment[1] ||
                static_cast<std::size_t>(std::max(segment[0], segment[1])) >= p_points.size())
                throw std::invalid_argument("Invalid constrained segment endpoints");
            const auto &first_point = p_points[segment[0]];
            const auto &last_point = p_points[segment[1]];
            const Point2 direction{last_point[0] - first_point[0], last_point[1] - first_point[1]};
            const double squared_length = direction[0] * direction[0] + direction[1] * direction[1];
            std::vector<std::pair<double, Index>> intermediate_sites{{0., segment[0]}, {1., segment[1]}};
            for (std::size_t site_index = 0; site_index < p_points.size(); ++site_index)
            {
                if (static_cast<Index>(site_index) == segment[0] ||
                    static_cast<Index>(site_index) == segment[1])
                    continue;
                const auto &site = p_points[site_index];
                const double projection =
                    ((site[0] - first_point[0]) * direction[0] + (site[1] - first_point[1]) * direction[1]) /
                    squared_length;
                if (projection > 0. && projection < 1. &&
                    std::abs(signed_area(first_point, last_point, site)) <= 1e-12 * squared_length)
                    intermediate_sites.emplace_back(projection, static_cast<Index>(site_index));
            }
            std::ranges::sort(intermediate_sites);
            for (std::size_t site_index = 1; site_index < intermediate_sites.size(); ++site_index)
                requested_edges.insert(std::minmax(intermediate_sites[site_index - 1].second,
                                                   intermediate_sites[site_index].second));
        }
        for (const auto &segment : requested_edges)
        {
            const HalfEdgeMesh topology(p_points.size(), triangles);
            bool already_present = false;
            std::set<Index> cavity_faces;
            for (std::size_t face_index = 0; face_index < triangles.size(); ++face_index)
                for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                {
                    const std::pair<Index, Index> edge_key = std::minmax(
                        triangles[face_index][corner_index], triangles[face_index][(corner_index + 1) % 3]);
                    if (edge_key == segment)
                        already_present = true;
                    if (proper_crossing(segment, edge_key))
                    {
                        if (prescribed_edges.contains(edge_key))
                            throw NumericalError("Planar seam constraints cross");
                        cavity_faces.insert(static_cast<Index>(face_index));
                        const Index opposite_edge =
                            topology.twin(static_cast<Index>(3 * face_index + corner_index));
                        if (opposite_edge >= 0)
                            cavity_faces.insert(opposite_edge / 3);
                    }
                }
            if (already_present)
            {
                prescribed_edges.insert(segment);
                continue;
            }
            std::vector<Triangle> cavity_triangles;
            for (const Index face_index : cavity_faces)
                cavity_triangles.push_back(triangles[face_index]);
            const HalfEdgeMesh cavity_topology(p_points.size(), std::move(cavity_triangles));
            const auto loops = cavity_topology.boundary_loops();
            if (loops.size() != 1)
                throw NumericalError("A constrained segment has no simple crossed cavity");
            const auto &boundary = loops.front();
            const auto first_position = std::ranges::find(boundary, segment.first) - boundary.begin();
            const auto last_position = std::ranges::find(boundary, segment.second) - boundary.begin();
            if (first_position == static_cast<std::ptrdiff_t>(boundary.size()) ||
                last_position == static_cast<std::ptrdiff_t>(boundary.size()))
                throw NumericalError("A constrained cavity misses a segment endpoint");
            std::vector<Triangle> replacement;
            for (std::size_t side_index = 0; side_index < 2; ++side_index)
            {
                const std::size_t begin_index = side_index == 0 ? first_position : last_position;
                const std::size_t end_index = side_index == 0 ? last_position : first_position;
                std::vector<Index> polygon;
                for (std::size_t boundary_index = begin_index;;
                     boundary_index = (boundary_index + 1) % boundary.size())
                {
                    polygon.push_back(boundary[boundary_index]);
                    if (boundary_index == end_index)
                        break;
                }
                const auto side_triangles = triangulate_cavity(std::move(polygon));
                replacement.insert(replacement.end(), side_triangles.begin(), side_triangles.end());
            }
            std::vector<Triangle> updated_triangles;
            for (std::size_t face_index = 0; face_index < triangles.size(); ++face_index)
                if (!cavity_faces.contains(static_cast<Index>(face_index)))
                    updated_triangles.push_back(triangles[face_index]);
            updated_triangles.insert(updated_triangles.end(), replacement.begin(), replacement.end());
            triangles = std::move(updated_triangles);
            prescribed_edges.insert(segment);
        }
        return triangles;
    }

    TriangleMesh SurfaceSymmetry::complete_planar_junctions(TriangleMesh p_mesh, const StitchingLimits &p_limits)
    {
        for (const auto &feature : p_limits.m_planar_features)
        {
            double scale = 1.;
            for (const auto &point : p_mesh.m_vertices)
                scale = std::max(scale, length(difference(point, p_mesh.m_vertices.front())));
            const double tolerance = 1e-8 * scale;
            std::vector<Index> plane_controls;
            std::vector<Index> local_indices(p_mesh.m_vertices.size(), -1);
            double minimum_distance = 0., maximum_distance = 0.;
            for (std::size_t control_index = 0; control_index < p_mesh.m_vertices.size(); ++control_index)
            {
                const double distance =
                    dot_product(feature.m_normal, p_mesh.m_vertices[control_index]) - feature.m_offset;
                minimum_distance = std::min(minimum_distance, distance);
                maximum_distance = std::max(maximum_distance, distance);
                if (std::abs(distance) <= tolerance)
                {
                    local_indices[control_index] = static_cast<Index>(plane_controls.size());
                    plane_controls.push_back(static_cast<Index>(control_index));
                }
            }
            if (plane_controls.size() < 4 ||
                (minimum_distance < -tolerance && maximum_distance > tolerance))
                continue;
            std::size_t coordinate_axis = 0;
            for (std::size_t axis_index = 1; axis_index < 3; ++axis_index)
                if (std::abs(feature.m_normal[axis_index]) < std::abs(feature.m_normal[coordinate_axis]))
                    coordinate_axis = axis_index;
            Point3 coordinate_direction{};
            coordinate_direction[coordinate_axis] = 1.;
            const auto first_tangent =
                unit_direction(cross_product(feature.m_normal, coordinate_direction));
            const auto second_tangent = cross_product(feature.m_normal, first_tangent);
            const auto origin = p_mesh.m_vertices[plane_controls.front()];
            std::vector<Point2> parameters;
            for (const Index control_index : plane_controls)
            {
                const auto displacement = difference(p_mesh.m_vertices[control_index], origin);
                parameters.push_back({dot_product(displacement, first_tangent),
                                      dot_product(displacement, second_tangent)});
            }
            std::set<std::array<Index, 2>> constraint_set;
            std::set<Triangle> existing_triangles;
            for (const auto &triangle : p_mesh.m_triangles)
            {
                auto triangle_key = triangle;
                std::ranges::sort(triangle_key);
                existing_triangles.insert(triangle_key);
                for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                {
                    const Index first_index = local_indices[triangle[corner_index]];
                    const Index second_index = local_indices[triangle[(corner_index + 1) % 3]];
                    if (first_index >= 0 && second_index >= 0)
                        constraint_set.insert(
                            {std::min(first_index, second_index), std::max(first_index, second_index)});
                }
            }
            const std::vector<std::array<Index, 2>> constraints(constraint_set.begin(),
                                                                constraint_set.end());
            std::vector<Triangle> planar_triangles;
            try
            {
                planar_triangles = triangulate_constrained(parameters, constraints);
            }
            catch (const NumericalError &)
            {
                // An inherited cap can contain incompatible projected constraints.
                // Leave that reference unchanged and solve the spatial network instead.
                continue;
            }
            catch (const std::invalid_argument &)
            {
                // A supporting source plane may meet the copied region in a line.
                continue;
            }
            auto context = stitching_context(p_mesh, plane_controls);
            std::vector<char> committed(planar_triangles.size());
            bool changed = true;
            while (changed)
            {
                changed = false;
                for (std::size_t face_index = 0; face_index < planar_triangles.size(); ++face_index)
                {
                    if (committed[face_index])
                        continue;
                    Triangle triangle{};
                    for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                        triangle[corner_index] =
                            plane_controls[planar_triangles[face_index][corner_index]];
                    auto triangle_key = triangle;
                    std::ranges::sort(triangle_key);
                    if (existing_triangles.contains(triangle_key))
                    {
                        committed[face_index] = true;
                        continue;
                    }
                    bool touches_open_edge = false;
                    for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                    {
                        const auto found = context.m_incident_faces.find(
                            std::minmax(triangle[corner_index], triangle[(corner_index + 1) % 3]));
                        touches_open_edge |=
                            found != context.m_incident_faces.end() && found->second.size() == 1;
                    }
                    if (!touches_open_edge || !boundary_compatible(p_mesh, context, triangle, p_limits))
                        continue;
                    const Index new_face_index = static_cast<Index>(p_mesh.m_triangles.size());
                    p_mesh.m_triangles.push_back(triangle);
                    for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                        context
                            .m_incident_faces[std::minmax(triangle[corner_index],
                                                          triangle[(corner_index + 1) % 3])]
                            .push_back(new_face_index);
                    context.m_face_indices.push_back(new_face_index);
                    context.m_face_bounds.push_back(triangle_bounds(p_mesh.m_vertices, triangle));
                    committed[face_index] = true;
                    changed = true;
                }
            }
        }
        return p_mesh;
    }

    SurfaceSymmetry::CutRegion SurfaceSymmetry::cut_primary_region(const TriangleMesh &p_mesh,
                                                  const std::span<const double> p_clearance,
                                                  const double p_margin, const double p_tolerance,
                                                  const std::span<const Index> p_fixed_indices)
    {
        if (p_clearance.size() != p_mesh.m_vertices.size() || p_margin < 0. || p_tolerance < 0.)
            throw std::invalid_argument("Invalid chamber clearance or collar width");
        const HalfEdgeMesh source_topology(p_mesh.m_vertices.size(), p_mesh.m_triangles);
        std::vector<char> protected_vertices(p_mesh.m_vertices.size());
        for (const Index vertex_index : p_fixed_indices)
        {
            if (vertex_index < 0 || static_cast<std::size_t>(vertex_index) >= protected_vertices.size())
                throw std::invalid_argument("Invalid fixed control index");
            protected_vertices[vertex_index] = true;
        }
        CutRegion result;
        result.m_retained_faces.resize(p_mesh.m_triangles.size());
        result.m_retained_vertices.resize(p_mesh.m_vertices.size());
        for (std::size_t face_index = 0; face_index < p_mesh.m_triangles.size(); ++face_index)
            result.m_retained_faces[face_index] =
                std::ranges::all_of(p_mesh.m_triangles[face_index], [&](const Index p_vertex_index) {
                    return p_clearance[p_vertex_index] > p_tolerance;
                });
        // A coarse chamber may contain a source edge but no complete source face.
        // Its two omitted incident faces describe the two distinct seam ports.
        if (std::ranges::none_of(result.m_retained_faces, [](const char p_retained) { return p_retained; }))
        {
            for (const auto &triangle : p_mesh.m_triangles)
                for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                {
                    const Index first_index = triangle[corner_index];
                    const Index second_index = triangle[(corner_index + 1) % 3];
                    if (p_clearance[first_index] > p_tolerance && p_clearance[second_index] > p_tolerance)
                    {
                        result.m_retained_vertices[first_index] = true;
                        result.m_retained_vertices[second_index] = true;
                        result.m_boundary_edges.push_back(
                            {first_index, second_index, triangle[(corner_index + 2) % 3]});
                    }
                }
            if (result.m_boundary_edges.empty())
                throw NumericalError("Symmetry cut retains no complete source edge");
            return result;
        }

        std::vector<std::vector<Index>> source_fans;
        source_fans.reserve(p_mesh.m_vertices.size());
        for (std::size_t vertex_index = 0; vertex_index < p_mesh.m_vertices.size(); ++vertex_index)
            source_fans.push_back(vertex_fan(source_topology, static_cast<Index>(vertex_index)));

        /// Counts active intervals in one original circular vertex fan.
        /// @param[in] p_vertex_index Source vertex to classify.
        /// @return Number of open fan intervals, or one for a complete interior fan.
        const auto active_fan_count = [&](const Index p_vertex_index) {
            const auto &fan = source_fans[p_vertex_index];
            std::size_t interval_count = 0, active_count = 0;
            for (std::size_t fan_index = 0; fan_index < fan.size(); ++fan_index)
            {
                const bool retained = result.m_retained_faces[fan[fan_index] / 3];
                active_count += retained;
                if (retained && !result.m_retained_faces[fan[(fan_index + fan.size() - 1) % fan.size()] / 3])
                    ++interval_count;
            }
            return active_count == fan.size() && active_count > 0 ? std::size_t{1} : interval_count;
        };
        // A mandatory whole-face cut can expose several ports at one original
        // control. Keep that junction intact; the completed symmetry network
        // restores its closed fan. Optional collar growth skips such vertices.
        std::vector<char> removed_controls(p_mesh.m_vertices.size());

        /// Identifies the current boundary neighbors of a source vertex.
        /// @param[in] p_vertex_index Source control index.
        /// @return Opposite endpoints of its active boundary edges.
        const auto boundary_neighbors = [&](const Index p_vertex_index) {
            std::vector<Index> neighbors;
            for (const Index source_edge : source_fans[p_vertex_index])
            {
                const Index opposite_edge = source_topology.twin(source_edge);
                if (result.m_retained_faces[source_edge / 3] != result.m_retained_faces[opposite_edge / 3])
                    neighbors.push_back(source_topology.origin(HalfEdgeMesh::next(source_edge)));
            }
            return neighbors;
        };

        std::deque<Index> frontier;
        std::vector<char> queued(p_mesh.m_vertices.size());
        /// Queues a near-wall control only after it reaches the actual retained boundary.
        /// @param[in] p_vertex_index Source control considered for collar growth.
        const auto enqueue_boundary = [&](const Index p_vertex_index) {
            if (!queued[p_vertex_index] && !protected_vertices[p_vertex_index] &&
                p_clearance[p_vertex_index] > p_tolerance && p_clearance[p_vertex_index] < p_margin &&
                boundary_neighbors(p_vertex_index).size() == 2)
            {
                frontier.push_back(p_vertex_index);
                queued[p_vertex_index] = true;
            }
        };
        for (std::size_t vertex_index = 0; vertex_index < p_mesh.m_vertices.size(); ++vertex_index)
            enqueue_boundary(static_cast<Index>(vertex_index));
        while (!frontier.empty())
        {
            const Index vertex_index = frontier.front();
            frontier.pop_front();
            queued[vertex_index] = false;
            const auto rim_neighbors = boundary_neighbors(vertex_index);
            if (rim_neighbors.size() != 2)
                continue;
            std::vector<Index> removed_faces, affected_vertices;
            for (const Index source_edge : source_fans[vertex_index])
                if (result.m_retained_faces[source_edge / 3])
                {
                    removed_faces.push_back(source_edge / 3);
                    for (const Index neighbor_index : p_mesh.m_triangles[source_edge / 3])
                        if (neighbor_index != vertex_index)
                            affected_vertices.push_back(neighbor_index);
                }
            std::ranges::sort(affected_vertices);
            affected_vertices.erase(std::unique(affected_vertices.begin(), affected_vertices.end()),
                                    affected_vertices.end());
            // A disk collar may meet its old rim only at the two end vertices.
            // Reject erosion that would pinch a neck, create a hole, or orphan a protected site.
            const bool pinches_region = std::ranges::any_of(affected_vertices, [&](const Index p_neighbor) {
                return (p_neighbor != rim_neighbors[0] && p_neighbor != rim_neighbors[1] &&
                        !boundary_neighbors(p_neighbor).empty()) ||
                       (protected_vertices[p_neighbor] &&
                        std::ranges::all_of(source_fans[p_neighbor], [&](const Index p_edge) {
                            return !result.m_retained_faces[p_edge / 3] ||
                                   std::ranges::find(removed_faces, p_edge / 3) != removed_faces.end();
                        }));
            });
            if (pinches_region || removed_faces.empty())
                continue;
            for (const Index face_index : removed_faces)
                result.m_retained_faces[face_index] = false;
            const bool valid_fans = std::ranges::all_of(
                affected_vertices, [&](const Index p_neighbor) { return active_fan_count(p_neighbor) == 1; });
            if (!valid_fans)
            {
                for (const Index face_index : removed_faces)
                    result.m_retained_faces[face_index] = true;
                continue;
            }
            removed_controls[vertex_index] = true;
            for (const Index neighbor_index : affected_vertices)
                enqueue_boundary(neighbor_index);
        }
        for (std::size_t face_index = 0; face_index < p_mesh.m_triangles.size(); ++face_index)
            if (result.m_retained_faces[face_index])
            {
                for (const Index vertex_index : p_mesh.m_triangles[face_index])
                    result.m_retained_vertices[vertex_index] = true;
                for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                {
                    const Index source_edge = static_cast<Index>(3 * face_index + corner_index);
                    const Index opposite_edge = source_topology.twin(source_edge);
                    if (!result.m_retained_faces[opposite_edge / 3])
                        result.m_boundary_edges.push_back(
                            {source_topology.origin(opposite_edge),
                             source_topology.origin(HalfEdgeMesh::next(opposite_edge)),
                             source_topology.origin(HalfEdgeMesh::next(HalfEdgeMesh::next(opposite_edge)))});
                }
            }
        // Preserve coarse one-dimensional chamber spines, including fixed cap controls.
        // Each incident omitted face contributes its own port; no artificial face is introduced.
        const auto face_supported_vertices = result.m_retained_vertices;
        for (std::size_t face_index = 0; face_index < p_mesh.m_triangles.size(); ++face_index)
            if (!result.m_retained_faces[face_index])
                for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                {
                    const Index source_edge = static_cast<Index>(3 * face_index + corner_index);
                    const Index opposite_edge = source_topology.twin(source_edge);
                    const Index first_index = source_topology.origin(source_edge);
                    const Index second_index = source_topology.origin(HalfEdgeMesh::next(source_edge));
                    if ((!face_supported_vertices[first_index] || !face_supported_vertices[second_index]) &&
                        !result.m_retained_faces[opposite_edge / 3] && !removed_controls[first_index] &&
                        !removed_controls[second_index] && p_clearance[first_index] > p_tolerance &&
                        p_clearance[second_index] > p_tolerance)
                    {
                        result.m_retained_vertices[first_index] = true;
                        result.m_retained_vertices[second_index] = true;
                        result.m_boundary_edges.push_back(
                            {first_index, second_index,
                             source_topology.origin(HalfEdgeMesh::next(HalfEdgeMesh::next(source_edge)))});
                    }
                }
        if (std::ranges::none_of(result.m_retained_faces, [](const char p_retained) { return p_retained; }))
            throw NumericalError("Symmetry cut retains no complete source face");
        return result;
    }

    std::vector<Point2> SurfaceSymmetry::parameterize_seam_disk(
        const std::span<const Point3> p_vertices, const std::span<const Index> p_boundary,
        const std::span<const Triangle> p_reference_triangles)
    {
        const std::size_t control_count = p_boundary.size();
        if (control_count < 3 ||
            control_count > static_cast<std::size_t>(std::numeric_limits<Index>::max()) / 8)
            throw NumericalError("Invalid seam chart boundary size");
        const std::set<Index> unique_controls(p_boundary.begin(), p_boundary.end());
        if (unique_controls.size() != control_count || *unique_controls.begin() < 0 ||
            static_cast<std::size_t>(*unique_controls.rbegin()) >= p_vertices.size())
            throw NumericalError("Seam chart boundary has duplicate or invalid controls");
        std::vector<Point2> parameter_nodes(control_count);
        std::vector<Triangle> reference_triangles(p_reference_triangles.begin(), p_reference_triangles.end());
        std::vector<std::array<Index, 4>> rectangles;
        if (reference_triangles.empty())
            for (std::size_t corner_index = 1; corner_index + 1 < control_count; ++corner_index)
                reference_triangles.push_back(
                    {0, static_cast<Index>(corner_index), static_cast<Index>(corner_index + 1)});
        const HalfEdgeMesh reference_topology(control_count, reference_triangles);
        const auto reference_loops = reference_topology.boundary_loops();
        if (reference_loops.size() != 1 || reference_loops.front().size() != control_count ||
            reference_triangles.size() != control_count - 2)
            throw NumericalError("Seam reference must be a boundary-only disk");
        for (std::size_t corner_index = 0; corner_index < control_count; ++corner_index)
        {
            const Index boundary_edge = reference_topology.outgoing(static_cast<Index>(corner_index));
            if (boundary_edge < 0 || reference_topology.twin(boundary_edge) >= 0 ||
                reference_topology.origin(HalfEdgeMesh::next(boundary_edge)) !=
                    static_cast<Index>((corner_index + 1) % control_count))
                throw NumericalError("Seam reference boundary order is inconsistent");
        }
        std::vector<double> boundary_lengths(control_count);
        double perimeter = 0.;
        for (std::size_t corner_index = 0; corner_index < control_count; ++corner_index)
        {
            const auto &first_point = p_vertices[p_boundary[corner_index]];
            const auto &second_point = p_vertices[p_boundary[(corner_index + 1) % control_count]];
            boundary_lengths[corner_index] =
                std::hypot(first_point[0] - second_point[0], first_point[1] - second_point[1],
                           first_point[2] - second_point[2]);
            if (!(boundary_lengths[corner_index] > 0.) || !std::isfinite(boundary_lengths[corner_index]))
                throw NumericalError("Seam chart has a zero or nonfinite boundary edge");
            perimeter += boundary_lengths[corner_index];
        }
        double accumulated_length = 0.;
        for (std::size_t corner_index = 0; corner_index < control_count; ++corner_index)
        {
            const double angle = 2. * std::numbers::pi * accumulated_length / perimeter;
            parameter_nodes[corner_index] = {std::cos(angle), std::sin(angle)};
            accumulated_length += boundary_lengths[corner_index];
        }
        std::vector<char> prescribed(control_count, true);
        std::map<std::pair<Index, Index>, Index> midpoint_indices;
        for (const auto &triangle : reference_triangles)
            for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
            {
                const Index first_index = triangle[corner_index];
                const Index second_index = triangle[(corner_index + 1) % 3];
                const auto edge_key = std::minmax(first_index, second_index);
                if (midpoint_indices.contains(edge_key))
                    continue;
                const bool boundary_edge = (static_cast<std::size_t>(first_index) + 1) % control_count ==
                                               static_cast<std::size_t>(second_index) ||
                                           (static_cast<std::size_t>(second_index) + 1) % control_count ==
                                               static_cast<std::size_t>(first_index);
                const Index midpoint_index = static_cast<Index>(parameter_nodes.size());
                midpoint_indices.emplace(edge_key, midpoint_index);
                parameter_nodes.push_back(
                    {.5 * (parameter_nodes[first_index][0] + parameter_nodes[second_index][0]),
                     .5 * (parameter_nodes[first_index][1] + parameter_nodes[second_index][1])});
                prescribed.push_back(boundary_edge);
            }
        for (const auto &triangle : reference_triangles)
        {
            const Index center_index = static_cast<Index>(parameter_nodes.size());
            parameter_nodes.push_back({});
            prescribed.push_back(false);
            for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
            {
                const Index control_index = triangle[corner_index];
                rectangles.push_back(
                    {control_index,
                     midpoint_indices.at(std::minmax(control_index, triangle[(corner_index + 1) % 3])),
                     center_index,
                     midpoint_indices.at(std::minmax(control_index, triangle[(corner_index + 2) % 3]))});
            }
        }
        std::vector<std::set<Index>> neighbors(parameter_nodes.size());
        for (const auto &rectangle : rectangles)
            for (std::size_t corner_index = 0; corner_index < 4; ++corner_index)
            {
                const Index first_index = rectangle[corner_index];
                const Index second_index = rectangle[(corner_index + 1) % 4];
                neighbors[first_index].insert(second_index);
                neighbors[second_index].insert(first_index);
            }
        std::vector<Index> unknown_indices(prescribed.size(), -1), unknown_nodes;
        for (std::size_t node_index = 0; node_index < prescribed.size(); ++node_index)
            if (!prescribed[node_index])
            {
                unknown_indices[node_index] = static_cast<Index>(unknown_nodes.size());
                unknown_nodes.push_back(static_cast<Index>(node_index));
            }
        std::vector<std::size_t> row_offsets{0};
        std::vector<Index> column_indices;
        std::vector<double> coefficients;
        std::array<std::vector<double>, 2> right_hand_sides;
        for (auto &right_hand_side : right_hand_sides)
            right_hand_side.resize(unknown_nodes.size());
        for (std::size_t row_index = 0; row_index < unknown_nodes.size(); ++row_index)
        {
            const Index node_index = unknown_nodes[row_index];
            column_indices.push_back(static_cast<Index>(row_index));
            coefficients.push_back(static_cast<double>(neighbors[node_index].size()));
            for (const Index neighbor_index : neighbors[node_index])
                if (prescribed[neighbor_index])
                    for (std::size_t axis_index = 0; axis_index < 2; ++axis_index)
                        right_hand_sides[axis_index][row_index] +=
                            parameter_nodes[neighbor_index][axis_index];
                else
                {
                    column_indices.push_back(unknown_indices[neighbor_index]);
                    coefficients.push_back(-1.);
                }
            row_offsets.push_back(coefficients.size());
        }
        for (std::size_t axis_index = 0; axis_index < 2; ++axis_index)
        {
            const auto solution = utils::conjugate_gradient(
                {row_offsets, column_indices, coefficients}, right_hand_sides[axis_index],
                {.m_max_iterations = unknown_nodes.size() * 8 + 100,
                 .m_residual_tolerance = 1e-12,
                 .m_curvature_floor = 1e-30});
            if (solution.m_stop != CgStop::converged)
                throw NumericalError("Seam harmonic chart did not converge");
            for (std::size_t row_index = 0; row_index < unknown_nodes.size(); ++row_index)
                parameter_nodes[unknown_nodes[row_index]][axis_index] = solution.m_solution[row_index];
        }
        for (const auto &rectangle : rectangles)
            for (std::size_t corner_index = 0; corner_index < 4; ++corner_index)
                if (!(chart_area(parameter_nodes[rectangle[corner_index]],
                                 parameter_nodes[rectangle[(corner_index + 1) % 4]],
                                 parameter_nodes[rectangle[(corner_index + 2) % 4]]) > 0.))
                    throw NumericalError("Seam harmonic rectangle is folded or degenerate");
        parameter_nodes.resize(control_count);
        return parameter_nodes;
    }

    /// Triangulates a harmonic junction disk with additive interval dynamic programming.
    /// @param[in] p_loop Existing boundary in incident-face winding order.
    /// @param[in] p_mesh Physical source mesh and the current network candidate.
    /// @param[in] p_limits Soft angle and normal preferences.
    /// @param[in] p_reference_triangles Optional reference disk in local boundary numbering.
    /// @return Reverse-wound disk triangles using only the original boundary controls.
    std::vector<Triangle> SurfaceSymmetry::stitch_disk_candidate(
        std::span<const Index> p_loop, const TriangleMesh &p_mesh, const StitchingLimits &p_limits,
        std::span<const Triangle> p_reference_triangles)
    {
        const std::size_t control_count = p_loop.size();
        if (control_count < 3 || control_count > std::numeric_limits<std::size_t>::max() / control_count)
            throw NumericalError("Invalid symmetry junction disk");
        const auto parameters = parameterize_seam_disk(p_mesh.m_vertices, p_loop, p_reference_triangles);
        const auto context = stitching_context(p_mesh, p_loop);
        std::set<Triangle> forbidden_triangles;
        for (std::size_t repair_index = 0; repair_index < 8; ++repair_index)
        {
            if (control_count <= 16)
            {
                const auto triangles =
                    stitch_small_disk(p_loop, p_mesh, p_limits, forbidden_triangles, context);
                const auto conflict = seam_conflict(p_mesh, triangles);
                if (conflict.m_first_face < 0)
                    return triangles;
                const auto &first_triangle = triangles[conflict.m_first_face];
                const auto &second_triangle = triangles[conflict.m_second_face];
                forbidden_triangles.insert(
                    triangle_key(candidate_cost(p_mesh, context, first_triangle, p_limits) >=
                                         candidate_cost(p_mesh, context, second_triangle, p_limits)
                                     ? first_triangle
                                     : second_triangle));
                continue;
            }
            std::vector<double> costs(control_count * control_count, std::numeric_limits<double>::infinity());
            std::vector<Index> splits(costs.size(), -1);
            for (std::size_t first_index = 0; first_index + 1 < control_count; ++first_index)
                costs[first_index * control_count + first_index + 1] = 0.;
            for (std::size_t interval_width = 2; interval_width < control_count; ++interval_width)
                for (std::size_t first_index = 0; first_index + interval_width < control_count; ++first_index)
                {
                    const std::size_t last_index = first_index + interval_width;
                    for (std::size_t split_index = first_index + 1; split_index < last_index; ++split_index)
                    {
                        const double child_cost = costs[first_index * control_count + split_index] +
                                                  costs[split_index * control_count + last_index];
                        if (!std::isfinite(child_cost))
                            continue;
                        const auto &first_parameter = parameters[first_index];
                        const auto &split_parameter = parameters[split_index];
                        const auto &last_parameter = parameters[last_index];
                        const double signed_area = (split_parameter[0] - first_parameter[0]) *
                                                       (last_parameter[1] - first_parameter[1]) -
                                                   (split_parameter[1] - first_parameter[1]) *
                                                       (last_parameter[0] - first_parameter[0]);
                        if (!(signed_area > 0.))
                            continue;
                        const Triangle triangle{p_loop[last_index], p_loop[split_index], p_loop[first_index]};
                        const double total_cost =
                            child_cost + candidate_cost(p_mesh, context, triangle, p_limits);
                        if (!forbidden_triangles.contains(triangle_key(triangle)) &&
                            total_cost < costs[first_index * control_count + last_index] &&
                            boundary_compatible(p_mesh, context, triangle, p_limits))
                        {
                            costs[first_index * control_count + last_index] = total_cost;
                            splits[first_index * control_count + last_index] =
                                static_cast<Index>(split_index);
                        }
                    }
                }
            if (splits[control_count - 1] < 0)
                throw NumericalError("No geometrically valid triangulation spans a harmonic junction disk");
            std::vector<Triangle> triangles;
            std::vector<std::array<std::size_t, 2>> pending{{0, control_count - 1}};
            while (!pending.empty())
            {
                const auto [first_index, last_index] = pending.back();
                pending.pop_back();
                if (last_index == first_index + 1)
                    continue;
                const std::size_t split_index =
                    static_cast<std::size_t>(splits[first_index * control_count + last_index]);
                triangles.push_back({p_loop[last_index], p_loop[split_index], p_loop[first_index]});
                pending.push_back({first_index, split_index});
                pending.push_back({split_index, last_index});
            }
            const auto conflict = seam_conflict(p_mesh, triangles);
            if (conflict.m_first_face < 0)
                return triangles;
            const auto &first_triangle = triangles[conflict.m_first_face];
            const auto &second_triangle = triangles[conflict.m_second_face];
            forbidden_triangles.insert(
                triangle_key(candidate_cost(p_mesh, context, first_triangle, p_limits) >=
                                     candidate_cost(p_mesh, context, second_triangle, p_limits)
                                 ? first_triangle
                                 : second_triangle));
        }
        throw NumericalError("Junction candidates exhaust the local intersection repairs");
    }

    /// Selects a valid disk, with shape-only local recovery after an angularly biased search fails.
    /// @param[in] p_loop Incident-face boundary order of the complete disk.
    /// @param[in] p_mesh Physical source and already established network faces.
    /// @param[in] p_limits Soft physical quality targets.
    /// @param[in] p_reference_triangles Optional reference disk in local boundary numbering.
    /// @return Geometrically and topologically checked local disk connectivity.
    std::vector<Triangle> SurfaceSymmetry::stitch_polygon(std::span<const Index> p_loop,
                                                          const TriangleMesh &p_mesh,
                                                          const StitchingLimits &p_limits,
                                                          std::span<const Triangle> p_reference_triangles)
    {
        try
        {
            return stitch_disk_candidate(p_loop, p_mesh, p_limits, p_reference_triangles);
        }
        catch (const NumericalError &)
        {
            if (p_limits.m_normal_cosine <= -1.)
                throw;
            auto recovery_limits = p_limits;
            recovery_limits.m_normal_cosine = -1.;
            return stitch_disk_candidate(p_loop, p_mesh, recovery_limits, p_reference_triangles);
        }
    }

    /// Solves a long interface as adjoining harmonic rectangular disk blocks.
    /// @param[in] p_first Source rail in strip traversal order.
    /// @param[in] p_second Target rail in reverse boundary traversal.
    /// @param[in] p_mesh Existing physical source and previously completed interfaces.
    /// @param[in] p_reverse Reverses output winding for a reflected source copy.
    /// @param[in] p_limits Soft physical quality targets.
    /// @return A checked strip using every input rail edge and no temporary control sites.
    std::vector<Triangle> SurfaceSymmetry::stitch_rectangular_blocks(std::span<const Index> p_first,
                                                                     std::span<const Index> p_second,
                                                                     const TriangleMesh &p_mesh,
                                                                     const bool p_reverse,
                                                                     const StitchingLimits &p_limits)
    {
        const std::size_t anchor_count = std::min(p_first.size(), p_second.size());
        if (anchor_count < 2)
            throw NumericalError("A rectangular seam has fewer than two anchors");
        std::vector<std::array<std::size_t, 2>> anchors;
        for (std::size_t anchor_index = 0; anchor_index < anchor_count; ++anchor_index)
            anchors.push_back({anchor_index * (p_first.size() - 1) / (anchor_count - 1),
                               anchor_index * (p_second.size() - 1) / (anchor_count - 1)});
        TriangleMesh current_mesh = p_mesh;
        std::vector<Triangle> result;
        std::size_t begin_anchor = 0;
        while (begin_anchor + 1 < anchor_count)
        {
            const std::size_t remaining = anchor_count - 1 - begin_anchor;
            std::size_t preferred_width = std::min(std::size_t{6}, remaining);
            if (begin_anchor == 0 && p_first.front() == p_first.back() && p_second.front() == p_second.back())
                preferred_width = std::min(preferred_width, std::max(std::size_t{1}, remaining / 2));
            std::vector<std::size_t> widths;
            for (std::size_t width = preferred_width; width > 0; --width)
                widths.push_back(width);
            for (std::size_t width = preferred_width + 1; width <= std::min(std::size_t{12}, remaining);
                 ++width)
                widths.push_back(width);
            bool accepted = false;
            for (const std::size_t width : widths)
            {
                const std::size_t end_anchor = begin_anchor + width;
                const auto &first_anchor = anchors[begin_anchor];
                const auto &last_anchor = anchors[end_anchor];
                std::vector<Index> boundary;
                for (std::size_t rail_index = first_anchor[0]; rail_index <= last_anchor[0]; ++rail_index)
                    boundary.push_back(p_first[rail_index]);
                for (std::size_t rail_index = last_anchor[1] + 1; rail_index > first_anchor[1]; --rail_index)
                    boundary.push_back(p_second[rail_index - 1]);
                if (!p_reverse)
                    std::ranges::reverse(boundary);
                try
                {
                    const auto block = stitch_polygon(boundary, current_mesh, p_limits);
                    current_mesh.m_triangles.insert(current_mesh.m_triangles.end(), block.begin(),
                                                    block.end());
                    result.insert(result.end(), block.begin(), block.end());
                    begin_anchor = end_anchor;
                    accepted = true;
                    break;
                }
                catch (const NumericalError &)
                {
                }
            }
            if (!accepted)
                throw NumericalError("No geometric rectangular seam block at anchor " +
                                     std::to_string(begin_anchor));
        }
        if (seam_conflict(p_mesh, result).m_first_face >= 0)
            throw NumericalError("Rectangular seam blocks have an internal topology or geometry conflict");
        return result;
    }

    /// Separates planar end-face runs before solving the curved connecting strip.
    /// @param[in] p_first First directed rim.
    /// @param[in] p_second Opposite rim in reverse boundary order.
    /// @param[in] p_mesh Existing physical mesh.
    /// @param[in] p_reverse Reverses the strip winding for a reflected tile.
    /// @param[in] p_limits Soft normal-angle and minimum triangle-angle targets.
    /// @return Planar interval-DP triangles followed by the normal-compatible strip path.
    std::vector<Triangle> SurfaceSymmetry::stitch_strip(std::span<const Index> p_first,
                                                        std::span<const Index> p_second,
                                                        const TriangleMesh &p_mesh, const bool p_reverse,
                                                        const StitchingLimits &p_limits)
    {
        if (p_first.size() + p_second.size() > 256)
            try
            {
                return stitch_rectangular_blocks(p_first, p_second, p_mesh, p_reverse, p_limits);
            }
            catch (const NumericalError &)
            {
            }
        try
        {
            return stitch_strip_path(p_first, p_second, p_mesh, p_reverse, p_limits);
        }
        catch (const NumericalError &)
        {
            if (p_limits.m_normal_cosine > -1.)
            {
                auto recovery_limits = p_limits;
                recovery_limits.m_normal_cosine = -1.;
                try
                {
                    return stitch_strip_path(p_first, p_second, p_mesh, p_reverse, recovery_limits);
                }
                catch (const NumericalError &)
                {
                }
            }
        }
        if (p_first.size() + p_second.size() > 24 && p_first.size() + p_second.size() <= 256)
            try
            {
                return stitch_rectangular_blocks(p_first, p_second, p_mesh, p_reverse, p_limits);
            }
            catch (const NumericalError &)
            {
            }
        // A jagged rim can contain same-side ears that a two-chain zipper
        // cannot remove. Solve the complete open disk before splitting caps.
        if (p_first.front() != p_first.back() && p_second.front() != p_second.back() &&
            p_first.size() + p_second.size() <= 128)
        {
            std::vector<Index> disk_boundary(p_first.begin(), p_first.end());
            disk_boundary.insert(disk_boundary.end(), p_second.rbegin(), p_second.rend());
            if (!p_reverse)
                std::ranges::reverse(disk_boundary);
            try
            {
                return stitch_polygon(disk_boundary, p_mesh, p_limits);
            }
            catch (const NumericalError &)
            {
            }
        }
        TriangleMesh context = p_mesh;
        std::vector<Index> first(p_first.begin(), p_first.end()), second(p_second.begin(), p_second.end());
        std::vector<Triangle> result;
        for (const bool from_end : {false, true})
        {
            const auto edges = incident_faces(context);
            const auto vertex_at = [&](const std::vector<Index> &p_rim, std::size_t p_index) {
                return from_end ? p_rim[p_rim.size() - 1 - p_index] : p_rim[p_index];
            };
            const auto initial = edges.find(std::minmax(vertex_at(first, 0), vertex_at(first, 1)));
            Point3 origin = context.m_vertices[vertex_at(first, 0)];
            Point3 reference_normal{};
            if (initial != edges.end() && initial->second.size() == 1)
            {
                const auto reference = context.m_triangles[initial->second.front()];
                reference_normal = normal(context.m_vertices[reference[0]], context.m_vertices[reference[1]],
                                          context.m_vertices[reference[2]]);
            }
            else
                reference_normal = normal(origin, context.m_vertices[vertex_at(first, 1)],
                                          context.m_vertices[vertex_at(second, 0)]);
            if (length(reference_normal) == 0.)
                continue;
            const auto unit_normal = unit_direction(reference_normal);
            const double scale =
                std::max({length(difference(origin, context.m_vertices[vertex_at(first, 1)])),
                          length(difference(origin, context.m_vertices[vertex_at(second, 0)])), 1.});
            std::array<std::size_t, 2> ends{};
            for (std::size_t side = 0; side < 2; ++side)
            {
                const auto &rim = side == 0 ? first : second;
                for (std::size_t position = 1; position < rim.size(); ++position)
                {
                    const auto start = vertex_at(rim, position - 1), end = vertex_at(rim, position);
                    const auto found = edges.find(std::minmax(start, end));
                    if (std::abs(dot_product(unit_normal, difference(context.m_vertices[start], origin))) >
                            1e-8 * scale ||
                        std::abs(dot_product(unit_normal, difference(context.m_vertices[end], origin))) >
                            1e-8 * scale)
                        break;
                    if (found != edges.end())
                    {
                        if (found->second.size() != 1)
                            break;
                        const auto &face = context.m_triangles[found->second.front()];
                        const auto face_normal =
                            normal(context.m_vertices[face[0]], context.m_vertices[face[1]],
                                   context.m_vertices[face[2]]);
                        if (std::abs(dot_product(unit_normal, face_normal)) <
                            (1. - 1e-9) * length(face_normal))
                            break;
                    }
                    ends[side] = position;
                }
            }
            if (ends[0] < 2 || ends[1] < 2 || ends[0] + 1 == first.size() || ends[1] + 1 == second.size())
                continue;
            std::vector<Index> polygon;
            for (std::size_t position = 0; position <= ends[0]; ++position)
                polygon.push_back(vertex_at(first, position));
            for (std::size_t position = ends[1] + 1; position > 0; --position)
                polygon.push_back(vertex_at(second, position - 1));
            if (p_reverse == from_end)
                std::ranges::reverse(polygon);
            auto cap = stitch_polygon(polygon, context, p_limits);
            context.m_triangles.insert(context.m_triangles.end(), cap.begin(), cap.end());
            result.insert(result.end(), cap.begin(), cap.end());
            if (from_end)
            {
                first.resize(first.size() - ends[0]);
                second.resize(second.size() - ends[1]);
            }
            else
            {
                first.erase(first.begin(), first.begin() + ends[0]);
                second.erase(second.begin(), second.begin() + ends[1]);
            }
        }
        auto strip = stitch_strip_path(first, second, context, p_reverse, p_limits);
        result.insert(result.end(), strip.begin(), strip.end());
        return result;
    }

    /// Optimizes junctions and adjoining strips together through overlapping harmonic disk pockets.
    /// @param[in] p_mesh Owned complete network candidate before acceptance.
    /// @param[in] p_preserved_faces Leading copied source and prescribed faces protected from changes.
    /// @param[in] p_limits Soft physical quality preferences.
    /// @return Improved connectivity with identical controls and identical leading source faces.
    TriangleMesh SurfaceSymmetry::optimize_network(TriangleMesh p_mesh, const std::size_t p_preserved_faces,
                                                   const StitchingLimits &p_limits)
    {
        HalfEdgeMesh topology(p_mesh.m_vertices.size(), p_mesh.m_triangles);
        /// Extracts a boundary-only disk from a small connected face selection.
        /// @param[in] p_face_indices Selected network faces in current global numbering.
        /// @return Disk boundary in selected-face winding, or an empty boundary for other topologies.
        const auto disk_boundary = [&](const std::vector<Index> &p_face_indices) {
            std::vector<Triangle> local_triangles;
            std::set<Index> local_controls;
            for (const Index face_index : p_face_indices)
            {
                local_triangles.push_back(p_mesh.m_triangles[face_index]);
                local_controls.insert(p_mesh.m_triangles[face_index].begin(),
                                      p_mesh.m_triangles[face_index].end());
            }
            if (local_controls.size() != local_triangles.size() + 2)
                return std::vector<Index>{};
            try
            {
                const HalfEdgeMesh local_topology(p_mesh.m_vertices.size(), std::move(local_triangles));
                const auto boundaries = local_topology.boundary_loops();
                if (boundaries.size() == 1 && boundaries.front().size() == local_controls.size())
                    return boundaries.front();
            }
            catch (const std::invalid_argument &)
            {
            }
            return std::vector<Index>{};
        };
        for (std::size_t sweep_index = 0; sweep_index < 2; ++sweep_index)
        {
            std::vector<std::pair<double, Index>> ranked_faces;
            for (std::size_t face_index = p_preserved_faces; face_index < p_mesh.m_triangles.size();
                 ++face_index)
                ranked_faces.emplace_back(-1. / triangle_score(p_mesh, p_mesh.m_triangles[face_index]),
                                          static_cast<Index>(face_index));
            std::ranges::sort(ranked_faces);
            std::vector<char> processed(p_mesh.m_triangles.size());
            bool improved = false;
            for (const auto &[priority, root_face] : ranked_faces)
            {
                if (processed[root_face])
                    continue;
                std::vector<Index> selected_faces{root_face};
                std::deque<Index> frontier{root_face};
                while (!frontier.empty() && selected_faces.size() < 8)
                {
                    const Index face_index = frontier.front();
                    frontier.pop_front();
                    for (std::size_t corner_index = 0; corner_index < 3 && selected_faces.size() < 8;
                         ++corner_index)
                    {
                        const Index opposite_edge =
                            topology.twin(static_cast<Index>(3 * face_index + corner_index));
                        if (opposite_edge < 0)
                            continue;
                        const Index neighbor_face = opposite_edge / 3;
                        if (static_cast<std::size_t>(neighbor_face) < p_preserved_faces ||
                            processed[neighbor_face] ||
                            std::ranges::find(selected_faces, neighbor_face) != selected_faces.end())
                            continue;
                        auto candidate_selection = selected_faces;
                        candidate_selection.push_back(neighbor_face);
                        if (!disk_boundary(candidate_selection).empty())
                        {
                            selected_faces.push_back(neighbor_face);
                            frontier.push_back(neighbor_face);
                        }
                    }
                }
                for (const Index face_index : selected_faces)
                    processed[face_index] = true;
                if (selected_faces.size() < 2)
                    continue;
                auto boundary = disk_boundary(selected_faces);
                std::ranges::reverse(boundary);
                TriangleMesh remaining_mesh;
                remaining_mesh.m_vertices = p_mesh.m_vertices;
                remaining_mesh.m_triangles.reserve(p_mesh.m_triangles.size() - selected_faces.size());
                for (std::size_t face_index = 0; face_index < p_mesh.m_triangles.size(); ++face_index)
                    if (std::ranges::find(selected_faces, static_cast<Index>(face_index)) ==
                        selected_faces.end())
                        remaining_mesh.m_triangles.push_back(p_mesh.m_triangles[face_index]);
                std::vector<Triangle> reference_triangles, old_triangles;
                for (const Index face_index : selected_faces)
                {
                    const auto &triangle = p_mesh.m_triangles[face_index];
                    old_triangles.push_back(triangle);
                    Triangle reference{};
                    for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                        reference[2 - corner_index] = static_cast<Index>(
                            std::ranges::find(boundary, triangle[corner_index]) - boundary.begin());
                    reference_triangles.push_back(reference);
                }
                try
                {
                    const auto replacement =
                        stitch_polygon(boundary, remaining_mesh, p_limits, reference_triangles);
                    const auto context = stitching_context(remaining_mesh, boundary);
                    /// Scores a whole disk including its internal normal transitions.
                    /// @param[in] p_triangles Existing or replacement disk connectivity.
                    /// @return Total physical distortion and soft boundary/normal penalties.
                    const auto disk_cost = [&](const std::vector<Triangle> &p_triangles) {
                        double total_cost = 0.;
                        for (std::size_t first_index = 0; first_index < p_triangles.size(); ++first_index)
                        {
                            const auto &first_triangle = p_triangles[first_index];
                            total_cost += candidate_cost(remaining_mesh, context, first_triangle, p_limits);
                            for (std::size_t second_index = 0; second_index < first_index; ++second_index)
                            {
                                const auto &second_triangle = p_triangles[second_index];
                                const std::size_t shared_count =
                                    std::ranges::count_if(first_triangle, [&](const Index p_control_index) {
                                        return std::ranges::find(second_triangle, p_control_index) !=
                                               second_triangle.end();
                                    });
                                if (shared_count != 2)
                                    continue;
                                total_cost +=
                                    normal_transition_cost(p_mesh, first_triangle, second_triangle, p_limits);
                            }
                        }
                        return total_cost;
                    };
                    if (replacement.size() != selected_faces.size() ||
                        !(disk_cost(replacement) < disk_cost(old_triangles) * (1. - 1e-10)))
                        continue;
                    bool valid = true;
                    for (std::size_t first_index = 0; first_index < replacement.size() && valid;
                         ++first_index)
                        for (std::size_t second_index = 0; second_index < first_index; ++second_index)
                            if (intersecting_interiors(p_mesh.m_vertices, replacement[first_index],
                                                       replacement[second_index]))
                            {
                                valid = false;
                                break;
                            }
                    if (!valid)
                        continue;
                    for (std::size_t face_index = 0; face_index < selected_faces.size(); ++face_index)
                        p_mesh.m_triangles[selected_faces[face_index]] = replacement[face_index];
                    topology = HalfEdgeMesh(p_mesh.m_vertices.size(), p_mesh.m_triangles);
                    improved = true;
                }
                catch (const NumericalError &)
                {
                    // A chart is a local proposal. Keep the current valid network on failure.
                }
            }
            if (!improved)
                break;
        }
        return p_mesh;
    }

    /// Closes junction loops between stitched boundary strips using their existing rim vertices.
    /// @param[in] p_mesh Copied source faces and inter-patch strips.
    /// @param[in] p_patch Original boundary vertex provenance.
    /// @param[in] p_group Copy transformations.
    /// @param[in] p_limits Soft normal-angle and minimum triangle-angle targets.
    /// @return Closed mesh with the original vertices and source faces preserved.
    TriangleMesh SurfaceSymmetry::close_junctions(TriangleMesh p_mesh, const SymmetryPatch &p_patch,
                                                  std::span<const AffineTransform> p_group,
                                                  const StitchingLimits &p_limits)
    {
        std::map<std::pair<Index, Index>, std::vector<std::pair<Index, Index>>> directed_edges;
        std::set<std::pair<Index, Index>> existing;
        for (const auto &face : p_mesh.m_triangles)
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto start = face[corner], end = face[(corner + 1) % 3];
                const auto key = std::minmax(start, end);
                auto &incidents = directed_edges[key];
                incidents.emplace_back(start, end);
                if (incidents.size() > 2 || (incidents.size() == 2 && incidents[0].first == start))
                    throw NumericalError("Symmetry strips have inconsistent edge incidence");
                existing.insert(key);
            }
        std::multimap<Index, Index> boundary;
        for (const auto &[key, incidents] : directed_edges)
            if (incidents.size() == 1)
                boundary.emplace(incidents.front());
        std::vector<std::vector<Index>> loops;
        while (!boundary.empty())
        {
            std::vector<Index> loop;
            const auto start = boundary.begin()->first;
            auto vertex = start;
            do
            {
                loop.push_back(vertex);
                const auto next = boundary.find(vertex);
                if (next == boundary.end() || loop.size() > directed_edges.size())
                    throw NumericalError("Symmetry junction boundary is open");
                vertex = next->second;
                boundary.erase(next);
            } while (vertex != start);
            loops.push_back(std::move(loop));
        }
        std::map<std::vector<Index>, std::size_t> loop_indices;
        for (std::size_t index = 0; index < loops.size(); ++index)
        {
            auto key = loops[index];
            std::ranges::sort(key);
            loop_indices.emplace(std::move(key), index);
        }
        std::set<std::array<Index, 2>> corners(p_patch.m_corner_neighbors.begin(),
                                               p_patch.m_corner_neighbors.end());
        std::vector<char> joined(loops.size());
        const auto count = p_patch.m_mesh.m_vertices.size();
        for (std::size_t index = 0; index < loops.size(); ++index)
        {
            if (joined[index])
                continue;
            const auto &loop = loops[index];
            for (const auto &[primary, neighbor] : p_patch.m_corner_neighbors)
            {
                if (static_cast<std::size_t>(primary) != static_cast<std::size_t>(loop.front()) % count ||
                    determinant(p_group[neighbor]) > 0)
                    continue;
                std::vector<Index> image;
                for (const auto vertex : loop)
                {
                    const Index local = static_cast<Index>(vertex % count);
                    if (!corners.contains({local, neighbor}))
                        break;
                    const auto tile = vertex / count;
                    const auto other = transform_index(p_group, compose(p_group[tile], p_group[neighbor]));
                    image.push_back(static_cast<Index>(other * count + local));
                }
                if (image.size() != loop.size())
                    continue;
                auto key = image;
                std::ranges::sort(key);
                const auto found = loop_indices.find(key);
                if (found == loop_indices.end() || found->second == index || joined[found->second])
                    continue;
                const auto &other_loop = loops[found->second];
                bool compatible = true;
                for (std::size_t edge = 0; edge < image.size(); ++edge)
                {
                    const auto next = (edge + 1) % image.size();
                    const auto position = std::ranges::find(other_loop, image[next]) - other_loop.begin();
                    if (other_loop[(position + 1) % other_loop.size()] != image[edge])
                        compatible = false;
                }
                if (!compatible)
                    continue;
                std::vector<Index> first(loop.rbegin(), loop.rend()), second(image.rbegin(), image.rend());
                first.push_back(first.front());
                second.push_back(second.front());
                auto strip = stitch_strip(first, second, p_mesh, false, p_limits);
                p_mesh.m_triangles.insert(p_mesh.m_triangles.end(), strip.begin(), strip.end());
                joined[index] = joined[found->second] = true;
                break;
            }
        }
        for (std::size_t index = 0; index < loops.size(); ++index)
        {
            if (joined[index])
                continue;
            const auto cap = stitch_polygon(loops[index], p_mesh, p_limits);
            p_mesh.m_triangles.insert(p_mesh.m_triangles.end(), cap.begin(), cap.end());
        }
        const HalfEdgeMesh topology(p_mesh.m_vertices.size(), p_mesh.m_triangles);
        if (!topology.boundary_loops().empty() ||
            p_mesh.m_triangles.size() + 4 != 2 * p_mesh.m_vertices.size())
            throw NumericalError("Symmetry stitching did not close a genus-zero mesh: vertices=" +
                                 std::to_string(p_mesh.m_vertices.size()) +
                                 " faces=" + std::to_string(p_mesh.m_triangles.size()));
        return p_mesh;
    }

    double SurfaceSymmetry::CuttingPlane::signed_distance(const Point3 &p_point) const noexcept
    {
        return dot_product(m_normal, p_point) - m_offset;
    }

    /// Lists inward bisectors indexed by the neighboring group element.
    /// @param[in] p_group Finite group with identity first.
    /// @param[in] p_center Common fixed point.
    /// @param[in] p_direction Interior primary direction.
    /// @return One plane for every nonidentity element, in group order.
    std::vector<SurfaceSymmetry::CuttingPlane> SurfaceSymmetry::cutting_planes(
        std::span<const AffineTransform> p_group, const Point3 &p_center, const Point3 &p_direction)
    {
        std::vector<CuttingPlane> planes;
        for (const auto &transform : p_group.subspan(1))
        {
            const auto difference_vector =
                difference(p_direction, apply_transform(transform, p_direction, true));
            if (length(difference_vector) < 1e-9)
                throw std::invalid_argument("Primary direction must lie inside one chamber");
            const auto normal = unit_direction(difference_vector);
            planes.emplace_back(normal, dot_product(normal, p_center));
        }
        return planes;
    }

    /// Identifies the bisectors with a two-dimensional boundary inside the primary cone.
    /// @param[in] p_planes All inward group bisectors.
    /// @param[in] p_direction Interior primary direction.
    /// @return A flag for each actual neighboring chamber.
    std::vector<char> SurfaceSymmetry::active_boundaries(std::span<const CuttingPlane> p_planes,
                                                         const Point3 &p_direction)
    {
        std::vector<char> active(p_planes.size());
        if (p_planes.size() == 1)
        {
            active.front() = true;
            return active;
        }
        for (std::size_t plane = 0; plane < p_planes.size(); ++plane)
        {
            const auto &normal = p_planes[plane].m_normal;
            std::vector<Point3> candidates{
                add_scaled(p_direction, -dot_product(p_direction, normal), normal)};
            for (const auto &other : p_planes)
            {
                const auto ray = cross_product(normal, other.m_normal);
                candidates.push_back(ray);
                candidates.push_back(add_scaled({}, -1., ray));
            }
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                Point3 coordinate{};
                coordinate[axis] = 1.;
                const auto ray = add_scaled(coordinate, -dot_product(coordinate, normal), normal);
                candidates.push_back(ray);
                candidates.push_back(add_scaled({}, -1., ray));
            }
            Point3 interior{};
            for (const auto &candidate : candidates)
                if (length(candidate) > 1e-10 &&
                    std::ranges::all_of(p_planes, [&](const CuttingPlane &p_other) {
                        return dot_product(candidate, p_other.m_normal) >= -1e-9 * length(candidate);
                    }))
                    interior = add_scaled(interior, 1., unit_direction(candidate));
            if (length(interior) < 1e-9)
                continue;
            active[plane] = true;
            for (std::size_t other = 0; other < p_planes.size(); ++other)
                if (other != plane && dot_product(interior, p_planes[other].m_normal) <= 1e-9)
                    active[plane] = false;
        }
        return active;
    }

    SurfaceSymmetry::SymmetryPatch SurfaceSymmetry::extract_patch(const SurfaceSnapshot &p_source,
                                                 std::span<const AffineTransform> p_group,
                                                 const Point3 &p_center, const Point3 &p_direction,
                                                 const double p_spacing, const double p_margin,
                                                 std::span<const Index> p_fixed_indices) const
    {
        const auto planes = cutting_planes(p_group, p_center, p_direction);
        const auto active = active_boundaries(planes, p_direction);
        const auto &source = p_source.m_control_mesh;
        const double tolerance = p_spacing * 1e-8;
        std::vector<double> clearance(source.m_vertices.size(), std::numeric_limits<double>::infinity());
        for (std::size_t vertex = 0; vertex < clearance.size(); ++vertex)
            for (const auto &plane : planes)
                clearance[vertex] =
                    std::min(clearance[vertex], plane.signed_distance(source.m_vertices[vertex]));
        std::vector<char> fixed(source.m_vertices.size());
        for (const Index vertex : p_fixed_indices)
        {
            if (vertex < 0 || std::size_t(vertex) >= fixed.size())
                throw std::invalid_argument("Invalid fixed control index");
            fixed[vertex] = true;
        }
        const auto region = cut_primary_region(source, clearance, p_margin, tolerance, p_fixed_indices);
        SymmetryPatch patch;
        std::vector<Index> local(source.m_vertices.size(), -1);
        for (std::size_t vertex = 0; vertex < local.size(); ++vertex)
            if (region.m_retained_vertices[vertex])
            {
                local[vertex] = static_cast<Index>(patch.m_mesh.m_vertices.size());
                patch.m_mesh.m_vertices.push_back(source.m_vertices[vertex]);
                patch.m_source_indices.push_back(static_cast<Index>(vertex));
            }
        for (std::size_t face_index = 0; face_index < source.m_triangles.size(); ++face_index)
            if (region.m_retained_faces[face_index])
            {
                const auto &face = source.m_triangles[face_index];
                patch.m_mesh.m_triangles.push_back({local[face[0]], local[face[1]], local[face[2]]});
            }
        for (const auto &[start, end, outside] : region.m_boundary_edges)
        {
            const auto midpoint = add_scaled(source.m_vertices[start], .5,
                                             difference(source.m_vertices[end], source.m_vertices[start]));
            Index neighbor = -1;
            double best = std::numeric_limits<double>::infinity();
            for (std::size_t plane = 0; plane < planes.size(); ++plane)
            {
                if (!active[plane])
                    continue;
                const double middle_distance = planes[plane].signed_distance(midpoint);
                const double outside_distance = planes[plane].signed_distance(source.m_vertices[outside]);
                if (outside_distance >= middle_distance - tolerance)
                    continue;
                const double score = middle_distance / (middle_distance - outside_distance);
                if (score < best)
                {
                    best = score;
                    neighbor = static_cast<Index>(plane + 1);
                }
            }
            if (neighbor < 0)
                for (std::size_t plane_index = 0; plane_index < planes.size(); ++plane_index)
                    if (active[plane_index] && planes[plane_index].signed_distance(midpoint) < best)
                    {
                        best = planes[plane_index].signed_distance(midpoint);
                        neighbor = static_cast<Index>(plane_index + 1);
                    }
            if (neighbor < 0)
                throw NumericalError("A cut edge has no neighboring chamber");
            patch.m_boundary_edges.push_back({local[start], local[end], neighbor});
        }
        // Two omitted faces on the same wall do not form two distinct ports.
        // Keep a coarse spine only where its two sides face different chambers.
        std::map<std::pair<Index, Index>, std::vector<std::array<Index, 3>>> boundary_sides;
        for (const auto &boundary_edge : patch.m_boundary_edges)
            boundary_sides[std::minmax(boundary_edge[0], boundary_edge[1])].push_back(boundary_edge);
        patch.m_boundary_edges.clear();
        for (const auto &[edge_key, sides] : boundary_sides)
            if (!(sides.size() == 2 && sides[0][2] == sides[1][2]))
                patch.m_boundary_edges.insert(patch.m_boundary_edges.end(), sides.begin(), sides.end());
        std::vector<char> used_controls(patch.m_mesh.m_vertices.size());
        for (const auto &triangle : patch.m_mesh.m_triangles)
            for (const Index control_index : triangle)
                used_controls[control_index] = true;
        for (const auto &boundary_edge : patch.m_boundary_edges)
            used_controls[boundary_edge[0]] = used_controls[boundary_edge[1]] = true;
        std::vector<Index> compact_indices(used_controls.size(), -1);
        std::vector<Point3> compact_positions;
        std::vector<Index> compact_sources;
        for (std::size_t control_index = 0; control_index < used_controls.size(); ++control_index)
            if (used_controls[control_index])
            {
                compact_indices[control_index] = static_cast<Index>(compact_positions.size());
                compact_positions.push_back(patch.m_mesh.m_vertices[control_index]);
                compact_sources.push_back(patch.m_source_indices[control_index]);
            }
        for (auto &triangle : patch.m_mesh.m_triangles)
            for (auto &control_index : triangle)
                control_index = compact_indices[control_index];
        for (auto &boundary_edge : patch.m_boundary_edges)
        {
            boundary_edge[0] = compact_indices[boundary_edge[0]];
            boundary_edge[1] = compact_indices[boundary_edge[1]];
        }
        for (auto &control_index : local)
            if (control_index >= 0)
                control_index = compact_indices[control_index];
        patch.m_mesh.m_vertices = std::move(compact_positions);
        patch.m_source_indices = std::move(compact_sources);
        std::set<std::array<Index, 2>> corners;
        for (const auto &face : source.m_triangles)
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto vertex = face[corner], outside = face[(corner + 1) % 3];
                if (local[vertex] < 0)
                    continue;
                for (std::size_t plane = 0; plane < planes.size(); ++plane)
                    if (active[plane] &&
                        planes[plane].signed_distance(source.m_vertices[outside]) <= tolerance)
                        corners.insert({local[vertex], static_cast<Index>(plane + 1)});
            }
        patch.m_corner_neighbors.assign(corners.begin(), corners.end());
        std::vector<Index> prescribed(p_fixed_indices.begin(), p_fixed_indices.end());
        std::stable_sort(prescribed.begin(), prescribed.end(), [&](Index p_first, Index p_second) {
            return source.m_vertices[p_first][0] < source.m_vertices[p_second][0];
        });
        std::vector<Index> prescribed_images(source.m_vertices.size(), -1);
        const auto primary_count = patch.m_source_indices.size();
        for (std::size_t primary = 0; primary < primary_count; ++primary)
            if (fixed[patch.m_source_indices[primary]])
                for (std::size_t tile = 0; tile < p_group.size(); ++tile)
                {
                    const auto image = apply_transform(p_group[tile], patch.m_mesh.m_vertices[primary]);
                    auto candidate =
                        std::lower_bound(prescribed.begin(), prescribed.end(), image[0] - tolerance,
                                         [&](Index p_vertex, double p_coordinate) {
                                             return source.m_vertices[p_vertex][0] < p_coordinate;
                                         });
                    for (; candidate != prescribed.end() &&
                           source.m_vertices[*candidate][0] <= image[0] + tolerance;
                         ++candidate)
                        if (length(difference(source.m_vertices[*candidate], image)) <= tolerance)
                        {
                            prescribed_images[*candidate] =
                                static_cast<Index>(tile * primary_count + primary);
                            break;
                        }
                }
        const bool complete_fixed_orbits = std::ranges::all_of(
            p_fixed_indices, [&](Index p_vertex) { return prescribed_images[p_vertex] >= 0; });
        for (const auto &face : source.m_triangles)
            if (complete_fixed_orbits && std::ranges::all_of(face, [&](Index p_vertex) {
                    return fixed[p_vertex] && prescribed_images[p_vertex] >= 0;
                }))
            {
                const Triangle image{prescribed_images[face[0]], prescribed_images[face[1]],
                                     prescribed_images[face[2]]};
                if (image[0] / primary_count != image[1] / primary_count ||
                    image[1] / primary_count != image[2] / primary_count)
                    patch.m_fixed_triangles.push_back(image);
            }
        return patch;
    }

    std::vector<Index> SurfaceSymmetry::minimum_assignment(const std::span<const double> p_costs, const std::size_t p_count)
    {
        if (p_count > static_cast<std::size_t>(std::numeric_limits<Index>::max()) ||
            (p_count && p_count > std::numeric_limits<std::size_t>::max() / p_count) ||
            p_costs.size() != p_count * p_count)
            throw std::invalid_argument("Invalid assignment matrix size");
        std::vector<double> row_potentials(p_count + 1), column_potentials(p_count + 1);
        std::vector<std::size_t> assigned_rows(p_count + 1), predecessors(p_count + 1);
        for (std::size_t row_index = 1; row_index <= p_count; ++row_index)
        {
            assigned_rows[0] = row_index;
            std::size_t current_column = 0;
            std::vector<double> distances(p_count + 1, std::numeric_limits<double>::infinity());
            std::vector<char> visited(p_count + 1);
            do
            {
                visited[current_column] = true;
                const std::size_t current_row = assigned_rows[current_column];
                double increment = std::numeric_limits<double>::infinity();
                std::size_t next_column = 0;
                for (std::size_t column_index = 1; column_index <= p_count; ++column_index)
                    if (!visited[column_index])
                    {
                        const double reduced_cost = p_costs[(current_row - 1) * p_count + column_index - 1] -
                                                    row_potentials[current_row] -
                                                    column_potentials[column_index];
                        if (reduced_cost < distances[column_index])
                        {
                            distances[column_index] = reduced_cost;
                            predecessors[column_index] = current_column;
                        }
                        if (distances[column_index] < increment)
                        {
                            increment = distances[column_index];
                            next_column = column_index;
                        }
                    }
                if (!std::isfinite(increment))
                    throw NumericalError("Symmetry seam ports have no complete compatible assignment");
                for (std::size_t column_index = 0; column_index <= p_count; ++column_index)
                    if (visited[column_index])
                    {
                        row_potentials[assigned_rows[column_index]] += increment;
                        column_potentials[column_index] -= increment;
                    }
                    else
                        distances[column_index] -= increment;
                current_column = next_column;
            } while (assigned_rows[current_column] != 0);
            do
            {
                const std::size_t previous_column = predecessors[current_column];
                assigned_rows[current_column] = assigned_rows[previous_column];
                current_column = previous_column;
            } while (current_column != 0);
        }
        std::vector<Index> result(p_count, -1);
        for (std::size_t column_index = 1; column_index <= p_count; ++column_index)
            result[assigned_rows[column_index] - 1] = static_cast<Index>(column_index - 1);
        return result;
    }

    std::vector<SurfaceSymmetry::SeamInterface> SurfaceSymmetry::pair_interfaces(
        const SymmetryPatch &p_patch, const std::span<const AffineTransform> p_group,
        const TriangleMesh &p_mesh) const
    {
        const std::size_t primary_count = p_patch.m_mesh.m_vertices.size();
        const auto existing_edges = incident_faces(p_mesh);
        /// Collects wall chains still open after prescribed fixed connections.
        /// @param[in] p_copy_index Physical group copy.
        /// @param[in] p_neighbor_index Wall leading to its neighboring copy.
        /// @return Oriented local-control chains for this wall.
        const auto open_chains = [&](const std::size_t p_copy_index, const Index p_neighbor_index) {
            std::vector<std::array<Index, 3>> open_edges;
            for (const auto &boundary_edge : p_patch.m_boundary_edges)
                if (boundary_edge[2] == p_neighbor_index)
                {
                    const auto found = existing_edges.find(
                        std::minmax(static_cast<Index>(p_copy_index * primary_count + boundary_edge[0]),
                                    static_cast<Index>(p_copy_index * primary_count + boundary_edge[1])));
                    if (found == existing_edges.end() || found->second.size() < 2)
                        open_edges.push_back(boundary_edge);
                }
            return seam_chains(open_edges, p_neighbor_index);
        };
        std::vector<SeamInterface> result;
        for (std::size_t neighbor_index = 1; neighbor_index < p_group.size(); ++neighbor_index)
        {
            const auto inverse_position =
                std::ranges::find_if(p_group, [&](const AffineTransform &p_transform) {
                    return equivalent_transform(compose(p_group[neighbor_index], p_transform), identity);
                });
            if (inverse_position == p_group.end())
                throw NumericalError("A symmetry seam wall has no inverse");
            const Index inverse_index = static_cast<Index>(inverse_position - p_group.begin());
            const bool mirror_wall = static_cast<std::size_t>(inverse_index) == neighbor_index &&
                                     std::abs(p_group[neighbor_index][0] + p_group[neighbor_index][5] +
                                              p_group[neighbor_index][10] - 1.) < 1e-8;
            for (std::size_t copy_index = 0; copy_index < p_group.size(); ++copy_index)
            {
                const Index target_copy =
                    transform_index(p_group, compose(p_group[copy_index], p_group[neighbor_index]));
                if (copy_index > static_cast<std::size_t>(target_copy))
                    continue;
                const auto first_chains = open_chains(copy_index, static_cast<Index>(neighbor_index));
                const auto second_chains = open_chains(target_copy, inverse_index);
                const std::size_t chain_count = first_chains.size();
                if (chain_count != second_chains.size())
                    throw NumericalError("Inverse symmetry walls have different numbers of open ports");
                std::vector<double> assignment_costs(chain_count * chain_count,
                                                     std::numeric_limits<double>::infinity());
                std::vector<SeamInterface> candidate_interfaces(chain_count * chain_count);
                for (std::size_t first_index = 0; first_index < chain_count; ++first_index)
                {
                    const auto &first_chain = first_chains[first_index];
                    const bool closed = first_chain.front() == first_chain.back();
                    auto first_key = first_chain;
                    std::ranges::sort(first_key);
                    const bool has_exact_partner =
                        mirror_wall &&
                        std::ranges::any_of(second_chains, [&](const std::vector<Index> &p_chain) {
                            auto candidate_key = p_chain;
                            std::ranges::sort(candidate_key);
                            return candidate_key == first_key;
                        });
                    for (std::size_t second_index = 0; second_index < chain_count; ++second_index)
                    {
                        auto second_chain = second_chains[second_index];
                        if ((second_chain.front() == second_chain.back()) != closed)
                            continue;
                        auto second_key = second_chain;
                        std::ranges::sort(second_key);
                        if (has_exact_partner && first_key != second_key)
                            continue;
                        if (determinant(p_group[neighbor_index]) > 0.)
                            std::ranges::reverse(second_chain);
                        if (closed)
                            second_chain.pop_back();
                        std::vector<std::pair<double, std::size_t>> ranked_phases;
                        const std::size_t phase_count = closed ? second_chain.size() : 1;
                        for (std::size_t phase_index = 0; phase_index < phase_count; ++phase_index)
                        {
                            if (has_exact_partner && second_chain[phase_index] != first_chain.front())
                                continue;
                            double phase_cost = 0.;
                            constexpr std::size_t sample_count = 12;
                            for (std::size_t sample_index = 0; sample_index < sample_count; ++sample_index)
                            {
                                const std::size_t first_site =
                                    sample_index * (first_chain.size() - 1) / (sample_count - 1);
                                const std::size_t second_site =
                                    closed ? (phase_index +
                                              sample_index * second_chain.size() / (sample_count - 1)) %
                                                 second_chain.size()
                                           : sample_index * (second_chain.size() - 1) / (sample_count - 1);
                                const auto displacement = difference(
                                    p_mesh.m_vertices[copy_index * primary_count + first_chain[first_site]],
                                    p_mesh
                                        .m_vertices[target_copy * primary_count + second_chain[second_site]]);
                                phase_cost += dot_product(displacement, displacement);
                            }
                            ranked_phases.emplace_back(phase_cost, phase_index);
                        }
                        std::ranges::sort(ranked_phases);
                        if (ranked_phases.empty())
                            continue;
                        const std::size_t matrix_position = first_index * chain_count + second_index;
                        assignment_costs[matrix_position] = ranked_phases.front().first;
                        auto &interface = candidate_interfaces[matrix_position];
                        interface.m_source_copy = static_cast<Index>(copy_index);
                        interface.m_target_copy = target_copy;
                        interface.m_source_neighbor = static_cast<Index>(neighbor_index);
                        interface.m_target_neighbor = inverse_index;
                        interface.m_reverse_faces = determinant(p_group[copy_index]) < 0.;
                        for (const Index control_index : first_chain)
                            interface.m_first_chain.push_back(
                                static_cast<Index>(copy_index * primary_count + control_index));
                        for (std::size_t rank_index = 0;
                             rank_index < std::min(std::size_t{3}, ranked_phases.size()); ++rank_index)
                        {
                            const std::size_t phase_index = ranked_phases[rank_index].second;
                            auto &candidate = interface.m_second_candidates.emplace_back();
                            for (std::size_t site_index = 0; site_index < second_chain.size(); ++site_index)
                                candidate.push_back(static_cast<Index>(
                                    target_copy * primary_count +
                                    second_chain[(site_index + phase_index) % second_chain.size()]));
                            if (closed)
                                candidate.push_back(candidate.front());
                        }
                    }
                }
                const auto assignment = minimum_assignment(assignment_costs, chain_count);
                for (std::size_t first_index = 0; first_index < chain_count; ++first_index)
                    result.push_back(
                        std::move(candidate_interfaces[first_index * chain_count + assignment[first_index]]));
            }
        }
        return result;
    }

    SymmetricMesh SurfaceSymmetry::copy_and_stitch(const SymmetryPatch &p_patch,
                                                   std::span<const AffineTransform> p_group,
                                                   const StitchingLimits &p_limits) const
    {
        SymmetricMesh result;
        auto &mesh = result.m_mesh;
        const auto count = p_patch.m_mesh.m_vertices.size();
        if (count < 2 || count > std::size_t(std::numeric_limits<Index>::max()) / p_group.size())
            throw std::invalid_argument("Primary region has too few controls or exceeds the index range");
        result.m_correspondence.m_relations.resize(count * p_group.size());
        for (std::size_t tile = 0; tile < p_group.size(); ++tile)
        {
            const auto &transform = p_group[tile];
            std::array<double, 16> matrix{};
            std::ranges::copy(transform, matrix.begin());
            matrix[15] = 1.;
            result.m_correspondence.m_transforms.push_back(matrix);
            for (std::size_t primary = 0; primary < count; ++primary)
            {
                const Index image = static_cast<Index>(tile * count + primary);
                mesh.m_vertices.push_back(apply_transform(transform, p_patch.m_mesh.m_vertices[primary]));
                result.m_correspondence.m_relations[primary * p_group.size() + tile] = {
                    static_cast<Index>(primary), image, static_cast<Index>(tile)};
            }
            for (auto face : p_patch.m_mesh.m_triangles)
            {
                for (auto &corner : face)
                    corner += static_cast<Index>(tile * count);
                if (determinant(transform) < 0)
                    std::swap(face[0], face[2]);
                mesh.m_triangles.push_back(face);
            }
        }
        if (p_limits.m_preserve_fixed_connectivity)
            mesh.m_triangles.insert(mesh.m_triangles.end(), p_patch.m_fixed_triangles.begin(),
                                    p_patch.m_fixed_triangles.end());
        const auto preserved_faces = mesh.m_triangles.size();
        mesh = complete_planar_junctions(std::move(mesh), p_limits);
        const auto interfaces = pair_interfaces(p_patch, p_group, mesh);
        const auto &limits = p_limits;
        const TriangleMesh source_mesh = mesh;
        try
        {
            for (const auto &interface : interfaces)
            {
                double best_cost = std::numeric_limits<double>::infinity();
                std::vector<Triangle> selected_strip;
                std::string failure_reason;
                const auto context =
                    stitching_context(mesh, interface.m_first_chain, interface.m_second_candidates.front());
                for (const auto &second_chain : interface.m_second_candidates)
                    try
                    {
                        auto candidate = stitch_strip(interface.m_first_chain, second_chain, mesh,
                                                      interface.m_reverse_faces, limits);
                        double total_cost = 0.;
                        for (const auto &triangle : candidate)
                            total_cost += candidate_cost(mesh, context, triangle, limits);
                        if (total_cost < best_cost)
                        {
                            best_cost = total_cost;
                            selected_strip = std::move(candidate);
                        }
                    }
                    catch (const NumericalError &exception)
                    {
                        failure_reason = exception.what();
                    }
                if (selected_strip.empty())
                {
                    const bool open_junction_port =
                        interface.m_first_chain.front() != interface.m_first_chain.back() &&
                        interface.m_first_chain.size() <= 8 &&
                        std::ranges::all_of(
                            interface.m_second_candidates, [](const std::vector<Index> &p_chain) {
                                return p_chain.front() != p_chain.back() && p_chain.size() <= 8;
                            });
                    if (open_junction_port)
                        continue; // Its complete disk is assembled after the incident long branches.
                    throw NumericalError("No valid geometric seam for paired ports: copy=" +
                                         std::to_string(interface.m_source_copy) +
                                         " neighbor=" + std::to_string(interface.m_source_neighbor) +
                                         " controls=" + std::to_string(interface.m_first_chain.size()) +
                                         ": " + failure_reason);
                }
                mesh.m_triangles.insert(mesh.m_triangles.end(), selected_strip.begin(), selected_strip.end());
            }
            mesh = close_junctions(std::move(mesh), p_patch, p_group, limits);
            mesh = optimize_network(std::move(mesh), preserved_faces, limits);
            validate_seams(mesh, preserved_faces, limits);
        }
        catch (const NumericalError &)
        {
            // Closing each source boundary with a disk cannot join separate symmetry copies.
            if (p_group.size() > 1 &&
                (!limits.m_preserve_fixed_connectivity || p_patch.m_fixed_triangles.empty()))
                throw;
            mesh = source_mesh;
            const auto loops = HalfEdgeMesh(mesh.m_vertices.size(), mesh.m_triangles).boundary_loops();
            for (const auto &loop : loops)
            {
                const auto triangles = stitch_complete_loop(loop, mesh, limits);
                mesh.m_triangles.insert(mesh.m_triangles.end(), triangles.begin(), triangles.end());
            }
            validate_seams(mesh, preserved_faces, limits);
        }
        return result;
    }

    SymmetricMesh SurfaceSymmetry::build_group(const SurfaceSnapshot &p_source,
                                               const SymmetryGroup &p_options) const
    {
        if (!std::isfinite(p_options.m_spacing) || p_options.m_spacing <= 0)
            throw std::invalid_argument("Control spacing must be positive");
        std::vector<char> prescribed_controls(p_source.m_control_mesh.m_vertices.size());
        for (const Index control_index : p_options.m_fixed_control_indices)
        {
            if (control_index < 0 || static_cast<std::size_t>(control_index) >= prescribed_controls.size() ||
                prescribed_controls[control_index])
                throw std::invalid_argument("Invalid or duplicate fixed control index");
            prescribed_controls[control_index] = true;
        }
        if (!std::isfinite(p_options.m_min_triangle_angle_degrees) ||
            p_options.m_min_triangle_angle_degrees < 0. || p_options.m_min_triangle_angle_degrees >= 60. ||
            !std::isfinite(p_options.m_max_normal_angle_degrees) ||
            p_options.m_max_normal_angle_degrees < 0. || p_options.m_max_normal_angle_degrees > 180.)
            throw std::invalid_argument("Invalid symmetry seam angle limits");
        const auto group = symmetry_group(p_options.m_generators);
        const auto direction = unit_direction(p_options.m_primary_direction);
        if (!std::ranges::all_of(direction, [](double p_value) { return std::isfinite(p_value); }))
            throw std::invalid_argument("Primary direction must be finite and nonzero");
        Point3 center{};
        for (const auto &transform : group)
            center = add_scaled(center, 1. / group.size(), apply_transform(transform, {}));
        const StitchingLimits configured_limits{
            p_options.m_min_triangle_angle_degrees * std::numbers::pi / 180.,
            std::cos(p_options.m_max_normal_angle_degrees * std::numbers::pi / 180.),
            planar_features(p_source.m_control_mesh)};
        SymmetryPatch patch;
        SymmetricMesh result;
        bool accepted = false;
        std::exception_ptr last_failure;
        for (const bool preserve_fixed_connectivity : {true, false})
        {
            if (!preserve_fixed_connectivity && p_options.m_fixed_control_indices.empty())
                continue;
            auto limits = configured_limits;
            limits.m_preserve_fixed_connectivity = preserve_fixed_connectivity;
            std::set<std::vector<Index>> attempted_regions;
            for (const double collar_fraction : {.18, .09, 0., .36, .54})
                try
                {
                    patch = extract_patch(p_source, group, center, direction, p_options.m_spacing,
                                          collar_fraction * p_options.m_spacing,
                                          p_options.m_fixed_control_indices);
                    if (!attempted_regions.insert(patch.m_source_indices).second)
                        continue;
                    result = copy_and_stitch(patch, group, limits);
                    accepted = true;
                    break;
                }
                catch (const NumericalError &)
                {
                    last_failure = std::current_exception();
                }
                catch (const std::invalid_argument &exception)
                {
                    // Generated topology errors belong to this candidate, not to caller arguments.
                    last_failure = std::make_exception_ptr(
                        NumericalError(std::string("Symmetry candidate topology: ") + exception.what()));
                }
            if (accepted)
                break;
        }
        if (!accepted)
        {
            if (last_failure)
                std::rethrow_exception(last_failure);
            throw NumericalError("No valid symmetry candidate");
        }
        const auto &source = p_source.m_control_mesh;
        const double tolerance = p_options.m_spacing * 1e-8;
        const auto planes = cutting_planes(group, center, direction);
        const auto on_cut = [&](const Point3 &p_point) {
            Point3 primary = p_point;
            double best = dot_product(difference(primary, center), direction);
            for (const auto &transform : group)
            {
                const auto image = apply_transform(transform, p_point);
                const double score = dot_product(difference(image, center), direction);
                if (score > best)
                {
                    best = score;
                    primary = image;
                }
            }
            return std::ranges::any_of(planes, [&](const CuttingPlane &p_plane) {
                return p_plane.signed_distance(primary) <= tolerance;
            });
        };
        std::vector<char> fixed(source.m_vertices.size());
        std::vector<Index> fixed_indices;
        for (const Index vertex : p_options.m_fixed_control_indices)
        {
            if (vertex < 0 || std::size_t(vertex) >= fixed.size() || fixed[vertex])
                throw std::invalid_argument("Invalid or duplicate fixed control index");
            if (!on_cut(source.m_vertices[vertex]))
            {
                fixed[vertex] = true;
                fixed_indices.push_back(vertex);
            }
        }
        std::stable_sort(fixed_indices.begin(), fixed_indices.end(),
                         [&](const Index p_first, const Index p_second) {
                             return source.m_vertices[p_first][0] < source.m_vertices[p_second][0];
                         });
        /// Matches a position against the surviving prescribed input controls.
        /// @param[in] p_point Physical image position.
        /// @return Input fixed-control index within tolerance, or -1.
        const auto find_fixed = [&](const Point3 &p_point) -> Index {
            auto candidate =
                std::lower_bound(fixed_indices.begin(), fixed_indices.end(), p_point[0] - tolerance,
                                 [&](const Index p_index, const double p_coordinate) {
                                     return source.m_vertices[p_index][0] < p_coordinate;
                                 });
            for (; candidate != fixed_indices.end(); ++candidate)
            {
                const auto &position = source.m_vertices[*candidate];
                if (position[0] > p_point[0] + tolerance)
                    break;
                if (std::hypot(position[0] - p_point[0], position[1] - p_point[1],
                               position[2] - p_point[2]) <= tolerance)
                    return *candidate;
            }
            return -1;
        };
        const bool symmetric = std::ranges::all_of(p_options.m_fixed_control_indices, [&](Index p_vertex) {
            return !fixed[p_vertex] || std::ranges::all_of(group, [&](const auto &p_transform) {
                return find_fixed(apply_transform(p_transform, source.m_vertices[p_vertex])) >= 0;
            });
        });
        if (!p_options.m_replicate_primary && !symmetric)
            throw std::invalid_argument("Fixed control points must form complete symmetry orbits");
        std::vector<char> pinned(result.m_mesh.m_vertices.size());
        std::vector<Index> input_to_output(fixed.size(), -1);
        for (const auto &[primary, image, transform] : result.m_correspondence.m_relations)
            if (fixed[patch.m_source_indices[primary]])
            {
                pinned[image] = true;
                if (symmetric)
                {
                    const auto original = find_fixed(result.m_mesh.m_vertices[image]);
                    if (original < 0)
                        throw NumericalError("A fixed primary image is absent from the prescribed set");
                    result.m_mesh.m_vertices[image] = source.m_vertices[original];
                    input_to_output[original] = image;
                }
            }
        std::vector<Index> order;
        if (symmetric)
            for (const Index original : p_options.m_fixed_control_indices)
                if (fixed[original])
                {
                    if (input_to_output[original] < 0)
                        throw std::invalid_argument(
                            "A fixed control is outside the retained source triangulation");
                    order.push_back(input_to_output[original]);
                    pinned[input_to_output[original]] = false;
                }
        for (std::size_t vertex = 0; vertex < pinned.size(); ++vertex)
            if (pinned[vertex])
                order.push_back(static_cast<Index>(vertex));
        result.m_correspondence.m_fixed_count = order.size();
        std::vector<Index> remap(pinned.size(), -1);
        for (const Index vertex : order)
            remap[vertex] = 0;
        for (std::size_t vertex = 0; vertex < remap.size(); ++vertex)
            if (remap[vertex] < 0)
                order.push_back(static_cast<Index>(vertex));
        for (const auto &position : result.m_mesh.m_vertices)
            if (on_cut(position))
                throw NumericalError("A copied primary control lies on a cutting seam");
        const auto positions = std::move(result.m_mesh.m_vertices);
        for (std::size_t vertex = 0; vertex < order.size(); ++vertex)
        {
            remap[order[vertex]] = static_cast<Index>(vertex);
            result.m_mesh.m_vertices.push_back(positions[order[vertex]]);
        }
        for (auto &face : result.m_mesh.m_triangles)
            for (auto &corner : face)
                corner = remap[corner];
        for (auto &relation : result.m_correspondence.m_relations)
        {
            relation[0] = remap[relation[0]];
            relation[1] = remap[relation[1]];
        }
        return result;
    }
} // namespace cpgeo::detail
