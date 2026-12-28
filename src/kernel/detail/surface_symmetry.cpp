#include "detail/surface_symmetry.h"
#include "detail/surface_mapper.h"
#include "half_edge_mesh.h"
#include "types/numerical_error.h"
#include "utils/mesh_quality.h"
#include "utils/sphere_frame.h"
#include "utils/triangulation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>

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
            p_topology.visit_closed_fan(p_vertex, [&](const Index p_edge) { fan.push_back(p_edge); }, true);
            return fan;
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
            for (std::size_t component = 0; component < p_first.size(); ++component)
                if (!(std::abs(p_first[component] - p_second[component]) <=
                      1e-9 * (1 + std::abs(p_first[component]))))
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

        /// Canonicalizes a triangle for connectivity-independent local rejection caching.
        /// @param[in] p_triangle Three physical control indices.
        /// @return The same indices sorted in ascending order.
        Triangle triangle_key(Triangle p_triangle)
        {
            std::ranges::sort(p_triangle);
            return p_triangle;
        }

    } // namespace

    SurfaceSymmetry::SeamConflict SurfaceSymmetry::seam_conflict(const TriangleMesh &p_mesh, std::span<const Triangle> p_triangles)
    {
        std::vector<std::array<double, 6>> bounds;
        for (const auto &triangle : p_triangles)
            bounds.push_back(triangle_bounds(p_mesh.m_vertices, triangle));
        // Three or more incident faces necessarily repeat one of the two directions.
        std::map<std::pair<Index, Index>, Index> directed_edges;
        for (std::size_t face = 0; face < p_triangles.size(); ++face)
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto &triangle = p_triangles[face];
                const auto [entry, inserted] = directed_edges.try_emplace(
                    std::pair{triangle[corner], triangle[(corner + 1) % 3]}, static_cast<Index>(face));
                if (!inserted)
                    return {static_cast<Index>(face), entry->second};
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
        for (std::size_t face = 0; face < p_mesh.m_topology.triangles().size(); ++face)
        {
            const auto bounds = triangle_bounds(p_mesh.m_vertices, p_mesh.m_topology.triangles()[face]);
            if (!separated_bounds(region, bounds))
            {
                context.m_faces.push_back({static_cast<Index>(face), bounds, 0.});
                const auto &triangle = p_mesh.m_topology.triangles()[face];
                // Every candidate edge lies within the rim bounds. All existing
                // faces incident to that edge therefore survive this broad phase.
                for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                {
                    const auto key = std::minmax(triangle[corner_index], triangle[(corner_index + 1) % 3]);
                    auto [entry, inserted] = context.m_incident_faces.try_emplace(key, static_cast<Index>(face));
                    if (!inserted)
                        entry->second = -1;
                }
            }
        }
        // Order boxes along the longest extent of the rails. A prefix ending before
        // the query minimum cannot contain an overlapping face, even for nested boxes.
        auto &axis = context.m_sweep_axis;
        for (std::size_t direction = 1; direction < 3; ++direction)
            if (region[direction + 3] - region[direction] > region[axis + 3] - region[axis])
                axis = direction;
        std::ranges::sort(context.m_faces, {}, [axis](const auto &face) { return face.m_box[axis]; });
        double upper = -std::numeric_limits<double>::infinity();
        for (auto &face : context.m_faces)
        {
            upper = std::max(upper, face.m_box[axis + 3]);
            face.m_prefix_max = upper;
        }
        return context;
    }

    bool SurfaceSymmetry::boundary_compatible(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                             const Triangle &p_triangle)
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
            if (found->second < 0)
                return false;
            const auto &existing = p_mesh.m_topology.triangles()[found->second];
            bool reversed = false;
            for (std::size_t adjacent = 0; adjacent < 3; ++adjacent)
                if (existing[adjacent] == end && existing[(adjacent + 1) % 3] == start)
                    reversed = true;
            if (!reversed || !nondegenerate_faces(p_mesh, p_triangle, existing))
                return false;
        }
        const auto bounds = triangle_bounds(points, p_triangle);
        const auto axis = p_context.m_sweep_axis;
        auto candidate = std::ranges::lower_bound(p_context.m_faces, bounds[axis], {},
                                                  &StitchingContext::FaceBounds::m_prefix_max);
        for (; candidate != p_context.m_faces.end() && candidate->m_box[axis] <= bounds[axis + 3]; ++candidate)
        {
            if (separated_bounds(bounds, candidate->m_box))
                continue;
            const auto &existing = p_mesh.m_topology.triangles()[candidate->m_face];
            if (intersecting_interiors(points, p_triangle, existing))
                return false;
        }
        return true;
    }

    double SurfaceSymmetry::candidate_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                                           const Triangle &p_triangle, const MeshQualityOptions &p_limits)
    {
        double cost = utils::triangle_quality_cost(p_mesh.m_vertices, p_triangle, p_limits);
        for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
        {
            const auto found = p_context.m_incident_faces.find(
                std::minmax(p_triangle[corner_index], p_triangle[(corner_index + 1) % 3]));
            if (found == p_context.m_incident_faces.end() || found->second < 0)
                continue;
            cost += utils::normal_difference_cost(p_mesh.m_vertices, p_triangle,
                                            p_mesh.m_topology.triangles()[found->second], p_limits);
        }
        return cost;
    }

    double SurfaceSymmetry::patch_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                                        const std::span<const Triangle> p_triangles,
                                        const MeshQualityOptions &p_limits)
    {
        double cost = 0.;
        std::map<std::pair<Index, Index>, Triangle> incident_faces;
        for (const auto &triangle : p_triangles)
        {
            cost += candidate_cost(p_mesh, p_context, triangle, p_limits);
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto [entry, inserted] = incident_faces.try_emplace(
                    std::minmax(triangle[corner], triangle[(corner + 1) % 3]), triangle);
                if (!inserted)
                    cost += utils::normal_difference_cost(p_mesh.m_vertices, entry->second, triangle, p_limits);
            }
        }
        return cost;
    }

    SurfaceSymmetry::StripPath SurfaceSymmetry::minimum_cost_strip(
        StripGrid &p_grid, const TriangleMesh &p_mesh, const StitchingContext &p_context,
        const MeshQualityOptions &p_limits, const std::set<Triangle> &p_excluded)
    {
        const auto first_count = p_grid.m_first.size(), second_count = p_grid.m_second.size();
        const bool closed = p_grid.m_first.front() == p_grid.m_first.back() && p_grid.m_second.front() == p_grid.m_second.back();
        const auto triangle_at = [&](const std::size_t p_first_index, const std::size_t p_second_index,
                                     const std::size_t p_step) {
            Triangle triangle = p_step == 0 ? Triangle{p_grid.m_first[p_first_index - 1], p_grid.m_first[p_first_index],
                                                       p_grid.m_second[p_second_index]}
                                            : Triangle{p_grid.m_first[p_first_index], p_grid.m_second[p_second_index],
                                                       p_grid.m_second[p_second_index - 1]};
            if (p_grid.m_reverse)
                std::swap(triangle[0], triangle[2]);
            return triangle;
        };
        constexpr double infinity = std::numeric_limits<double>::infinity();
        const auto size = first_count * second_count;
        StripPath best;
        best.m_excluded = p_excluded;
        // For a closed strip the last face also adjoins the first. Condition on the
        // initial direction so the wrap-around normal cost enters the objective once.
        for (int initial_step = 0; initial_step < (closed ? 2 : 1); ++initial_step)
        {
            std::vector<std::array<double, 2>> row_costs(second_count, {infinity, infinity});
            auto above_costs = row_costs;
            std::vector<std::array<std::int8_t, 2>> previous(size, {-1, -1});
            for (std::size_t left = 0; left < first_count; ++left)
            {
                above_costs.swap(row_costs);
                std::ranges::fill(row_costs, std::array{infinity, infinity});
                const auto count = p_grid.m_retry_columns.empty() ? second_count : p_grid.m_retry_columns[left].size();
                for (std::size_t column = 0; column < count; ++column)
                {
                    const auto right = p_grid.m_retry_columns.empty() ? column : p_grid.m_retry_columns[left][column];
                    if (closed && ((left + 1 == first_count && right == 0) ||
                                   (right + 1 == second_count && left == 0)))
                        continue;
                    const auto cell = left * second_count + right;
                    for (int step = 0; step < 2; ++step)
                    {
                        if ((step == 0 && left == 0) || (step == 1 && right == 0))
                            continue;
                        const auto prev_left = left - (step == 0), prev_right = right - (step == 1);
                        const auto parent = prev_left * second_count + prev_right;
                        const auto &parent_costs = step == 0 ? above_costs[right] : row_costs[prev_right];
                        if (parent != 0 && !std::isfinite(std::min(parent_costs[0], parent_costs[1])))
                            continue;
                        const auto face = triangle_at(left, right, step);
                        if (!p_excluded.empty() && p_excluded.contains(triangle_key(face)))
                            continue;
                        auto &cost = p_grid.m_face_costs[cell][step];
                        if (cost == StripGrid::unscored)
                            cost = boundary_compatible(p_mesh, p_context, face)
                                       ? candidate_cost(p_mesh, p_context, face, p_limits) : infinity;
                        if (!std::isfinite(cost))
                            continue;
                        if (parent == 0)
                        {
                            if (!closed || step == initial_step)
                                row_costs[right][step] = cost;
                            continue;
                        }
                        for (int prior = 0; prior < 2; ++prior)
                        {
                            if (!std::isfinite(parent_costs[prior]))
                                continue;
                            const auto preceding = triangle_at(prev_left, prev_right, prior);
                            const double total = parent_costs[prior] + cost +
                                utils::normal_difference_cost(p_mesh.m_vertices, face, preceding, p_limits);
                            if (total < row_costs[right][step])
                            {
                                row_costs[right][step] = total;
                                previous[cell][step] = prior;
                            }
                        }
                    }
                }
            }
            for (int final_step = 0; final_step < 2; ++final_step)
            {
                double total = row_costs.back()[final_step];
                if (!std::isfinite(total))
                    continue;
                if (closed)
                {
                    const auto first_face = triangle_at(initial_step == 0, initial_step == 1, initial_step);
                    const auto last_face = triangle_at(first_count - 1, second_count - 1, final_step);
                    total += utils::normal_difference_cost(p_mesh.m_vertices, first_face, last_face, p_limits);
                }
                if (!(total < best.m_cost))
                    continue;
                best.m_cost = total;
                best.m_faces.clear();
                auto left = first_count - 1, right = second_count - 1;
                int step = final_step;
                while (left || right)
                {
                    best.m_faces.push_back(triangle_at(left, right, step));
                    const auto prior = previous[left * second_count + right][step];
                    if (step == 0)
                        --left;
                    else
                        --right;
                    step = prior;
                }
                std::ranges::reverse(best.m_faces);
            }
        }
        return best;
    }

    void SurfaceSymmetry::collect_reachable_columns(StripGrid &p_grid)
    {
        const auto first_count = p_grid.m_first.size(), second_count = p_grid.m_second.size();
        // The first solve scored every step reachable from a legal start. Exclusions
        // can only remove steps. Retain cells with a scored route to the endpoint.
        p_grid.m_retry_columns.resize(first_count);
        std::vector<char> reaches_end(second_count);
        for (std::size_t left = first_count; left-- > 0;)
        {
            for (std::size_t right = second_count; right-- > 0;)
            {
                const auto cell = left * second_count + right;
                const bool last = left + 1 == first_count && right + 1 == second_count;
                const bool via_left = left + 1 < first_count && reaches_end[right] &&
                    std::isfinite(p_grid.m_face_costs[cell + second_count][0]) && p_grid.m_face_costs[cell + second_count][0] >= 0.;
                const bool via_right = right + 1 < second_count && reaches_end[right + 1] &&
                    std::isfinite(p_grid.m_face_costs[cell + 1][1]) && p_grid.m_face_costs[cell + 1][1] >= 0.;
                reaches_end[right] = last || via_left || via_right;
                if (reaches_end[right])
                    p_grid.m_retry_columns[left].push_back(right);
            }
            std::ranges::reverse(p_grid.m_retry_columns[left]);
        }
    }

    HalfEdgeMesh SurfaceSymmetry::stitch_strip_path(
        std::span<const Index> p_first, std::span<const Index> p_second, const TriangleMesh &p_mesh,
        const StitchingContext &p_context, bool p_reverse, const MeshQualityOptions &p_limits, int p_path_budget)
    {
        const auto first_count = p_first.size(), second_count = p_second.size();
        if (first_count < 2 || second_count < 2 ||
            first_count > std::numeric_limits<std::size_t>::max() / second_count / 2)
            throw NumericalError("Invalid periodic seam chain");
        StripGrid grid{p_first, p_second, p_reverse, {}, {}};
        grid.m_face_costs.resize(first_count * second_count, {StripGrid::unscored, StripGrid::unscored});
        // Each intersection rules out the coexistence of two faces. Search both exclusions
        // in order of their optimal DP cost, so the first valid path is the cheapest.
        std::vector<StripPath> pending;
        pending.push_back(minimum_cost_strip(grid, p_mesh, p_context, p_limits, {}));
        std::set<std::set<Triangle>> visited;
        for (int attempt = 0; attempt < p_path_budget && !pending.empty(); ++attempt)
        {
            const auto least = std::ranges::min_element(pending, {}, &StripPath::m_cost);
            auto path = std::move(*least);
            pending.erase(least);
            if (path.m_faces.empty())
                continue;
            const auto conflict = seam_conflict(p_mesh, path.m_faces);
            if (conflict.m_first_face < 0)
                return HalfEdgeMesh(p_mesh.m_vertices.size(), std::move(path.m_faces));
            if (attempt + 1 == p_path_budget)
                throw NumericalError("3D zipper conflict search reached its candidate limit");
            if (grid.m_retry_columns.empty())
                collect_reachable_columns(grid);
            for (Index index : {conflict.m_first_face, conflict.m_second_face})
            {
                auto excluded = path.m_excluded;
                excluded.insert(triangle_key(path.m_faces[index]));
                if (!visited.insert(excluded).second)
                    continue;
                auto alternative = minimum_cost_strip(grid, p_mesh, p_context, p_limits, excluded);
                if (!alternative.m_faces.empty())
                    pending.push_back(std::move(alternative));
            }
        }
        throw NumericalError("No admissible 3D zipper path for paired rails");
    }

    namespace
    {
        // The vertex positions stay constant during the sweep. Only two face bounds
        // change per flip. Index them in slabs along the longest physical dimension.
        class FlipFaceIndex
        {
            const TriangleMesh &mesh;
            std::vector<std::array<double, 6>> boxes;
            std::vector<std::set<Index>> slabs;
            std::size_t axis = 0;
            double origin, width;

            std::size_t slab(double coordinate) const
            {
                return std::min(slabs.size() - 1, static_cast<std::size_t>((coordinate - origin) / width));
            }

        public:
            explicit FlipFaceIndex(const TriangleMesh &source) : mesh(source),
                boxes(source.m_topology.triangles().size()), slabs(1 + static_cast<std::size_t>(std::sqrt(boxes.size())))
            {
                auto low = mesh.m_vertices.front(), high = low;
                for (const auto &point : mesh.m_vertices)
                    for (int d = 0; d < 3; ++d)
                    {
                        low[d] = std::min(low[d], point[d]);
                        high[d] = std::max(high[d], point[d]);
                    }
                for (int d = 1; d < 3; ++d)
                    if (high[d] - low[d] > high[axis] - low[axis]) axis = d;
                origin = low[axis];
                width = (high[axis] - origin) / slabs.size();
                if (!(width > 0.) || !std::isfinite(width)) width = 1.;
                for (std::size_t face = 0; face < boxes.size(); ++face) insert(face);
            }

            void insert(Index face)
            {
                auto &box = boxes[face];
                box = triangle_bounds(mesh.m_vertices, mesh.m_topology.triangles()[face]);
                for (auto i = slab(box[axis]); i <= slab(box[axis+3]); ++i) slabs[i].insert(face);
            }

            void erase(Index face)
            {
                const auto &box = boxes[face];
                for (auto i = slab(box[axis]); i <= slab(box[axis+3]); ++i) slabs[i].erase(face);
            }

            bool intersects(const Triangle &candidate, Index replaced, Index twin) const
            {
                const auto bounds = triangle_bounds(mesh.m_vertices, candidate);
                const auto first = slab(bounds[axis]);
                for (auto i = first; i <= slab(bounds[axis+3]); ++i)
                    for (Index face : slabs[i])
                        if (face != replaced && face != twin && (i == first || i == slab(boxes[face][axis])) &&
                            !separated_bounds(bounds, boxes[face]) &&
                            intersecting_interiors(mesh.m_vertices, candidate, mesh.m_topology.triangles()[face]))
                            return true;
                return false;
            }
        };

        Index find_half_edge(const HalfEdgeMesh &mesh, Index from, Index to)
        {
            const Index start = mesh.outgoing(from);
            Index edge = start;
            do
            {
                if (mesh.origin(mesh.next(edge)) == to) return edge;
                edge = mesh.next(mesh.twin(edge));
            } while (edge != start);
            return -1;
        }

        /// Holds the face index and orbit lookup for one physical edge-flip sweep.
        class ReconstructionFlipSweep
        {
            SurfaceSnapshot &m_geometry;
            TriangleMesh &m_mesh;
            HalfEdgeMesh &m_topology;
            const SymmetryMap &m_map;
            MeshQualityOptions m_quality;
            FlipFaceIndex m_index;
            std::vector<char> m_fixed;
            std::vector<Index> m_actions, m_orbit;
            const std::vector<AffineTransform> &m_group;
            std::map<std::pair<Index, Index>, Index> m_products;

            /// Checks the fixed patch boundary, local quality, reference winding and physical intersections.
            /// @param[in] p_candidate Oriented current and replacement faces of one interior edge.
            /// @return True if the replacement preserves the protected geometry.
            bool legal_flip(const EdgeFlipCandidate &p_candidate) const
            {
                const auto &[start, end, first_opposite] = p_candidate.m_original_faces[0];
                const Index second_opposite = p_candidate.m_original_faces[1][2];
                // A fixed patch may change its interior diagonals while retaining its ridges.
                if (m_fixed[start] + m_fixed[end] + m_fixed[first_opposite] + m_fixed[second_opposite] != 4 &&
                    ((m_fixed[start] && m_fixed[end]) || (m_fixed[first_opposite] && m_fixed[second_opposite])))
                    return false;
                if (!utils::improves_edge_flip(m_mesh.m_vertices, m_topology, p_candidate,
                                               m_geometry.m_reference_nodes, m_quality) ||
                    find_half_edge(m_topology, first_opposite, second_opposite) >= 0)
                    return false;
                const auto &[first_face, second_face] = p_candidate.m_replacement_faces;
                const Index first_slot = p_candidate.m_half_edge / 3, second_slot = p_candidate.m_twin / 3;
                const auto angle = [&](const Triangle &p_face) {
                    return utils::triangle_minimum_angle(m_mesh.m_vertices, p_face);
                };
                if (std::min(angle(first_face), angle(second_face)) + 1e-12 <
                    std::min(angle(m_topology.triangles()[first_slot]), angle(m_topology.triangles()[second_slot])))
                    return false;
                return !intersecting_interiors(m_mesh.m_vertices, first_face, second_face) &&
                       !m_index.intersects(first_face, first_slot, second_slot) &&
                       !m_index.intersects(second_face, first_slot, second_slot);
            }

            /// Maps a vertex through a group element using cached group products.
            Index image_of(Index vertex, Index g)
            {
                Index action = g;
                if (m_actions[vertex] != 0)
                {
                    auto [it, inserted] = m_products.try_emplace({g, m_actions[vertex]});
                    if (inserted) it->second = transform_index(m_group, compose(m_group[g], m_group[m_actions[vertex]]));
                    action = it->second;
                }
                return m_map.m_relations[m_orbit[vertex] + action][1];
            }

            /// Tests a pair of simultaneously proposed replacements for overlap.
            /// @param[in] p_copy Candidate from the next symmetry image.
            /// @param[in] p_prior Candidate already accepted for the orbit.
            /// @return True if the pair shares a replacement diagonal, face slot or triangle interior.
            bool conflicts(const EdgeFlipCandidate &p_copy, const EdgeFlipCandidate &p_prior) const
            {
                const auto &copy_face = p_copy.m_replacement_faces[0];
                const auto &prior_face = p_prior.m_replacement_faces[0];
                if (std::minmax(copy_face[0], copy_face[1]) == std::minmax(prior_face[0], prior_face[1]))
                    return true;
                for (const Index slot : {p_prior.m_half_edge / 3, p_prior.m_twin / 3})
                    if (slot == p_copy.m_half_edge / 3 || slot == p_copy.m_twin / 3)
                        return true;
                for (const Triangle &prior : p_prior.m_replacement_faces)
                    for (const Triangle &copy : p_copy.m_replacement_faces)
                        if (!separated_bounds(triangle_bounds(m_mesh.m_vertices, prior), triangle_bounds(m_mesh.m_vertices, copy)) &&
                            intersecting_interiors(m_mesh.m_vertices, prior, copy))
                            return true;
                return false;
            }

            /// Identifies a chamber touched by either the current faces or their replacements.
            /// @param[in] p_candidate Current and replacement faces in scoring order.
            /// @return The first single-chamber face's action or -1 for a zipper edge.
            Index flip_chamber(const EdgeFlipCandidate &p_candidate) const
            {
                if (m_group.empty())
                    return -1;
                const auto single_chamber = [&](const Triangle &p_face) {
                    return m_actions[p_face[0]] == m_actions[p_face[1]] && m_actions[p_face[1]] == m_actions[p_face[2]];
                };
                for (const Triangle &face : p_candidate.m_original_faces)
                    if (single_chamber(face))
                        return m_actions[face[0]];
                for (const Triangle &face : p_candidate.m_replacement_faces)
                    if (single_chamber(face))
                        return m_actions[face[0]];
                return -1;
            }

        public:
            /// Indexes fixed vertices, group images and physical face bounds.
            ReconstructionFlipSweep(SurfaceSnapshot &p_geometry, double p_spacing)
                : m_geometry(p_geometry), m_mesh(p_geometry.m_control_mesh), m_topology(m_mesh.m_topology),
                  m_map(p_geometry.m_symmetry), m_index(m_mesh), m_fixed(m_mesh.m_vertices.size()),
                  m_actions(m_fixed.size()), m_orbit(m_fixed.size()), m_group(m_map.m_transforms)
            {
                const auto &constraints = p_geometry.m_options.m_constraints;
                m_quality = {constraints.m_min_triangle_angle_degrees * std::numbers::pi / 180.,
                    std::cos(constraints.m_max_normal_angle_degrees * std::numbers::pi / 180.), p_spacing, !m_group.empty()};
                for (const Index vertex : constraints.m_fixed_control_indices) m_fixed[vertex] = true;
                for (std::size_t row = 0; row < m_map.m_relations.size(); ++row)
                {
                    const auto [root, image, action] = m_map.m_relations[row];
                    m_actions[image] = action;
                    m_orbit[image] = static_cast<Index>(row - action);
                }
            }

            /// Collects a complete legal orbit, or a single diagonal inside a zipper.
            bool collect_orbit(const EdgeFlipCandidate &p_diagonal, std::vector<EdgeFlipCandidate> &p_batch)
            {
                const Index chamber = flip_chamber(p_diagonal);
                if (chamber > 0 || !legal_flip(p_diagonal)) return false;
                p_batch.assign(1, p_diagonal);
                if (chamber < 0) return true;

                for (std::size_t action = 1; action < m_group.size(); ++action)
                {
                    const auto &original = p_diagonal.m_original_faces[0];
                    const auto &replacement = p_diagonal.m_replacement_faces[0];
                    const Index edge = find_half_edge(m_topology, image_of(original[0], action), image_of(original[1], action));
                    if (edge < 0) return false;
                    const auto copy = m_topology.edge_flip_candidate(edge);
                    const auto &image = copy.m_replacement_faces[0];
                    if (std::minmax(image[0], image[1]) != std::minmax(image_of(replacement[0], action), image_of(replacement[1], action)) ||
                        !legal_flip(copy)) return false;
                    for (const auto &prior : p_batch)
                        if (conflicts(copy, prior)) return false;
                    p_batch.push_back(copy);
                }
                return true;
            }

            /// Commits the validated orbit and refreshes its affected face bounds.
            void apply_orbit(std::span<const EdgeFlipCandidate> p_batch)
            {
                for (const auto &member : p_batch)
                {
                    m_index.erase(member.m_half_edge/3);
                    m_index.erase(member.m_twin/3);
                    if (!m_topology.flip_edge(member))
                        throw NumericalError("Validated reconstruction flip has an occupied diagonal");
                    m_index.insert(member.m_half_edge/3);
                    m_index.insert(member.m_twin/3);
                }
            }
        };

    }

    bool SurfaceSymmetry::optimize_reconstruction_edges(SurfaceSnapshot &p_geometry, double p_spacing)
    {
        const auto &topology = p_geometry.m_control_mesh.m_topology;
        // Snapshot the original edges in face order before the sweep changes connectivity.
        std::vector<std::pair<Index, Index>> edges;
        for (const auto &face : topology.triangles())
            for (int corner = 0; corner < 3; ++corner)
            {
                const Index start = face[corner], end = face[(corner + 1) % 3];
                if (start < end) edges.emplace_back(start, end);
            }

        ReconstructionFlipSweep sweep(p_geometry, p_spacing);
        std::vector<EdgeFlipCandidate> orbit;
        bool changed = false;
        for (const auto &[start, end] : edges)
        {
            const Index edge = find_half_edge(topology, start, end);
            if (edge < 0 || !sweep.collect_orbit(topology.edge_flip_candidate(edge), orbit)) continue;
            sweep.apply_orbit(orbit);
            changed = true;
        }
        return changed;
    }

    void SurfaceSymmetry::validate_seams(const TriangleMesh &p_mesh, const std::size_t p_preserved_faces)
    {
        const auto &topology = p_mesh.m_topology;
        const auto faces = topology.triangles();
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
        for (std::size_t face = p_preserved_faces; face < faces.size(); ++face)
        {
            if (!(utils::triangle_minimum_angle(p_mesh.m_vertices, faces[face]) > 0.))
                throw NumericalError("A seam triangle is degenerate");
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto adjacent = topology.twin(static_cast<Index>(3 * face + corner)) / 3;
                if (!nondegenerate_faces(p_mesh, faces[face], faces[adjacent]))
                    throw NumericalError("A stitched seam adjoins a degenerate triangle");
            }
        }

        std::vector<std::array<double, 6>> bounds;
        std::vector<std::size_t> order;
        for (const auto &triangle : faces)
        {
            order.push_back(bounds.size());
            bounds.push_back(triangle_bounds(p_mesh.m_vertices, triangle));
        }
        // Check every new face against both copied and newly stitched faces.
        std::ranges::sort(order, {}, [&](std::size_t face) { return bounds[face][0]; });
        for (std::size_t position = 0; position < order.size(); ++position)
        {
            const auto face = order[position];
            for (std::size_t next = position + 1; next < order.size(); ++next)
            {
                const auto other = order[next];
                if (bounds[other][0] > bounds[face][3])
                    break;
                if ((face < p_preserved_faces && other < p_preserved_faces) || separated_bounds(bounds[face], bounds[other]))
                    continue;
                if (intersecting_interiors(p_mesh.m_vertices, faces[face], faces[other]))
                    throw NumericalError("A stitched seam intersects a nonadjacent triangle");
            }
        }
    }

    SurfaceSymmetry::CutRegion SurfaceSymmetry::cut_primary_region(const TriangleMesh &p_mesh,
                                                  const std::span<const double> p_clearance,
                                                  const double p_margin, const double p_tolerance,
                                                  const std::span<const Index> p_fixed_indices)
    {
        if (p_clearance.size() != p_mesh.m_vertices.size() || p_margin < 0. || p_tolerance < 0.)
            throw std::invalid_argument("Invalid chamber clearance or collar width");
        const auto &source_topology = p_mesh.m_topology;
        std::vector<char> protected_vertices(p_mesh.m_vertices.size());
        for (const Index vertex_index : p_fixed_indices)
        {
            if (vertex_index < 0 || static_cast<std::size_t>(vertex_index) >= protected_vertices.size())
                throw std::invalid_argument("Invalid fixed control index");
            protected_vertices[vertex_index] = true;
        }
        CutRegion result;
        result.m_retained_faces.resize(p_mesh.m_topology.triangles().size());
        result.m_face_vertices.resize(p_mesh.m_vertices.size());
        for (std::size_t face_index = 0; face_index < p_mesh.m_topology.triangles().size(); ++face_index)
            result.m_retained_faces[face_index] =
                std::ranges::all_of(p_mesh.m_topology.triangles()[face_index], [&](const Index p_vertex_index) {
                    return p_clearance[p_vertex_index] > p_tolerance;
                });
        // A coarse chamber may contain a source edge but no complete source face.
        // Its two omitted incident faces describe the two distinct seam ports.
        if (std::ranges::none_of(result.m_retained_faces, [](const char p_retained) { return p_retained; }))
        {
            for (const auto &triangle : p_mesh.m_topology.triangles())
                for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                {
                    const Index first_index = triangle[corner_index];
                    const Index second_index = triangle[(corner_index + 1) % 3];
                    if (p_clearance[first_index] > p_tolerance && p_clearance[second_index] > p_tolerance)
                    {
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
                    for (const Index neighbor_index : p_mesh.m_topology.triangles()[source_edge / 3])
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
        for (std::size_t face_index = 0; face_index < p_mesh.m_topology.triangles().size(); ++face_index)
            if (result.m_retained_faces[face_index])
            {
                for (const Index vertex_index : p_mesh.m_topology.triangles()[face_index])
                    result.m_face_vertices[vertex_index] = true;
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
        // A bridge may join two retained fans even when both endpoints already
        // have faces. extract_patch keeps its ports only on distinct walls.
        // Each incident omitted face contributes its own port; no artificial face is introduced.
        for (std::size_t face_index = 0; face_index < p_mesh.m_topology.triangles().size(); ++face_index)
            if (!result.m_retained_faces[face_index])
                for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                {
                    const Index source_edge = static_cast<Index>(3 * face_index + corner_index);
                    const Index opposite_edge = source_topology.twin(source_edge);
                    const Index first_index = source_topology.origin(source_edge);
                    const Index second_index = source_topology.origin(HalfEdgeMesh::next(source_edge));
                    if (!result.m_retained_faces[opposite_edge / 3] && !removed_controls[first_index] &&
                        !removed_controls[second_index] && p_clearance[first_index] > p_tolerance &&
                        p_clearance[second_index] > p_tolerance)
                    {
                        result.m_boundary_edges.push_back(
                            {first_index, second_index,
                             source_topology.origin(HalfEdgeMesh::next(HalfEdgeMesh::next(source_edge)))});
                    }
                }
        if (std::ranges::none_of(result.m_retained_faces, [](const char p_retained) { return p_retained; }))
            throw NumericalError("Symmetry cut retains no complete source face");
        return result;
    }

    void SurfaceSymmetry::connect_junctions(TriangleMesh &p_mesh, const SymmetryPatch &p_patch,
                                            std::span<const AffineTransform> p_group,
                                            std::vector<SeamInterface> &p_interfaces, EdgeWindings p_windings,
                                            const MeshQualityOptions &p_limits)
    {
        // Account for the oriented boundary of each future strip without committing any strip faces.
        // The remaining cycles bound precisely the central disks between branch ends.
        for (const auto &port : p_interfaces)
        {
            const auto &left = port.m_first_chain, &right = port.m_second_candidates.front();
            const auto oriented = [&](Index from, Index to) {
                if (port.m_reverse_faces)
                    std::swap(from, to);
                p_windings[std::minmax(from, to)] += from < to ? 1 : -1;
            };
            for (std::size_t i = 1; i < left.size(); ++i)
                oriented(left[i - 1], left[i]);
            for (std::size_t i = 1; i < right.size(); ++i)
                oriented(right[i], right[i - 1]);
            if (left.front() != left.back())
            {
                oriented(right.front(), left.front());
                oriented(left.back(), right.back());
            }
        }
        std::multimap<Index, Index> boundary;
        for (const auto &[edge, count] : p_windings)
        {
            if (std::abs(count) > 1)
                throw NumericalError("Inconsistent branch winding at a symmetry junction");
            if (count == 1)
                boundary.emplace(edge.first, edge.second);
            if (count == -1)
                boundary.emplace(edge.second, edge.first);
        }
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
                if (next == boundary.end())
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
                SeamInterface port;
                port.m_first_chain = std::move(first);
                port.m_second_candidates.push_back(std::move(second));
                p_interfaces.push_back(std::move(port));
                joined[index] = joined[found->second] = true;
                break;
            }
        }
        for (std::size_t index = 0; index < loops.size(); ++index)
        {
            if (joined[index])
                continue;
            const auto &loop = loops[index];
            const auto context = stitching_context(p_mesh, loop);
            std::vector<Triangle> best;
            double best_cost = std::numeric_limits<double>::infinity();
            // Each real rim vertex can be the shared pole; both the main patch and its
            // copies meet at the same fan. Select the least distorted valid 3D fan.
            for (std::size_t pole = 0; pole < loop.size(); ++pole)
            {
                std::vector<Triangle> fan;
                for (std::size_t offset = 1; offset + 1 < loop.size(); ++offset)
                {
                    const Triangle face{loop[pole], loop[(pole + offset + 1) % loop.size()],
                                        loop[(pole + offset) % loop.size()]};
                    if (!boundary_compatible(p_mesh, context, face))
                        break;
                    fan.push_back(face);
                }
                if (fan.size() + 2 != loop.size())
                    continue;
                const double cost = patch_cost(p_mesh, context, fan, p_limits);
                if (cost < best_cost && seam_conflict(p_mesh, fan).m_first_face < 0)
                {
                    best_cost = cost;
                    best = std::move(fan);
                }
            }
            if (best.empty())
                throw NumericalError("No visible pole for a symmetry junction");
            p_mesh.m_topology.append_faces(best, p_mesh.m_vertices.size());
        }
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

    SurfaceSymmetry::SeamQuality SurfaceSymmetry::seam_quality(const TriangleMesh &p_mesh, const std::size_t p_order,
                             const std::size_t p_original_primaries, std::size_t p_source_faces,
                             std::size_t p_faces_per_copy, const MeshQualityOptions &p_quality)
    {
        const auto count = p_mesh.m_vertices.size() / p_order;
        SeamQuality worst;
        const auto faces = p_mesh.m_topology.triangles();
        for (std::size_t index = 0; index < faces.size(); ++index)
        {
            const auto &face = faces[index];
            if (index < p_faces_per_copy * p_order && index % p_faces_per_copy < p_source_faces &&
                std::ranges::all_of(face, [&](Index vertex) { return vertex % count < p_original_primaries; }))
                continue;
            worst.m_minimum_angle = std::min(worst.m_minimum_angle, utils::triangle_minimum_angle(p_mesh.m_vertices, face));
            const double cost = utils::triangle_quality_cost(p_mesh.m_vertices, face, p_quality);
            worst.m_worst_face_cost = std::max(worst.m_worst_face_cost, cost);
            worst.m_total_face_cost += cost;
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto start = face[corner], end = face[(corner + 1) % 3];
                worst.m_longest_edge = std::max(worst.m_longest_edge,
                    length(difference(p_mesh.m_vertices[start], p_mesh.m_vertices[end])));
                const auto twin = p_mesh.m_topology.twin(static_cast<Index>(3 * index + corner));
                worst.m_worst_normal_cost = std::max(worst.m_worst_normal_cost,
                    utils::normal_difference_cost(p_mesh.m_vertices, face, faces[twin / 3], p_quality));
            }
        }
        return worst;
    }

    bool SurfaceSymmetry::improves_seam(const SeamQuality &after, const SeamQuality &before)
    {
        constexpr double tolerance = 1e-9;
        return after.m_longest_edge < before.m_longest_edge * (1. - tolerance) &&
               after.m_minimum_angle >= before.m_minimum_angle - tolerance &&
               after.m_worst_face_cost <= before.m_worst_face_cost * (1. + tolerance) &&
               after.m_worst_normal_cost <= before.m_worst_normal_cost + tolerance;
    }

    SurfaceSymmetry::BoundaryRefinement SurfaceSymmetry::plan_boundary_refinement(
        const TriangleMesh &p_source, const SymmetryPatch &p_patch,
        const CutDomain &p_domain, const double p_spacing)
    {
        const auto &points = p_source.m_vertices;
        std::vector<char> retained(points.size());
        for (Index vertex : p_patch.m_source_indices)
            retained[vertex] = true;

        std::vector<std::set<Index>> rims(p_domain.m_group.size());
        std::vector<int> degree(points.size());
        BoundaryRefinement plan;
        for (const auto &[first, second, wall] : p_patch.m_boundary_edges)
        {
            const auto start = p_patch.m_source_indices[first], end = p_patch.m_source_indices[second];
            rims[wall].insert(start);
            rims[wall].insert(end);
            ++degree[start];
            ++degree[end];
            if (!(p_domain.m_fixed[start] && p_domain.m_fixed[end]) && length(difference(points[start], points[end])) > 2. * p_spacing)
                plan.m_edge_fractions[std::minmax(start, end)] = .5;
        }
        for (std::size_t wall = 1; wall < rims.size(); ++wall)
        {
            if (rims[wall].empty())
                continue;
            const auto &plane = p_domain.m_planes[wall - 1];
            const auto &opposite = rims[p_domain.m_inverse_indices[wall]];
            for (Index vertex : rims[wall])
            {
                const double distance = plane.signed_distance(points[vertex]);
                if (degree[vertex] != 2 || p_domain.m_fixed[vertex] || distance <= p_spacing)
                    continue;
                // For rotations the nearest site belongs to the transformed inverse wall.
                if (opposite.empty() || std::ranges::any_of(opposite, [&](Index other) {
                        return length(difference(points[vertex], apply_transform(p_domain.m_group[wall], points[other])))
                               <= 2. * p_spacing;
                    }))
                    continue;
                for (Index edge : vertex_fan(p_source.m_topology, vertex))
                {
                    const Index other = p_source.m_topology.origin(HalfEdgeMesh::next(edge));
                    const double outside = plane.signed_distance(points[other]);
                    if (retained[other])
                        continue;
                    if (outside >= .35 * p_spacing && outside <= .75 * p_spacing &&
                        std::ranges::all_of(p_domain.m_planes, [&](const CuttingPlane &wall_plane) {
                            return wall_plane.signed_distance(points[other]) > 1e-8 * p_spacing;
                        }))
                    {
                        plan.m_restore.insert(other);
                        continue;
                    }
                    if (outside >= .5 * p_spacing)
                        continue;
                    const double fraction = (distance - .5 * p_spacing) / (distance - outside);
                    const auto position = add_scaled(points[vertex], fraction, difference(points[other], points[vertex]));
                    // Avoid a sliver near an existing site and keep multi-wall corners in their chamber.
                    if (length(difference(points[other], position)) < .25 * p_spacing ||
                        std::ranges::any_of(p_domain.m_planes, [&](const CuttingPlane &other_plane) {
                            return other_plane.signed_distance(position) <= 1e-8 * p_spacing;
                        }))
                        continue;
                    plan.m_edge_fractions.try_emplace(std::minmax(vertex, other), vertex < other ? fraction : 1. - fraction);
                }
            }
        }
        return plan;
    }

    TriangleMesh SurfaceSymmetry::subdivide_boundary_edges(const TriangleMesh &p_source,
                                                            const BoundaryRefinement &p_plan)
    {
        const auto &points = p_source.m_vertices;
        auto vertices = points;
        std::map<std::pair<Index, Index>, Index> insertions;
        for (const auto &[edge, fraction] : p_plan.m_edge_fractions)
        {
            if (vertices.size() >= static_cast<std::size_t>(std::numeric_limits<Index>::max()))
                throw std::length_error("Boundary refinement exceeds vertex index range");
            insertions.emplace(edge, static_cast<Index>(vertices.size()));
            vertices.push_back(add_scaled(points[edge.first], fraction, difference(points[edge.second], points[edge.first])));
        }
        // Both source faces share the same edge site. A source triangle can have up to three splits.
        std::vector<Triangle> faces;
        for (const auto &face : p_source.m_topology.triangles())
        {
            std::array<Triangle, 4> children{face};
            std::size_t count = 1;
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const Index start = face[corner], end = face[(corner + 1) % 3];
                const auto split = insertions.find(std::minmax(start, end));
                if (split == insertions.end())
                    continue;
                for (std::size_t child = 0; child < count; ++child)
                {
                    auto &triangle = children[child];
                    auto site = std::ranges::find(triangle, start);
                    if (site == triangle.end())
                        continue;
                    const auto index = site - triangle.begin();
                    if (triangle[(index + 1) % 3] == end)
                    {
                        const Index third = triangle[(index + 2) % 3];
                        triangle = {start, split->second, third};
                        children[count++] = {split->second, end, third};
                        break;
                    }
                }
            }
            faces.insert(faces.end(), children.begin(), children.begin() + count);
        }
        return TriangleMesh{std::move(vertices), std::move(faces)};
    }

    bool SurfaceSymmetry::is_mirror(const CutDomain &p_domain, const Index p_wall)
    {
        const auto &action = p_domain.m_group[p_wall];
        return p_domain.m_inverse_indices[p_wall] == p_wall &&
               std::abs(action[0] + action[5] + action[10] - 1.) < 1e-8;
    }

    void SurfaceSymmetry::space_mirror_samples(SymmetryPatch &p_patch, const CutDomain &p_domain)
    {
        const auto &surface = p_domain.m_surface->get();
        const double spacing = p_domain.m_limits.m_target_edge_length;
        const double target = .18 * spacing;
        auto &points = p_patch.m_mesh.m_vertices;
        std::vector<std::vector<Index>> incident(points.size());
        const auto faces = p_patch.m_mesh.m_topology.triangles();
        for (std::size_t face_index = 0; face_index < faces.size(); ++face_index)
            for (const Index vertex : faces[face_index])
                incident[vertex].push_back(static_cast<Index>(face_index));

        // Consider both ends of open rails, with one move per point at junctions.
        std::vector<Index> nearest_wall(points.size(), HalfEdgeMesh::m_invalid);
        for (const auto &[start, end, wall] : p_patch.m_boundary_edges)
            if (is_mirror(p_domain, wall))
                for (const Index vertex : {start, end})
                {
                    auto &selected = nearest_wall[vertex];
                    if (selected < 0 || p_domain.m_planes[wall - 1].signed_distance(points[vertex]) <
                                        p_domain.m_planes[selected - 1].signed_distance(points[vertex]))
                        selected = wall;
                }
        SurfaceMapper::PositionWorkspace workspace;
        for (std::size_t vertex = 0; vertex < points.size(); ++vertex)
        {
            const Index wall = nearest_wall[vertex];
            const Index source = p_patch.m_source_indices[vertex];
            if (wall < 0 || static_cast<std::size_t>(source) >= p_domain.m_sample_nodes.size() ||
                p_domain.m_fixed[source] || incident[vertex].empty())
                continue;
            const auto &plane = p_domain.m_planes[wall - 1];
            const Point3 original = points[vertex];
            const double clearance = plane.signed_distance(original);
            if (clearance >= .5 * target)
                continue;

            // The chart origin is the sample. Solve for the shortest physical
            // tangent displacement that increases the signed mirror distance.
            const auto node = p_domain.m_sample_nodes[source];
            const auto pole = difference({}, node);
            const Point3 axis = std::abs(pole[0]) < .8 ? Point3{1., 0., 0.} : Point3{0., 1., 0.};
            const auto tangent = unit_direction(cross_product(pole, axis));
            const SphereFrame frame{tangent, cross_product(pole, tangent), pole};
            const auto jacobian = SurfaceMapper{}.evaluate_in_chart(
                surface, p_domain.m_sample_nodes.subspan(source, 1), frame, EvaluationOrder::first).m_first.front();
            const Point3 first{jacobian[0][0], jacobian[1][0], jacobian[2][0]};
            const Point3 second{jacobian[0][1], jacobian[1][1], jacobian[2][1]};
            const auto transverse = cross_product(cross_product(first, second), plane.m_normal);
            const Point2 direction{dot_product(second, transverse), -dot_product(first, transverse)};
            const double slope = dot_product(transverse, transverse);
            if (!(slope > 1e-12 * dot_product(first, first) * dot_product(second, second)))
                continue;

            double scale = (target - clearance) / slope;
            for (int attempt = 0; attempt < 6; ++attempt, scale *= .5)
            {
                const Point2 offset{scale * direction[0], scale * direction[1]};
                if (!std::isfinite(offset[0]) || !std::isfinite(offset[1]))
                    break;
                const auto trial_node = utils::lift_from_chart(offset, frame);
                Point3 trial;
                try
                {
                    trial = SurfaceMapper::evaluate_position(surface, trial_node, workspace);
                    if (workspace.m_control_indices.size() < 3)
                        continue;
                }
                catch (const NumericalError &)
                {
                    continue; // Outside basis coverage. Retry closer to the original sample.
                }
                if (length(difference(trial, original)) > .25 * spacing ||
                    !(plane.signed_distance(trial) > clearance) ||
                    std::ranges::any_of(p_domain.m_planes, [&](const CuttingPlane &p_plane) {
                        return p_plane.signed_distance(trial) < std::min(clearance, p_plane.signed_distance(original));
                    }))
                    continue;
                const bool valid = std::ranges::all_of(incident[vertex], [&](const Index p_face) {
                    const auto &face = faces[p_face];
                    const auto corner = std::ranges::find(face, vertex) - face.begin();
                    const auto &start = points[face[(corner + 1) % 3]];
                    const auto &end = points[face[(corner + 2) % 3]];
                    const auto before = normal(original, start, end);
                    return dot_product(before, normal(trial, start, end)) > .5 * dot_product(before, before);
                });
                if (valid)
                {
                    points[vertex] = trial;
                    break;
                }
            }
        }
    }

    SurfaceSymmetry::SymmetryPatch SurfaceSymmetry::extract_patch(const TriangleMesh &p_source, const CutDomain &p_domain,
                                                                  const double p_margin, std::span<const Index> p_collar_anchors) const
    {
        const auto &planes = p_domain.m_planes;
        const auto &active = p_domain.m_active_planes;
        const double tolerance = p_domain.m_limits.m_target_edge_length * 1e-8;
        std::vector<double> clearance(p_source.m_vertices.size(), std::numeric_limits<double>::infinity());
        for (std::size_t vertex = 0; vertex < clearance.size(); ++vertex)
            for (const auto &plane : planes)
                clearance[vertex] =
                    std::min(clearance[vertex], plane.signed_distance(p_source.m_vertices[vertex]));
        auto region = cut_primary_region(p_source, clearance, p_margin, tolerance, p_collar_anchors);
        std::map<std::pair<Index, Index>, std::vector<std::array<Index, 3>>> boundary_sides;
        for (const auto &[start, end, outside] : region.m_boundary_edges)
        {
            const auto midpoint = add_scaled(p_source.m_vertices[start], .5,
                                             difference(p_source.m_vertices[end], p_source.m_vertices[start]));
            Index neighbor = -1;
            double best = std::numeric_limits<double>::infinity();
            for (std::size_t plane = 0; plane < planes.size(); ++plane)
            {
                if (!active[plane])
                    continue;
                const double middle_distance = planes[plane].signed_distance(midpoint);
                const double outside_distance = planes[plane].signed_distance(p_source.m_vertices[outside]);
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
            boundary_sides[std::minmax(start, end)].push_back({start, end, neighbor});
        }

        // Two newly inserted tips can form a three-edge mirror loop attached
        // to the retained mesh only at its third vertex. Mirroring that loop
        // would create a separate closed shell sharing two nonmanifold vertices.
        if (p_domain.m_surface && p_source.m_vertices.size() > p_domain.m_sample_nodes.size())
        {
            const auto source_faces = p_source.m_topology.triangles();
            std::vector<int> incidence(p_source.m_vertices.size());
            for (std::size_t index = 0; index < source_faces.size(); ++index)
                if (region.m_retained_faces[index])
                    for (const Index vertex : source_faces[index])
                        ++incidence[vertex];
            for (std::size_t index = 0; index < source_faces.size(); ++index)
            {
                if (!region.m_retained_faces[index])
                    continue;
                const auto &face = source_faces[index];
                const auto tip = [&](const Index p_vertex) {
                    return static_cast<std::size_t>(p_vertex) >= p_domain.m_sample_nodes.size() &&
                           incidence[p_vertex] == 1;
                };
                if (std::ranges::count_if(face, tip) != 2 ||
                    !std::ranges::any_of(face, [&](const Index p_vertex) { return incidence[p_vertex] > 1; }))
                    continue;
                const auto wall = [&](const Index p_first, const Index p_second) {
                    const auto found = boundary_sides.find(std::minmax(p_first, p_second));
                    return found != boundary_sides.end() && found->second.size() == 1
                        ? found->second.front()[2] : HalfEdgeMesh::m_invalid;
                };
                const Index neighbor = wall(face[0], face[1]);
                if (neighbor < 0 || wall(face[1], face[2]) != neighbor || wall(face[2], face[0]) != neighbor ||
                    !is_mirror(p_domain, neighbor))
                    continue;
                region.m_retained_faces[index] = false;
                for (std::size_t corner = 0; corner < 3; ++corner)
                {
                    if (tip(face[corner]))
                        region.m_face_vertices[face[corner]] = false;
                    boundary_sides.erase(std::minmax(face[corner], face[(corner + 1) % 3]));
                }
            }
        }

        SymmetryPatch patch;
        // A coarse edge is a port only if its two sides lead to different chambers.
        // Group by source indices so that the final local numbering is needed only once.
        auto used_vertices = std::move(region.m_face_vertices);
        for (const auto &[edge, sides] : boundary_sides)
        {
            if (sides.size() == 2 && sides[0][2] == sides[1][2])
                continue;
            used_vertices[edge.first] = used_vertices[edge.second] = true;
            patch.m_boundary_edges.insert(patch.m_boundary_edges.end(), sides.begin(), sides.end());
        }
        std::vector<Index> local(used_vertices.size(), HalfEdgeMesh::m_invalid);
        for (std::size_t vertex = 0; vertex < local.size(); ++vertex)
            if (used_vertices[vertex])
            {
                local[vertex] = static_cast<Index>(patch.m_source_indices.size());
                patch.m_source_indices.push_back(static_cast<Index>(vertex));
                patch.m_mesh.m_vertices.push_back(p_source.m_vertices[vertex]);
            }

        std::vector<Triangle> faces;
        const auto source_faces = p_source.m_topology.triangles();
        for (std::size_t index = 0; index < source_faces.size(); ++index)
            if (region.m_retained_faces[index])
            {
                const auto &face = source_faces[index];
                faces.push_back({local[face[0]], local[face[1]], local[face[2]]});
            }
        patch.m_mesh.m_topology.append_faces(faces, patch.m_source_indices.size());
        for (auto &edge : patch.m_boundary_edges)
        {
            edge[0] = local[edge[0]];
            edge[1] = local[edge[1]];
        }
        std::set<std::array<Index, 2>> corners;
        for (const auto &face : p_source.m_topology.triangles())
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto vertex = face[corner], outside = face[(corner + 1) % 3];
                if (local[vertex] < 0)
                    continue;
                for (std::size_t plane = 0; plane < planes.size(); ++plane)
                    if (active[plane] &&
                        planes[plane].signed_distance(p_source.m_vertices[outside]) <= tolerance)
                        corners.insert({local[vertex], static_cast<Index>(plane + 1)});
            }
        patch.m_corner_neighbors.assign(corners.begin(), corners.end());
        if (p_domain.m_surface)
            space_mirror_samples(patch, p_domain);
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
        const SymmetryPatch &p_patch, const CutDomain &p_domain,
        const TriangleMesh &p_mesh, const EdgeWindings &p_windings) const
    {
        const auto &group = p_domain.m_group;
        const std::size_t primary_count = p_patch.m_mesh.m_vertices.size();
        /// Collects wall chains still open after prescribed fixed connections.
        /// @param[in] p_copy_index Physical group copy.
        /// @param[in] p_neighbor_index Wall leading to its neighboring copy.
        /// @return Oriented local-control chains for this wall.
        const auto open_chains = [&](const std::size_t p_copy_index, const Index p_neighbor_index) {
            std::vector<std::array<Index, 3>> open_edges;
            for (const auto &boundary_edge : p_patch.m_boundary_edges)
                if (boundary_edge[2] == p_neighbor_index)
                {
                    const auto found = p_windings.find(
                        std::minmax(static_cast<Index>(p_copy_index * primary_count + boundary_edge[0]),
                                    static_cast<Index>(p_copy_index * primary_count + boundary_edge[1])));
                    if (found == p_windings.end() || found->second != 0)
                        open_edges.push_back(boundary_edge);
                }
            return seam_chains(open_edges, p_neighbor_index);
        };
        std::vector<SeamInterface> result;
        for (std::size_t neighbor_index = 1; neighbor_index < group.size(); ++neighbor_index)
        {
            const Index inverse_index = p_domain.m_inverse_indices[neighbor_index];
            const bool mirror_wall = is_mirror(p_domain, static_cast<Index>(neighbor_index));
            for (std::size_t copy_index = 0; copy_index < group.size(); ++copy_index)
            {
                const Index target_copy =
                    transform_index(group, compose(group[copy_index], group[neighbor_index]));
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
                        if (determinant(group[neighbor_index]) > 0.)
                            std::ranges::reverse(second_chain);
                        if (closed)
                            second_chain.pop_back();
                        std::vector<std::pair<double, std::size_t>> ranked_phases;
                        const std::size_t phase_count = closed ? second_chain.size() : 1;
                        for (std::size_t phase_index = 0; phase_index < phase_count; ++phase_index)
                        {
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
                        interface.m_source_neighbor = static_cast<Index>(neighbor_index);
                        interface.m_reverse_faces = determinant(group[copy_index]) < 0.;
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

    // Closing a-b-c replaces two rim edges by a-c. Work in the primary patch so
    // that every image receives exactly the same new faces and shortened rails.
    bool SurfaceSymmetry::close_rail_ears(SymmetryPatch &p_patch, const CutDomain &p_domain)
    {
        auto &mesh = p_patch.m_mesh;
        auto &edges = p_patch.m_boundary_edges;
        const auto original_size = edges.size();
        const auto fixed = [&](Index vertex) {
            const auto source = static_cast<std::size_t>(p_patch.m_source_indices[vertex]);
            return source < p_domain.m_fixed.size() && p_domain.m_fixed[source];
        };
        while (!edges.empty())
        {
            std::vector<Index> incoming(mesh.m_vertices.size(), -1), outgoing(incoming);
            std::vector<Index> rim;
            for (std::size_t i = 0; i < edges.size(); ++i)
            {
                const auto [a, b, wall] = edges[i];
                incoming[b] = incoming[b] == -1 ? static_cast<Index>(i) : -2;
                outgoing[a] = outgoing[a] == -1 ? static_cast<Index>(i) : -2;
                rim.push_back(a);
                rim.push_back(b);
            }
            std::vector<std::vector<Point3>> opposite_rails(p_domain.m_group.size());
            for (const auto &[from, to, other_wall] : edges)
            {
                const Index wall = p_domain.m_inverse_indices[other_wall];
                auto &opposite = opposite_rails[wall];
                opposite.push_back(apply_transform(p_domain.m_group[wall], mesh.m_vertices[from]));
                if (outgoing[to] < 0 || edges[outgoing[to]][2] != other_wall)
                    opposite.push_back(apply_transform(p_domain.m_group[wall], mesh.m_vertices[to]));
            }
            const auto context = stitching_context(mesh, rim);
            struct Ear { double gain; Index first, second; Triangle face; };
            std::vector<Ear> candidates;
            for (const auto &[a, b, wall] : edges)
            {
                const Index first = incoming[b], second = outgoing[b];
                if (first < 0 || second < 0 || opposite_rails[wall].empty()) continue;
                const Index c = edges[second][1];
                if (wall != edges[second][2] || a == c) continue;
                // Keep a fixed-to-free boundary transition on the rail. A chord
                // through this corner would join cap-interior points to the side wall.
                if (fixed(a) != fixed(b) || fixed(b) != fixed(c)) continue;
                const Triangle ear{a, b, c};
                if (!context.m_incident_faces.contains(std::minmax(a, b)) ||
                    !context.m_incident_faces.contains(std::minmax(b, c)) ||
                    context.m_incident_faces.contains(std::minmax(a, c)) ||
                    !boundary_compatible(mesh, context, ear))
                    continue;
                // Estimate the two triangulations of a-b-c-p with a nearby
                // vertex p of the actual inverse wall in its adjacent chamber.
                const auto midpoint = add_scaled(mesh.m_vertices[a], .5,
                                                 difference(mesh.m_vertices[c], mesh.m_vertices[a]));
                const auto closest = std::ranges::min_element(opposite_rails[wall], {}, [&](const Point3 &point) {
                    const auto offset = difference(point, midpoint);
                    return dot_product(offset, offset);
                });
                const std::array<Point3, 4> points{mesh.m_vertices[a], mesh.m_vertices[b], mesh.m_vertices[c], *closest};
                const auto score = [&](Triangle face, Triangle next) {
                    return utils::triangle_quality_cost(points, face, p_domain.m_limits) +
                           utils::triangle_quality_cost(points, next, p_domain.m_limits) +
                           utils::normal_difference_cost(points, face, next, p_domain.m_limits);
                };
                const double across = score({0, 1, 3}, {1, 2, 3});
                const double same_side = score({0, 1, 2}, {0, 2, 3});
                if (std::isfinite(same_side) && same_side < across)
                    candidates.push_back({across - same_side, first, second, ear});
            }
            std::stable_sort(candidates.begin(), candidates.end(),
                             [](const Ear &a, const Ear &b) { return a.gain > b.gain; });
            std::vector<char> used(mesh.m_vertices.size());
            std::vector<Triangle> accepted;
            for (const auto &[gain, first, second, face] : candidates)
            {
                const auto [a, b, c] = face;
                if (used[a] || used[b] || used[c]) continue;
                if (std::ranges::any_of(accepted, [&](const Triangle &other) {
                        return intersecting_interiors(mesh.m_vertices, face, other);
                    })) continue;
                accepted.push_back(face);
                used[a] = used[b] = used[c] = true;
                edges[first][1] = c;
                edges[second][2] = -1;
            }
            if (accepted.empty()) break;
            mesh.m_topology.append_faces(accepted, mesh.m_vertices.size());
            std::erase_if(edges, [](const auto &edge) { return edge[2] < 0; });
        }
        return edges.size() < original_size;
    }

    SymmetricMesh SurfaceSymmetry::copy_primary_patch(const SymmetryPatch &p_patch,
                                                      std::span<const AffineTransform> p_group)
    {
        SymmetricMesh result;
        auto &mesh = result.m_mesh;
        const auto count = p_patch.m_mesh.m_vertices.size();
        if (count < 2 || count > std::size_t(std::numeric_limits<Index>::max()) / p_group.size())
            throw std::invalid_argument("Primary region has too few controls or exceeds the index range");
        result.m_correspondence.m_relations.resize(count * p_group.size());
        result.m_correspondence.m_transforms.assign(p_group.begin(), p_group.end());
        for (std::size_t tile = 0; tile < p_group.size(); ++tile)
        {
            const auto &transform = p_group[tile];
            for (std::size_t primary = 0; primary < count; ++primary)
            {
                const Index image = static_cast<Index>(tile * count + primary);
                mesh.m_vertices.push_back(apply_transform(transform, p_patch.m_mesh.m_vertices[primary]));
                result.m_correspondence.m_relations[primary * p_group.size() + tile] = {
                    static_cast<Index>(primary), image, static_cast<Index>(tile)};
            }
            for (auto face : p_patch.m_mesh.m_topology.triangles())
            {
                for (auto &corner : face)
                    corner += static_cast<Index>(tile * count);
                if (determinant(transform) < 0)
                    std::swap(face[0], face[2]);
                mesh.m_topology.append_faces(std::array<Triangle, 1>{face}, mesh.m_vertices.size());
            }
        }
        mesh.m_topology.append_faces({}, mesh.m_vertices.size());
        return result;
    }

    SurfaceSymmetry::EdgeWindings SurfaceSymmetry::copied_edge_windings(const HalfEdgeMesh &p_topology)
    {
        EdgeWindings windings;
        for (const auto &face : p_topology.triangles())
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const Index from = face[corner], to = face[(corner + 1) % 3];
                const int sign = from < to ? 1 : -1;
                auto [entry, inserted] = windings.try_emplace(std::minmax(from, to), sign);
                if (!inserted)
                {
                    if (entry->second != -sign)
                        throw NumericalError("Copied faces have inconsistent edge incidence");
                    entry->second = 0;
                }
            }
        return windings;
    }

    HalfEdgeMesh SurfaceSymmetry::select_zipper_strip(const TriangleMesh &p_mesh, const SeamInterface &p_interface,
                                                      const CutDomain &p_domain)
    {
        double best_cost = std::numeric_limits<double>::infinity();
        HalfEdgeMesh selected_strip;
        std::string failure_reason;
        const auto context =
            stitching_context(p_mesh, p_interface.m_first_chain, p_interface.m_second_candidates.front());
        for (const auto &second_chain : p_interface.m_second_candidates)
            try
            {
                auto candidate = stitch_strip_path(p_interface.m_first_chain, second_chain, p_mesh, context,
                    p_interface.m_reverse_faces, p_domain.m_limits, p_domain.m_strip_path_budget);
                if (p_domain.m_strip_path_budget == 1)
                    return candidate;
                const double total_cost = patch_cost(p_mesh, context, candidate.triangles(), p_domain.m_limits);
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
        if (selected_strip.triangles().empty())
        {
            throw NumericalError("No valid geometric seam for paired ports: copy=" +
                                 std::to_string(p_interface.m_source_copy) +
                                 " neighbor=" + std::to_string(p_interface.m_source_neighbor) +
                                 " controls=" + std::to_string(p_interface.m_first_chain.size()) +
                                 ": " + failure_reason);
        }
        return selected_strip;
    }

    void SurfaceSymmetry::optimize_closed_seams(TriangleMesh &p_mesh, std::size_t p_preserved_faces,
                                                std::size_t p_copy_size, const MeshQualityOptions &p_limits)
    {
        if (p_mesh.m_topology.triangles().size() + 4 != 2 * p_mesh.m_vertices.size())
            throw NumericalError("Symmetry strips did not close a genus-zero mesh");
        validate_seams(p_mesh, p_preserved_faces);
        auto validated = p_mesh.m_topology;
        utils::optimize_edge_flips(p_mesh.m_vertices, p_mesh.m_topology, 10000, {}, 0, p_limits, p_copy_size);
        if (!std::ranges::equal(p_mesh.m_topology.triangles(), validated.triangles()))
        {
            try
            {
                validate_seams(p_mesh, p_preserved_faces);
            }
            catch (const NumericalError &)
            {
                p_mesh.m_topology = std::move(validated);
            }
        }
    }

    SymmetricMesh SurfaceSymmetry::copy_and_stitch(const SymmetryPatch &p_patch,
                                                   const CutDomain &p_domain) const
    {
        auto result = copy_primary_patch(p_patch, p_domain.m_group);
        auto &mesh = result.m_mesh;
        const auto preserved_faces = mesh.m_topology.triangles().size();
        auto windings = copied_edge_windings(mesh.m_topology);
        auto interfaces = pair_interfaces(p_patch, p_domain, mesh, windings);
        connect_junctions(mesh, p_patch, p_domain.m_group, interfaces, std::move(windings), p_domain.m_limits);
        for (const auto &interface : interfaces)
        {
            const auto strip = select_zipper_strip(mesh, interface, p_domain);
            mesh.m_topology.append_faces(strip.triangles(), mesh.m_vertices.size());
        }
        optimize_closed_seams(mesh, preserved_faces, p_patch.m_mesh.m_vertices.size(), p_domain.m_limits);
        return result;
    }

    static void validate_group_settings(const SymmetryGroup &p_options)
    {
        if (!std::isfinite(p_options.m_spacing) || p_options.m_spacing <= 0)
            throw std::invalid_argument("Control spacing must be positive");
        if (!std::isfinite(p_options.m_min_triangle_angle_degrees) ||
            p_options.m_min_triangle_angle_degrees < 0. || p_options.m_min_triangle_angle_degrees >= 60. ||
            !std::isfinite(p_options.m_max_normal_angle_degrees) ||
            p_options.m_max_normal_angle_degrees < 0. || p_options.m_max_normal_angle_degrees > 180.)
            throw std::invalid_argument("Invalid symmetry seam angle limits");
        const auto direction = unit_direction(p_options.m_primary_direction);
        if (!std::ranges::all_of(direction, [](double p_value) { return std::isfinite(p_value); }))
            throw std::invalid_argument("Primary direction must be finite and nonzero");
    }

    void SurfaceSymmetry::validate_restored(const SurfaceSnapshot &p_snapshot)
    {
        const auto &options = p_snapshot.m_options.m_constraints;
        validate_group_settings(options);
        const auto group = symmetry_group(options.m_generators);
        const auto &map = p_snapshot.m_symmetry;
        const auto &points = p_snapshot.m_control_mesh.m_vertices;
        if (group.size() != map.m_transforms.size() || map.m_relations.size() != points.size() ||
            points.size() % group.size() || map.m_fixed_count != options.m_fixed_control_indices.size())
            throw std::invalid_argument("Invalid checkpoint dimensions");
        if (!std::ranges::equal(group, map.m_transforms, equivalent_transform))
            throw std::invalid_argument("Checkpoint transform differs from generator closure");
        for (std::size_t i = 0; i < map.m_fixed_count; ++i)
            if (options.m_fixed_control_indices[i] != static_cast<Index>(i))
                throw std::invalid_argument("Invalid fixed prefix");
        std::vector<bool> used(points.size());
        for (std::size_t i = 0; i < points.size(); ++i)
        {
            const auto [primary, image, action] = map.m_relations[i];
            const auto a = i % group.size();
            if (primary < 0 || image < 0 || std::size_t(primary) >= points.size() ||
                std::size_t(image) >= points.size() || used[image] || action != static_cast<Index>(a) ||
                primary != map.m_relations[i-a][1] || (std::size_t(primary)<map.m_fixed_count) != (std::size_t(image)<map.m_fixed_count))
                throw std::invalid_argument("Invalid checkpoint orbit");
            used[image] = true;
            const auto expected = apply_transform(group[a], points[primary]);
            if (length(difference(expected, points[image])) > 1e-9*(1.+length(expected)))
                throw std::invalid_argument("Checkpoint coordinates differ from their orbit");
        }
    }

    SurfaceSymmetry::CutDomain SurfaceSymmetry::prepare_cut_domain(const TriangleMesh &p_source,
                                                                  const SymmetryGroup &p_options)
    {
        validate_group_settings(p_options);
        CutDomain domain;
        auto &prescribed_controls = domain.m_fixed;
        prescribed_controls.resize(p_source.m_vertices.size());
        for (const Index control_index : p_options.m_fixed_control_indices)
        {
            if (control_index < 0 || static_cast<std::size_t>(control_index) >= prescribed_controls.size() ||
                prescribed_controls[control_index])
                throw std::invalid_argument("Invalid or duplicate fixed control index");
            prescribed_controls[control_index] = true;
        }
        domain.m_group = symmetry_group(p_options.m_generators);
        domain.m_inverse_indices.reserve(domain.m_group.size());
        for (const auto &action : domain.m_group)
        {
            const auto inverse = std::ranges::find_if(domain.m_group, [&](const AffineTransform &p_other) {
                return equivalent_transform(compose(action, p_other), identity);
            });
            if (inverse == domain.m_group.end())
                throw NumericalError("A symmetry seam wall has no inverse");
            domain.m_inverse_indices.push_back(static_cast<Index>(inverse - domain.m_group.begin()));
        }
        domain.m_direction = unit_direction(p_options.m_primary_direction);
        for (const auto &transform : domain.m_group)
            domain.m_center = add_scaled(domain.m_center, 1. / domain.m_group.size(), apply_transform(transform, {}));
        domain.m_limits = {
            p_options.m_min_triangle_angle_degrees * std::numbers::pi / 180.,
            std::cos(p_options.m_max_normal_angle_degrees * std::numbers::pi / 180.),
            p_options.m_spacing};
        domain.m_planes = cutting_planes(domain.m_group, domain.m_center, domain.m_direction);
        domain.m_active_planes = active_boundaries(domain.m_planes, domain.m_direction);
        return domain;
    }

    std::optional<SurfaceSymmetry::CutCandidate> SurfaceSymmetry::stitch_rail_variants(
        const SymmetryPatch &p_patch, std::size_t p_original_count, const CutDomain &p_domain,
        std::exception_ptr &p_last_failure) const
    {
        std::optional<CutCandidate> best;
        for (const bool shorten_rails : {false, true})
        {
            try
            {
                std::optional<SymmetryPatch> shortened;
                if (shorten_rails)
                {
                    shortened.emplace(p_patch);
                    if (!close_rail_ears(*shortened, p_domain))
                        continue;
                }
                const auto &patch = shortened ? *shortened : p_patch;
                auto mesh = copy_and_stitch(patch, p_domain);
                const auto quality = seam_quality(mesh.m_mesh, p_domain.m_group.size(), p_original_count,
                    p_patch.m_mesh.m_topology.triangles().size(), patch.m_mesh.m_topology.triangles().size(), p_domain.m_limits);
                if (!best || (quality.m_minimum_angle >= best->m_quality.m_minimum_angle - 1e-10 &&
                              quality.m_total_face_cost < best->m_quality.m_total_face_cost))
                    best = CutCandidate{std::move(mesh), quality, p_patch.m_source_indices};
            }
            catch (const NumericalError &) { p_last_failure = std::current_exception(); }
            catch (const std::invalid_argument &error) { p_last_failure = std::make_exception_ptr(NumericalError(error.what())); }
        }
        return best;
    }

    std::optional<SurfaceSymmetry::CutCandidate> SurfaceSymmetry::stitch_refined_boundary(
        const TriangleMesh &p_source, const SymmetryPatch &p_patch, const CutDomain &p_domain,
        const SymmetryGroup &p_options, double p_width, std::exception_ptr &p_last_failure) const
    {
        const auto plan = plan_boundary_refinement(p_source, p_patch, p_domain, p_options.m_spacing);
        if (plan.m_edge_fractions.empty() && plan.m_restore.empty()) return {};
        auto anchors = p_options.m_fixed_control_indices;
        anchors.insert(anchors.end(), plan.m_restore.begin(), plan.m_restore.end());
        std::optional<TriangleMesh> refined;
        if (!plan.m_edge_fractions.empty())
            refined.emplace(subdivide_boundary_edges(p_source, plan));
        const auto adjusted = extract_patch(refined ? *refined : p_source, p_domain, p_width, anchors);
        if (!std::ranges::includes(adjusted.m_source_indices, p_patch.m_source_indices)) return {};
        // Original source IDs precede the newly inserted vertices.
        const auto first_inserted = std::ranges::lower_bound(adjusted.m_source_indices, static_cast<Index>(p_domain.m_fixed.size()));
        return stitch_rail_variants(adjusted, first_inserted - adjusted.m_source_indices.begin(), p_domain, p_last_failure);
    }

    std::optional<SurfaceSymmetry::CutCandidate> SurfaceSymmetry::select_stitched_cut(
        const TriangleMesh &p_source, const SymmetryGroup &p_options, const CutDomain &p_domain, std::exception_ptr &p_last_failure) const
    {
        std::optional<CutCandidate> best;
        std::set<std::vector<Index>> attempted_regions;
        bool overlong_preferred_seam = false;
        for (const double fraction : {.18, .09, 0., .36, .54, .72, .90, 1.})
        {
            if (best && fraction > .18 && (!overlong_preferred_seam || fraction > .54))
                break;
            const double width = fraction * p_options.m_spacing;
            std::optional<CutCandidate> candidate;
            try
            {
                const auto patch = extract_patch(p_source, p_domain, width, p_options.m_fixed_control_indices);
                if (!attempted_regions.insert(patch.m_source_indices).second) continue;
                candidate = stitch_rail_variants(patch, patch.m_source_indices.size(), p_domain, p_last_failure);
                auto refined = stitch_refined_boundary(p_source, patch, p_domain, p_options, width, p_last_failure);
                if (refined && (!candidate || improves_seam(refined->m_quality, candidate->m_quality)))
                    candidate = std::move(refined);
            }
            catch (const NumericalError &) { p_last_failure = std::current_exception(); }
            catch (const std::invalid_argument &error)
            {
                p_last_failure = std::make_exception_ptr(NumericalError(std::string("Symmetry candidate topology: ") + error.what()));
            }
            if (!candidate) continue;
            if (!best) overlong_preferred_seam = candidate->m_quality.m_longest_edge > 2.5 * p_options.m_spacing;
            // Prefer wider angles between fold-free cuts. Include the excess
            // normal cost for opposing faces when comparing reconstruction cuts.
            const auto score = [&](const SeamQuality &p_quality) {
                if (!p_domain.m_limits.m_balance_slivers)
                    return -p_quality.m_minimum_angle;
                return p_quality.m_worst_face_cost + std::max(0., p_quality.m_worst_normal_cost - 1.);
            };
            if (!best || score(candidate->m_quality) < score(best->m_quality))
                best = std::move(candidate);
            if (best->m_quality.m_minimum_angle >= std::numbers::pi / 12. &&
                (!p_domain.m_limits.m_balance_slivers || best->m_quality.m_worst_normal_cost <= 1.))
                break;
        }
        return best;
    }

    void SurfaceSymmetry::validate_cut_clearance(const TriangleMesh &p_mesh, const CutDomain &p_domain,
                                                 double p_tolerance)
    {
        const auto on_cut = [&](const Point3 &p_point) {
            Point3 primary = p_point;
            double best = dot_product(difference(primary, p_domain.m_center), p_domain.m_direction);
            for (const auto &transform : p_domain.m_group)
            {
                const auto image = apply_transform(transform, p_point);
                const double score = dot_product(difference(image, p_domain.m_center), p_domain.m_direction);
                if (score > best)
                {
                    best = score;
                    primary = image;
                }
            }
            return std::ranges::any_of(p_domain.m_planes, [&](const CuttingPlane &p_plane) {
                return p_plane.signed_distance(primary) <= p_tolerance;
            });
        };
        for (const auto &position : p_mesh.m_vertices)
            if (on_cut(position))
                throw NumericalError("A copied primary control lies on a cutting seam");
    }

    void SurfaceSymmetry::index_fixed_orbits(SymmetricMesh &p_stitched, std::span<const Index> p_source_indices,
                                             std::span<const char> p_fixed)
    {
        auto &mesh = p_stitched.m_mesh;
        auto &map = p_stitched.m_correspondence;
        std::vector<Index> fixed_vertices;
        for (const auto &relation : map.m_relations)
        {
            const auto source_index = static_cast<std::size_t>(p_source_indices[relation[0]]);
            if (source_index < p_fixed.size() && p_fixed[source_index])
                fixed_vertices.push_back(relation[1]);
        }
        map.m_fixed_count = fixed_vertices.size();
        if (fixed_vertices.empty())
            return;
        const auto remap = utils::move_vertices_to_front(mesh, fixed_vertices);
        for (auto &relation : map.m_relations)
        {
            relation[0] = remap[relation[0]];
            relation[1] = remap[relation[1]];
        }
    }

    SymmetricMesh SurfaceSymmetry::build_group(const SurfaceSnapshot &p_source,
                                                const SymmetryGroup &p_options,
                                                const std::optional<std::reference_wrapper<const SurfaceState>> p_surface) const
    {
        if (p_surface && p_source.m_reference_nodes.size() != p_source.m_control_mesh.m_vertices.size())
            throw std::invalid_argument("A reconstruction sample requires a matching reference point");
        auto domain = prepare_cut_domain(p_source.m_control_mesh, p_options);
        std::exception_ptr last_failure;
        for (const bool refine_cut : {false, true})
        {
            if (refine_cut && !p_surface) break;
            std::optional<TriangleMesh> refined;
            if (refine_cut)
            {
                // A coarse whole-face cut can leave a junction without a visible pole.
                // Refine crossing edges on the existing linear geometry before retrying.
                // Fixed-to-fixed edges retain their original connectivity.
                BoundaryRefinement refinement;
                const auto &mesh = p_source.m_control_mesh;
                for (const auto &face : mesh.m_topology.triangles())
                    for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
                    {
                        const auto first_vertex = face[corner_index], second_vertex = face[(corner_index + 1) % 3];
                        if (domain.m_fixed[first_vertex] && domain.m_fixed[second_vertex]) continue;
                        for (std::size_t plane_index = 0; plane_index < domain.m_planes.size(); ++plane_index)
                            if (domain.m_active_planes[plane_index] &&
                                domain.m_planes[plane_index].signed_distance(mesh.m_vertices[first_vertex]) *
                                domain.m_planes[plane_index].signed_distance(mesh.m_vertices[second_vertex]) <= 0.)
                                refinement.m_edge_fractions.try_emplace(std::minmax(first_vertex, second_vertex), .5);
                    }
                refined.emplace(subdivide_boundary_edges(mesh, refinement));
                domain = prepare_cut_domain(*refined, p_options);
            }
            domain.m_limits.m_balance_slivers = p_surface.has_value();
            domain.m_surface = p_surface;
            domain.m_sample_nodes = p_source.m_reference_nodes;
            const auto &mesh = refined ? *refined : p_source.m_control_mesh;
            // Try alternative alignments and cuts before branching on intersecting faces.
            for (const int path_budget : {1, 256})
            {
                domain.m_strip_path_budget = path_budget;
                auto selected = select_stitched_cut(mesh, p_options, domain, last_failure);
                if (!selected) continue;
                validate_cut_clearance(selected->m_stitched.m_mesh, domain, p_options.m_spacing * 1e-8);
                index_fixed_orbits(selected->m_stitched, selected->m_source_indices, domain.m_fixed);
                return std::move(selected->m_stitched);
            }
        }
        if (last_failure) std::rethrow_exception(last_failure);
        throw NumericalError("No valid symmetry candidate");
    }

} // namespace cpgeo::detail
