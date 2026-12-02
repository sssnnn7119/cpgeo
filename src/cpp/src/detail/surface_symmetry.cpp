#include "detail/surface_symmetry.h"
#include "half_edge_mesh.h"
#include "types/numerical_error.h"
#include "utils/triangulation.h"
#include "utils/mesh_quality.h"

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

    double SurfaceSymmetry::normal_transition_cost(const TriangleMesh &p_mesh, const Triangle &p_first,
                                  const Triangle &p_second, const StitchingLimits &p_limits)
    {
        return utils::normal_difference_cost(p_mesh.m_vertices, p_first, p_second, p_limits.m_quality);
    }

    double SurfaceSymmetry::candidate_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                                           const Triangle &p_triangle, const StitchingLimits &p_limits)
    {
        double cost = utils::triangle_quality_cost(p_mesh.m_vertices, p_triangle, p_limits.m_quality);
        for (std::size_t corner_index = 0; corner_index < 3; ++corner_index)
        {
            const auto found = p_context.m_incident_faces.find(
                std::minmax(p_triangle[corner_index], p_triangle[(corner_index + 1) % 3]));
            if (found == p_context.m_incident_faces.end() || found->second < 0)
                continue;
            cost += normal_transition_cost(p_mesh, p_triangle,
                                            p_mesh.m_topology.triangles()[found->second], p_limits);
        }
        return cost;
    }

    double SurfaceSymmetry::patch_cost(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                                        const std::span<const Triangle> p_triangles,
                                        const StitchingLimits &p_limits)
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
                    cost += normal_transition_cost(p_mesh, entry->second, triangle, p_limits);
            }
        }
        return cost;
    }

    HalfEdgeMesh SurfaceSymmetry::stitch_strip_path(std::span<const Index> p_first,
                                            std::span<const Index> p_second, const TriangleMesh &p_mesh,
                                            const StitchingContext &context, const bool p_reverse, const StitchingLimits &p_limits)
    {
        const auto first_count = p_first.size(), second_count = p_second.size();
        if (first_count < 2 || second_count < 2 ||
            first_count > std::numeric_limits<std::size_t>::max() / second_count / 2)
            throw NumericalError("Invalid periodic seam chain");
        const bool closed = p_first.front() == p_first.back() && p_second.front() == p_second.back();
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
        constexpr double infinity = std::numeric_limits<double>::infinity();
        const auto size = first_count * second_count;
        // Valid costs are nonnegative, infinity marks a geometrically impossible face.
        constexpr double unscored = -1.;
        std::vector<std::array<double, 2>> face_costs(size, {unscored, unscored});
        struct Path
        {
            double m_cost = std::numeric_limits<double>::infinity();
            std::vector<Triangle> m_faces;
            std::set<Triangle> m_excluded;
        };
        const auto solve = [&](const std::set<Triangle> &excluded) {
            Path best;
            best.m_excluded = excluded;
            // For a closed strip the last face also adjoins the first. Condition on the
            // initial direction so the wrap-around normal cost enters the objective once.
            for (int initial_step = 0; initial_step < (closed ? 2 : 1); ++initial_step)
            {
                std::vector<std::array<double, 2>> row_costs(second_count, {infinity, infinity});
                std::vector<std::array<std::int8_t, 2>> previous(size, {-1, -1});
                for (std::size_t left = 0; left < first_count; ++left)
                    for (std::size_t right = 0; right < second_count; ++right)
                    {
                        // Save the previous row at this column before writing the new state.
                        const auto from_above = row_costs[right];
                        row_costs[right] = {infinity, infinity};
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
                            const auto &parent_costs = step == 0 ? from_above : row_costs[prev_right];
                            if (parent != 0 && !std::isfinite(std::min(parent_costs[0], parent_costs[1])))
                                continue;
                            const auto face = triangle_at(left, right, step);
                            if (!excluded.empty() && excluded.contains(triangle_key(face)))
                                continue;
                            auto &cost = face_costs[cell][step];
                            if (cost == unscored)
                                cost = boundary_compatible(p_mesh, context, face)
                                           ? candidate_cost(p_mesh, context, face, p_limits) : infinity;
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
                                    normal_transition_cost(p_mesh, face, preceding, p_limits);
                                if (total < row_costs[right][step])
                                {
                                    row_costs[right][step] = total;
                                    previous[cell][step] = prior;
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
                        total += normal_transition_cost(p_mesh, first_face, last_face, p_limits);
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
        };

        // Each intersection rules out the coexistence of two faces. Search both exclusions
        // in order of their optimal DP cost, so the first valid path is the cheapest.
        std::vector<Path> pending;
        pending.push_back(solve({}));
        std::set<std::set<Triangle>> visited;
        constexpr int max_conflict_paths = 32;
        for (int attempt = 0; attempt < max_conflict_paths && !pending.empty(); ++attempt)
        {
            const auto least = std::ranges::min_element(pending, {}, &Path::m_cost);
            auto path = std::move(*least);
            pending.erase(least);
            if (path.m_faces.empty())
                continue;
            const auto conflict = seam_conflict(p_mesh, path.m_faces);
            if (conflict.m_first_face < 0)
                return HalfEdgeMesh(p_mesh.m_vertices.size(), std::move(path.m_faces));
            for (Index index : {conflict.m_first_face, conflict.m_second_face})
            {
                auto excluded = path.m_excluded;
                excluded.insert(triangle_key(path.m_faces[index]));
                if (!visited.insert(excluded).second)
                    continue;
                auto alternative = solve(excluded);
                if (!alternative.m_faces.empty())
                    pending.push_back(std::move(alternative));
            }
        }
        throw NumericalError("No admissible 3D zipper path for paired rails");
    }

    void SurfaceSymmetry::validate_seams(const TriangleMesh &p_mesh, const std::size_t p_preserved_faces,
                                         std::span<const Triangle> p_before_flips)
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
        std::vector<char> check(faces.size());
        for (std::size_t face = 0; face < faces.size(); ++face)
        {
            check[face] = face >= p_preserved_faces || (!p_before_flips.empty() && faces[face] != p_before_flips[face]);
            if (!check[face])
                continue;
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
        // Sweep overlapping bounds; a flipped source face must also be checked against later faces.
        std::ranges::sort(order, {}, [&](std::size_t face) { return bounds[face][0]; });
        for (std::size_t position = 0; position < order.size(); ++position)
        {
            const auto face = order[position];
            for (std::size_t next = position + 1; next < order.size(); ++next)
            {
                const auto other = order[next];
                if (bounds[other][0] > bounds[face][3])
                    break;
                if ((!check[face] && !check[other]) || separated_bounds(bounds[face], bounds[other]))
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
        result.m_retained_vertices.resize(p_mesh.m_vertices.size());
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
        for (std::size_t face_index = 0; face_index < p_mesh.m_topology.triangles().size(); ++face_index)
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

    void SurfaceSymmetry::connect_junctions(TriangleMesh &p_mesh, const SymmetryPatch &p_patch,
                                            std::span<const AffineTransform> p_group,
                                            std::vector<SeamInterface> &p_interfaces, EdgeWindings p_windings,
                                            const StitchingLimits &p_limits)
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

    namespace
    {
        // Compare final faces spanning two copies, in copy-major numbering before fixed-point remapping.
        struct SeamQuality
        {
            double m_longest_edge = 0.;
            double m_worst_face_cost = 0.;
            double m_worst_normal_cost = 0.;
            double m_minimum_angle = std::numbers::pi;
        };

        SeamQuality seam_quality(const TriangleMesh &p_mesh, const std::size_t p_order,
                                            const MeshQualityOptions &p_quality)
        {
            const auto count = p_mesh.m_vertices.size() / p_order;
            SeamQuality worst;
            const auto faces = p_mesh.m_topology.triangles();
            for (std::size_t index = 0; index < faces.size(); ++index)
            {
                const auto &face = faces[index];
                if (face[0] / count == face[1] / count && face[0] / count == face[2] / count)
                    continue;
                worst.m_minimum_angle = std::min(worst.m_minimum_angle, utils::triangle_minimum_angle(p_mesh.m_vertices, face));
                worst.m_worst_face_cost = std::max(worst.m_worst_face_cost,
                                                    utils::triangle_quality_cost(p_mesh.m_vertices, face, p_quality));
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

        bool improves_seam(const SeamQuality &after, const SeamQuality &before)
        {
            constexpr double tolerance = 1e-9;
            return after.m_longest_edge < before.m_longest_edge * (1. - tolerance) &&
                   after.m_minimum_angle >= before.m_minimum_angle - tolerance &&
                   after.m_worst_face_cost <= before.m_worst_face_cost * (1. + tolerance) &&
                   after.m_worst_normal_cost <= before.m_worst_normal_cost + tolerance;
        }
    }

    SurfaceSymmetry::BoundaryRefinement SurfaceSymmetry::plan_boundary_refinement(
        const TriangleMesh &p_source, const SymmetryPatch &p_patch,
        std::span<const CuttingPlane> p_planes, std::span<const AffineTransform> p_group,
        const double p_spacing, std::span<const char> p_fixed)
    {
        const auto &points = p_source.m_vertices;
        std::vector<char> retained(points.size());
        for (Index vertex : p_patch.m_source_indices)
            retained[vertex] = true;

        std::vector<std::set<Index>> rims(p_group.size());
        std::vector<int> degree(points.size());
        BoundaryRefinement plan;
        for (const auto &[first, second, wall] : p_patch.m_boundary_edges)
        {
            const auto start = p_patch.m_source_indices[first], end = p_patch.m_source_indices[second];
            rims[wall].insert(start);
            rims[wall].insert(end);
            ++degree[start];
            ++degree[end];
            if (!(p_fixed[start] && p_fixed[end]) && length(difference(points[start], points[end])) > 2. * p_spacing)
                plan.m_edge_fractions[std::minmax(start, end)] = .5;
        }
        for (std::size_t wall = 1; wall < rims.size(); ++wall)
        {
            if (rims[wall].empty())
                continue;
            const auto &plane = p_planes[wall - 1];
            const auto inverse = std::ranges::find_if(p_group, [&](const auto &transform) {
                return equivalent_transform(compose(p_group[wall], transform), identity);
            });
            if (inverse == p_group.end())
                throw NumericalError("A symmetry seam wall has no inverse");
            const auto &opposite = rims[inverse - p_group.begin()];
            for (Index vertex : rims[wall])
            {
                const double distance = plane.signed_distance(points[vertex]);
                if (degree[vertex] != 2 || p_fixed[vertex] || distance <= p_spacing)
                    continue;
                // For rotations the nearest site belongs to the transformed inverse wall.
                if (opposite.empty() || std::ranges::any_of(opposite, [&](Index other) {
                        return length(difference(points[vertex], apply_transform(p_group[wall], points[other])))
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
                        std::ranges::all_of(p_planes, [&](const CuttingPlane &wall_plane) {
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
                        std::ranges::any_of(p_planes, [&](const CuttingPlane &other_plane) {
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

    SurfaceSymmetry::SymmetryPatch SurfaceSymmetry::extract_patch(const TriangleMesh &p_source,
                                                 std::span<const AffineTransform> p_group,
                                                 const Point3 &p_center, const Point3 &p_direction,
                                                 const double p_spacing, const double p_margin,
                                                 std::span<const Index> p_fixed_indices,
                                                 std::span<const Index> p_collar_anchors) const
    {
        const auto planes = cutting_planes(p_group, p_center, p_direction);
        const auto active = active_boundaries(planes, p_direction);
        const double tolerance = p_spacing * 1e-8;
        std::vector<double> clearance(p_source.m_vertices.size(), std::numeric_limits<double>::infinity());
        for (std::size_t vertex = 0; vertex < clearance.size(); ++vertex)
            for (const auto &plane : planes)
                clearance[vertex] =
                    std::min(clearance[vertex], plane.signed_distance(p_source.m_vertices[vertex]));
        std::vector<char> fixed(p_source.m_vertices.size());
        for (const Index vertex : p_fixed_indices)
        {
            if (vertex < 0 || std::size_t(vertex) >= fixed.size())
                throw std::invalid_argument("Invalid fixed control index");
            fixed[vertex] = true;
        }
        const auto region = cut_primary_region(p_source, clearance, p_margin, tolerance,
                                               p_collar_anchors.empty() ? p_fixed_indices : p_collar_anchors);
        SymmetryPatch patch;
        std::vector<Index> local(p_source.m_vertices.size(), -1);
        for (std::size_t vertex = 0; vertex < local.size(); ++vertex)
            if (region.m_retained_vertices[vertex])
            {
                local[vertex] = static_cast<Index>(patch.m_mesh.m_vertices.size());
                patch.m_mesh.m_vertices.push_back(p_source.m_vertices[vertex]);
                patch.m_source_indices.push_back(static_cast<Index>(vertex));
            }
        patch.m_mesh.m_topology.append_faces({}, patch.m_mesh.m_vertices.size());
        for (std::size_t face_index = 0; face_index < p_source.m_topology.triangles().size(); ++face_index)
            if (region.m_retained_faces[face_index])
            {
                const auto &face = p_source.m_topology.triangles()[face_index];
                patch.m_mesh.m_topology.append_faces(std::array<Triangle, 1>{Triangle{local[face[0]], local[face[1]], local[face[2]]}}, patch.m_mesh.m_vertices.size());
            }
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
        for (const auto &triangle : patch.m_mesh.m_topology.triangles())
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
        patch.m_mesh.m_topology.remap_vertices(compact_indices, compact_positions.size());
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
        std::vector<Index> prescribed(p_fixed_indices.begin(), p_fixed_indices.end());
        std::stable_sort(prescribed.begin(), prescribed.end(), [&](Index p_first, Index p_second) {
            return p_source.m_vertices[p_first][0] < p_source.m_vertices[p_second][0];
        });
        std::vector<Index> prescribed_images(p_source.m_vertices.size(), -1);
        const auto primary_count = patch.m_source_indices.size();
        for (std::size_t primary = 0; primary < primary_count; ++primary)
            if (fixed[patch.m_source_indices[primary]])
                for (std::size_t tile = 0; tile < p_group.size(); ++tile)
                {
                    const auto image = apply_transform(p_group[tile], patch.m_mesh.m_vertices[primary]);
                    auto candidate =
                        std::lower_bound(prescribed.begin(), prescribed.end(), image[0] - tolerance,
                                         [&](Index p_vertex, double p_coordinate) {
                                             return p_source.m_vertices[p_vertex][0] < p_coordinate;
                                         });
                    for (; candidate != prescribed.end() &&
                           p_source.m_vertices[*candidate][0] <= image[0] + tolerance;
                         ++candidate)
                        if (length(difference(p_source.m_vertices[*candidate], image)) <= tolerance)
                        {
                            prescribed_images[*candidate] =
                                static_cast<Index>(tile * primary_count + primary);
                            break;
                        }
                }
        const bool complete_fixed_orbits = std::ranges::all_of(
            p_fixed_indices, [&](Index p_vertex) { return prescribed_images[p_vertex] >= 0; });
        for (const auto &face : p_source.m_topology.triangles())
            if (complete_fixed_orbits && std::ranges::all_of(face, [&](Index p_vertex) {
                    return fixed[p_vertex] && prescribed_images[p_vertex] >= 0;
                }))
            {
                const Triangle image{prescribed_images[face[0]], prescribed_images[face[1]],
                                     prescribed_images[face[2]]};
                if (image[0] / primary_count != image[1] / primary_count ||
                    image[1] / primary_count != image[2] / primary_count)
                    patch.m_fixed_topology.append_faces(std::array<Triangle, 1>{image}, primary_count * p_group.size());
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
        const TriangleMesh &p_mesh, const EdgeWindings &p_windings) const
    {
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
        if (p_limits.m_preserve_fixed_connectivity)
            mesh.m_topology.append_faces(p_patch.m_fixed_topology.triangles(), mesh.m_vertices.size());
        const auto preserved_faces = mesh.m_topology.triangles().size();
        EdgeWindings windings;
        for (const auto &face : mesh.m_topology.triangles())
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
        auto interfaces = pair_interfaces(p_patch, p_group, mesh, windings);
        connect_junctions(mesh, p_patch, p_group, interfaces, std::move(windings), p_limits);
        for (const auto &interface : interfaces)
        {
            double best_cost = std::numeric_limits<double>::infinity();
            HalfEdgeMesh selected_strip;
            std::string failure_reason;
            const auto context =
                stitching_context(mesh, interface.m_first_chain, interface.m_second_candidates.front());
            for (const auto &second_chain : interface.m_second_candidates)
                try
                {
                    auto candidate = stitch_strip_path(interface.m_first_chain, second_chain, mesh, context,
                                                  interface.m_reverse_faces, p_limits);
                    const double total_cost = patch_cost(mesh, context, candidate.triangles(), p_limits);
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
                                     std::to_string(interface.m_source_copy) +
                                     " neighbor=" + std::to_string(interface.m_source_neighbor) +
                                     " controls=" + std::to_string(interface.m_first_chain.size()) +
                                     ": " + failure_reason);
            }
            mesh.m_topology.append_faces(selected_strip.triangles(), mesh.m_vertices.size());
        }
        if (mesh.m_topology.triangles().size() + 4 != 2 * mesh.m_vertices.size())
            throw NumericalError("Symmetry strips did not close a genus-zero mesh");
        validate_seams(mesh, preserved_faces);
        auto validated = mesh.m_topology;
        utils::optimize_edge_flips(mesh.m_vertices, mesh.m_topology, 10000, {}, 0, p_limits.m_quality);
        try
        {
            validate_seams(mesh, mesh.m_topology.triangles().size(), validated.triangles());
        }
        catch (const NumericalError &)
        {
            mesh.m_topology = std::move(validated);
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
        StitchingLimits limits{
            {p_options.m_min_triangle_angle_degrees * std::numbers::pi / 180.,
             std::cos(p_options.m_max_normal_angle_degrees * std::numbers::pi / 180.),
             p_options.m_spacing}};
        const auto planes = cutting_planes(group, center, direction);
        SymmetryPatch selected_patch;
        SymmetricMesh selected_mesh;
        double best_minimum_angle = -1.;
        bool overlong_preferred_seam = false;
        std::exception_ptr last_failure;
        for (const bool preserve_fixed_connectivity : {true, false})
        {
            if (!preserve_fixed_connectivity && p_options.m_fixed_control_indices.empty())
                continue;
            limits.m_preserve_fixed_connectivity = preserve_fixed_connectivity;
            std::set<std::vector<Index>> attempted_regions;
            for (const double collar_fraction : {.18, .09, 0., .36, .54})
            {
                // Widen an already valid cut only to remove overlong seam triangles.
                if (best_minimum_angle >= 0. && collar_fraction > .18 && !overlong_preferred_seam)
                    break;
                SymmetryPatch patch;
                SymmetricMesh result;
                std::optional<SeamQuality> quality;
                try
                {
                    patch = extract_patch(p_source.m_control_mesh, group, center, direction, p_options.m_spacing,
                                          collar_fraction * p_options.m_spacing,
                                          p_options.m_fixed_control_indices);
                    if (!attempted_regions.insert(patch.m_source_indices).second)
                        continue;
                    try
                    {
                        result = copy_and_stitch(patch, group, limits);
                        quality = seam_quality(result.m_mesh, group.size(), limits.m_quality);
                    }
                    catch (const NumericalError &)
                    {
                        last_failure = std::current_exception();
                    }
                    catch (const std::invalid_argument &exception)
                    {
                        last_failure = std::make_exception_ptr(NumericalError(exception.what()));
                    }
                    const auto plan = plan_boundary_refinement(p_source.m_control_mesh, patch, planes, group,
                                                              p_options.m_spacing, prescribed_controls);
                    if (!plan.m_edge_fractions.empty() || !plan.m_restore.empty())
                    {
                        auto anchors = p_options.m_fixed_control_indices;
                        anchors.insert(anchors.end(), plan.m_restore.begin(), plan.m_restore.end());
                        std::optional<TriangleMesh> refined;
                        if (!plan.m_edge_fractions.empty())
                            refined.emplace(subdivide_boundary_edges(p_source.m_control_mesh, plan));
                        auto adjusted_patch = extract_patch(refined ? *refined : p_source.m_control_mesh, group,
                                                            center, direction, p_options.m_spacing, collar_fraction * p_options.m_spacing,
                                                            p_options.m_fixed_control_indices, anchors);
                        // Retained sites are in ascending source order, with new sites appended.
                        if (std::ranges::includes(adjusted_patch.m_source_indices, patch.m_source_indices))
                        {
                            auto adjusted = copy_and_stitch(adjusted_patch, group, limits);
                            const auto adjusted_quality = seam_quality(adjusted.m_mesh, group.size(), limits.m_quality);
                            if (!quality || improves_seam(adjusted_quality, *quality))
                            {
                                patch = std::move(adjusted_patch);
                                result = std::move(adjusted);
                                quality = adjusted_quality;
                            }
                        }
                    }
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
                if (quality)
                {
                    if (best_minimum_angle < 0.)
                        overlong_preferred_seam = quality->m_longest_edge > 2.5 * p_options.m_spacing;
                    if (quality->m_minimum_angle > best_minimum_angle)
                    {
                        best_minimum_angle = quality->m_minimum_angle;
                        selected_patch = std::move(patch);
                        selected_mesh = std::move(result);
                    }
                    // Search other valid cuts only when a poorly shaped seam warrants it.
                    if (best_minimum_angle >= std::numbers::pi / 12.)
                        break;
                }
            }
            if (best_minimum_angle >= 0.)
                break;
        }
        if (best_minimum_angle < 0.)
        {
            if (last_failure)
                std::rethrow_exception(last_failure);
            throw NumericalError("No valid symmetry candidate");
        }
        const auto &patch = selected_patch;
        auto result = std::move(selected_mesh);
        const auto &source = p_source.m_control_mesh;
        const double tolerance = p_options.m_spacing * 1e-8;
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
            if (static_cast<std::size_t>(patch.m_source_indices[primary]) < fixed.size() &&
                fixed[patch.m_source_indices[primary]])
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
        result.m_mesh.m_topology.remap_vertices(remap, result.m_mesh.m_vertices.size());
        for (auto &relation : result.m_correspondence.m_relations)
        {
            relation[0] = remap[relation[0]];
            relation[1] = remap[relation[1]];
        }
        return result;
    }
} // namespace cpgeo::detail
