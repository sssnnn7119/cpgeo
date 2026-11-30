#include "detail/surface_symmetry.h"
#include "half_edge_mesh.h"
#include "types/numerical_error.h"
#include "types/stitching_limits.h"
#include "types/stitching_context.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <numbers>
#include <set>

namespace cpgeo::detail
{
    namespace
    {
        constexpr double seam_clearance_fraction = .18;
        constexpr std::size_t seam_refinement_trials = 13;
        constexpr std::size_t seam_widening_trials = 3;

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
            return {first_edge_vector[1] * second_edge_vector[2] - first_edge_vector[2] * second_edge_vector[1],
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
                if (std::abs(p_first[component] - p_second[component]) > 1e-9 * (1 + std::abs(p_first[component])))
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
                sides[corner] =
                    length(difference(p_vertices[p_triangle[corner]], p_vertices[p_triangle[(corner + 1) % 3]]));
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

        /// Tests the normals of adjacent physical triangles against a cosine threshold.
        /// @param[in] p_first First double-area normal.
        /// @param[in] p_second Second double-area normal.
        /// @param[in] p_cosine Minimum permitted cosine.
        /// @return Whether both triangles have positive area and compatible normals.
        bool compatible_normals(const Point3 &p_first, const Point3 &p_second, const double p_cosine)
        {
            const double product = length(p_first) * length(p_second);
            return product > 0. && dot_product(p_first, p_second) >= p_cosine * product;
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

        /// Extracts supported planar features and their existing crease cosine.
        /// @param[in] p_mesh Copied source triangles before adding seams.
        /// @return Unit normal, plane offset and inherited minimum crease cosine per feature.
        std::vector<PlanarSeamFeature> planar_features(const TriangleMesh &p_mesh)
        {
            const auto &points = p_mesh.m_vertices;
            double scale = 1.;
            for (const auto &point : points)
                scale = std::max(scale, length(difference(point, points.front())));
            const double tolerance = 1e-8 * scale;
            std::map<std::array<long long, 4>, std::vector<Index>> groups;
            for (std::size_t face = 0; face < p_mesh.m_triangles.size(); ++face)
            {
                const auto &triangle = p_mesh.m_triangles[face];
                const auto face_normal = normal(points[triangle[0]], points[triangle[1]], points[triangle[2]]);
                if (length(face_normal) == 0.)
                    continue;
                const auto unit = unit_direction(face_normal);
                groups[{std::llround(unit[0] * 1e8), std::llround(unit[1] * 1e8), std::llround(unit[2] * 1e8),
                        std::llround(dot_product(unit, difference(points[triangle[0]], points.front())) /
                                     tolerance)}]
                    .push_back(static_cast<Index>(face));
            }
            const auto edges = incident_faces(p_mesh);
            std::vector<PlanarSeamFeature> features;
            for (const auto &[key, faces] : groups)
            {
                if (faces.size() < 4)
                    continue;
                const auto &first = p_mesh.m_triangles[faces.front()];
                const auto unit = unit_direction(normal(points[first[0]], points[first[1]], points[first[2]]));
                const double offset = dot_product(unit, points[first[0]]);
                double minimum = 0., maximum = 0.;
                for (const auto &point : points)
                {
                    const double distance = dot_product(unit, point) - offset;
                    minimum = std::min(minimum, distance);
                    maximum = std::max(maximum, distance);
                }
                if (minimum < -tolerance && maximum > tolerance)
                    continue;
                double cosine = 0.;
                const std::set<Index> feature_faces(faces.begin(), faces.end());
                for (const auto face : faces)
                {
                    const auto &triangle = p_mesh.m_triangles[face];
                    for (std::size_t corner = 0; corner < 3; ++corner)
                        for (const auto adjacent :
                             edges.at(std::minmax(triangle[corner], triangle[(corner + 1) % 3])))
                            if (!feature_faces.contains(adjacent))
                            {
                                const auto &other = p_mesh.m_triangles[adjacent];
                                const auto other_normal =
                                    normal(points[other[0]], points[other[1]], points[other[2]]);
                                if (length(other_normal) > 0.)
                                    cosine =
                                        std::min(cosine, dot_product(unit, other_normal) / length(other_normal));
                            }
                }
                features.push_back({unit, offset, cosine});
            }
            return features;
        }

        /// Checks adjacent triangle normals against this solve's configured angle limit.
        /// @param[in] p_mesh Physical coordinates for both triangles.
        /// @param[in] p_first First triangle.
        /// @param[in] p_second Second triangle.
        /// @param[in] p_limits Normal cosine and minimum triangle angle.
        /// @return Whether both triangles have positive area and satisfy the normal-angle bound.
        bool faces_compatible(const TriangleMesh &p_mesh, const Triangle &p_first, const Triangle &p_second,
                              const StitchingLimits &p_limits)
        {
            const auto &points = p_mesh.m_vertices;
            const auto first_normal = normal(points[p_first[0]], points[p_first[1]], points[p_first[2]]);
            const auto second_normal = normal(points[p_second[0]], points[p_second[1]], points[p_second[2]]);
            if (!compatible_normals(first_normal, second_normal, p_limits.m_normal_cosine - 1e-9))
                return false;
            if (!p_limits.m_prefer_smooth || compatible_normals(first_normal, second_normal, -1e-9))
                return true;
            for (const auto &feature : p_limits.m_planar_features)
            {
                const auto on_feature = [&](const Triangle &p_triangle, const Point3 &p_normal) {
                    return compatible_normals(feature.m_normal, p_normal, 1. - 1e-9) &&
                           std::ranges::all_of(p_triangle, [&](const Index p_vertex) {
                               return std::abs(dot_product(feature.m_normal, points[p_vertex]) -
                                               feature.m_offset) < 1e-8 * (1. + std::abs(feature.m_offset));
                           });
                };
                if ((on_feature(p_first, first_normal) || on_feature(p_second, second_normal)) &&
                    compatible_normals(first_normal, second_normal, feature.m_crease_cosine - 1e-7))
                    return true;
            }
            return false;
        }

        /// Tests overlap of two closed physical triangles with separating axes.
        /// @param[in] p_points Physical vertices.
        /// @param[in] p_first First triangle.
        /// @param[in] p_second Second triangle sharing no vertex with the first.
        /// @return Whether the triangles intersect, including coplanar contact.
        bool intersecting_triangles(std::span<const Point3> p_points, const Triangle &p_first,
                                    const Triangle &p_second)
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
                return first_max < second_min - 1e-10 * scale || second_max < first_min - 1e-10 * scale;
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
                bounds[axis] = std::min(
                    {p_points[p_triangle[0]][axis], p_points[p_triangle[1]][axis], p_points[p_triangle[2]][axis]});
                bounds[axis + 3] = std::max(
                    {p_points[p_triangle[0]][axis], p_points[p_triangle[1]][axis], p_points[p_triangle[2]][axis]});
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

        /// Builds reusable topology and collision data for a bounded seam solve.
        /// @param[in] p_mesh Existing physical triangles.
        /// @param[in] p_first First rim or complete junction loop.
        /// @param[in] p_second Optional second rim.
        /// @return Edge incidence and existing faces overlapping the rim region.
        StitchingContext stitching_context(const TriangleMesh &p_mesh, std::span<const Index> p_first,
                                           std::span<const Index> p_second = {})
        {
            StitchingContext context;
            context.m_incident_faces = incident_faces(p_mesh);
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
                }
            }
            return context;
        }

        /// Checks a candidate against existing edge incidence, winding and adjoining face normals.
        /// @param[in] p_mesh Existing physical triangles.
        /// @param[in] p_context Existing edge incidence and nearby face bounds.
        /// @param[in] p_triangle Proposed triangle in final physical winding.
        /// @param[in] p_limits Configured normal-angle and minimum triangle-angle bounds.
        /// @return Whether the triangle has positive area and extends only open boundary edges.
        bool boundary_compatible(const TriangleMesh &p_mesh, const StitchingContext &p_context,
                                 const Triangle &p_triangle, const StitchingLimits &p_limits)
        {
            if (p_triangle[0] == p_triangle[1] || p_triangle[1] == p_triangle[2] || p_triangle[2] == p_triangle[0])
                return false;
            const auto &points = p_mesh.m_vertices;
            const auto face_normal = normal(points[p_triangle[0]], points[p_triangle[1]], points[p_triangle[2]]);
            const double edge_scale = std::max({length(difference(points[p_triangle[0]], points[p_triangle[1]])),
                                                length(difference(points[p_triangle[1]], points[p_triangle[2]])),
                                                length(difference(points[p_triangle[2]], points[p_triangle[0]]))});
            if (length(face_normal) <= 1e-12 * edge_scale * edge_scale)
                return false;
            if (!(triangle_quality(points, p_triangle) > p_limits.m_minimum_angle))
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
                if (!reversed || !faces_compatible(p_mesh, p_triangle, existing, p_limits))
                    return false;
            }
            const auto bounds = triangle_bounds(points, p_triangle);
            for (std::size_t candidate = 0; candidate < p_context.m_face_indices.size(); ++candidate)
            {
                if (separated_bounds(bounds, p_context.m_face_bounds[candidate]))
                    continue;
                const auto &existing = p_mesh.m_triangles[p_context.m_face_indices[candidate]];
                if (std::ranges::any_of(p_triangle, [&](const Index p_vertex) {
                        return std::ranges::find(existing, p_vertex) != existing.end();
                    }))
                    continue;
                if (intersecting_triangles(points, p_triangle, existing))
                    return false;
            }
            return true;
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
                const auto edge = difference(points[p_triangle[corner]], points[p_triangle[(corner + 1) % 3]]);
                squared_edges += dot_product(edge, edge);
            }
            const double double_area =
                length(normal(points[p_triangle[0]], points[p_triangle[1]], points[p_triangle[2]]));
            const double distortion = squared_edges / (2. * std::sqrt(3.) * double_area);
            return 1. / (distortion * distortion);
        }

        /// Triangulates a strip with a previous-face state and closed-loop normal compatibility.
        /// @param[in] p_first First rim in strip order.
        /// @param[in] p_second Other rim in reverse boundary order.
        /// @param[in] p_mesh Copied physical mesh including all previously committed faces.
        /// @param[in] p_reverse Reverses each proposed triangle for a reflected source tile.
        /// @param[in] p_limits Configured normal-angle and minimum triangle-angle bounds.
        /// @return A minimum-total-distortion path with compatible normals and manifold edge incidence.
        std::vector<Triangle> stitch_strip_path(std::span<const Index> p_first, std::span<const Index> p_second,
                                                const TriangleMesh &p_mesh, const bool p_reverse,
                                                const StitchingLimits &p_limits)
        {
            const auto first_count = p_first.size(), second_count = p_second.size();
            if (first_count < 2 || second_count < 2 ||
                first_count > std::numeric_limits<std::size_t>::max() / second_count / 2)
                throw NumericalError("Invalid periodic seam chain");
            const bool closed = p_first.front() == p_first.back() && p_second.front() == p_second.back();
            const auto context = stitching_context(p_mesh, p_first, p_second);
            const auto triangle_at = [&](const std::size_t p_first_index, const std::size_t p_second_index,
                                         const std::size_t p_step) {
                Triangle triangle =
                    p_step == 0
                        ? Triangle{p_first[p_first_index - 1], p_first[p_first_index], p_second[p_second_index]}
                        : Triangle{p_first[p_first_index], p_second[p_second_index], p_second[p_second_index - 1]};
                if (p_reverse)
                    std::swap(triangle[0], triangle[2]);
                return triangle;
            };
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
                            const auto before_first = first - (step == 0), before_second = second - (step == 1);
                            if ((before_first || before_second) &&
                                scores[before_first * second_count + before_second][0] < 0 &&
                                scores[before_first * second_count + before_second][1] < 0)
                                continue;
                            const auto triangle = triangle_at(first, second, step);
                            if (!boundary_compatible(p_mesh, context, triangle, p_limits))
                                continue;
                            const double quality = triangle_score(p_mesh, triangle);
                            const auto position = first * second_count + second;
                            if (before_first == 0 && before_second == 0)
                            {
                                if (step == initial_step)
                                    scores[position][step] = quality;
                                continue;
                            }
                            for (std::size_t prior = 0; prior < 2; ++prior)
                            {
                                const double before = scores[before_first * second_count + before_second][prior];
                                if (before < 0)
                                    continue;
                                const double score = 1. / (1. / quality + 1. / before);
                                if (score <= scores[position][step])
                                    continue;
                                const auto preceding = triangle_at(before_first, before_second, prior);
                                if (!faces_compatible(p_mesh, triangle, preceding, p_limits))
                                    continue;
                                scores[position][step] = score;
                                previous[position][step] = static_cast<int>(prior);
                            }
                        }
                    }
                for (std::size_t final_step = 0; final_step < 2; ++final_step)
                {
                    const double score = scores.back()[final_step];
                    if (score <= best_score ||
                        (closed &&
                         !faces_compatible(p_mesh, initial,
                                           triangle_at(first_count - 1, second_count - 1, final_step), p_limits)))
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
                throw NumericalError("No manifold seam path satisfies the adjacent-normal constraints");
            return best_strip;
        }

        /// Triangulates a junction polygon with normal-compatible interval dynamic programming.
        /// @param[in] p_loop Existing boundary in incident-face winding order.
        /// @param[in] p_mesh Physical source mesh and already stitched strips.
        /// @param[in] p_limits Configured normal-angle and minimum triangle-angle bounds.
        /// @return Reverse-wound cap triangles minimizing total distortion.
        std::vector<Triangle> stitch_polygon(std::span<const Index> p_loop, const TriangleMesh &p_mesh,
                                             const StitchingLimits &p_limits)
        {
            const auto count = p_loop.size();
            if (count < 3 || count > std::numeric_limits<std::size_t>::max() / count / count)
                throw NumericalError("Invalid symmetry junction polygon");
            const auto context = stitching_context(p_mesh, p_loop);
            const auto position = [&](std::size_t p_first, std::size_t p_last, std::size_t p_split) {
                return (p_first * count + p_last) * count + p_split;
            };
            const auto triangle_at = [&](std::size_t p_first, std::size_t p_last,
                                         std::size_t p_split) -> Triangle {
                return {p_loop[p_last], p_loop[p_split], p_loop[p_first]};
            };
            std::vector<double> scores(count * count * count, -1.);
            std::vector<std::array<Index, 2>> children(scores.size(), {-1, -1});
            for (std::size_t width = 2; width < count; ++width)
                for (std::size_t first = 0; first + width < count; ++first)
                {
                    const auto last = first + width;
                    for (std::size_t split = first + 1; split < last; ++split)
                    {
                        const auto triangle = triangle_at(first, last, split);
                        if (!boundary_compatible(p_mesh, context, triangle, p_limits))
                            continue;
                        double score = triangle_score(p_mesh, triangle);
                        std::array<Index, 2> selected{-1, -1};
                        bool valid = true;
                        for (std::size_t side = 0; side < 2; ++side)
                        {
                            const auto begin = side == 0 ? first : split, end = side == 0 ? split : last;
                            if (end == begin + 1)
                                continue;
                            double best = -1.;
                            for (std::size_t child = begin + 1; child < end; ++child)
                            {
                                const double candidate = scores[position(begin, end, child)];
                                if (candidate <= best ||
                                    !faces_compatible(p_mesh, triangle, triangle_at(begin, end, child), p_limits))
                                    continue;
                                best = candidate;
                                selected[side] = static_cast<Index>(child);
                            }
                            if (best < 0)
                            {
                                valid = false;
                                break;
                            }
                            score = 1. / (1. / score + 1. / best);
                        }
                        if (valid)
                        {
                            scores[position(first, last, split)] = score;
                            children[position(first, last, split)] = selected;
                        }
                    }
                }
            Index best_split = -1;
            double best = -1.;
            for (std::size_t split = 1; split + 1 < count; ++split)
                if (scores[position(0, count - 1, split)] > best)
                {
                    best = scores[position(0, count - 1, split)];
                    best_split = static_cast<Index>(split);
                }
            if (best_split < 0)
                throw NumericalError("No manifold junction cap satisfies the adjacent-normal constraints");
            std::vector<std::array<std::size_t, 3>> pending{{0, count - 1, static_cast<std::size_t>(best_split)}};
            std::vector<Triangle> triangles;
            while (!pending.empty())
            {
                const auto [first, last, split] = pending.back();
                pending.pop_back();
                triangles.push_back(triangle_at(first, last, split));
                const auto selected = children[position(first, last, split)];
                if (selected[0] >= 0)
                    pending.push_back({first, split, static_cast<std::size_t>(selected[0])});
                if (selected[1] >= 0)
                    pending.push_back({split, last, static_cast<std::size_t>(selected[1])});
            }
            return triangles;
        }

        /// Triangulates an entire seam boundary with additive interval dynamic programming.
        /// @param[in] p_loop Directed source boundary including its cap teeth.
        /// @param[in] p_mesh Copied source mesh and previously completed holes.
        /// @param[in] p_limits Relaxed quality preferences for a topology-valid fallback.
        /// @return Minimum-total-distortion triangles over the complete boundary.
        std::vector<Triangle> stitch_complete_loop(std::span<const Index> p_loop, const TriangleMesh &p_mesh,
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
            for (std::size_t width = 2; width < count; ++width)
                for (std::size_t first = 0; first + width < count; ++first)
                {
                    const auto last = first + width;
                    for (std::size_t split = first + 1; split < last; ++split)
                    {
                        const double children = costs[first * count + split] + costs[split * count + last];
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

        /// Separates planar end-face runs before solving the curved connecting strip.
        /// @param[in] p_first First directed rim.
        /// @param[in] p_second Opposite rim in reverse boundary order.
        /// @param[in] p_mesh Existing physical mesh.
        /// @param[in] p_reverse Reverses the strip winding for a reflected tile.
        /// @param[in] p_limits Configured normal-angle and minimum triangle-angle bounds.
        /// @return Planar interval-DP triangles followed by the normal-compatible strip path.
        std::vector<Triangle> stitch_strip(std::span<const Index> p_first, std::span<const Index> p_second,
                                           const TriangleMesh &p_mesh, const bool p_reverse,
                                           const StitchingLimits &p_limits)
        {
            try
            {
                return stitch_strip_path(p_first, p_second, p_mesh, p_reverse, p_limits);
            }
            catch (const NumericalError &)
            {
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

        /// Verifies topology, new seam normals and nonadjacent geometric intersections.
        /// @param[in] p_mesh Completed physical mesh.
        /// @param[in] p_preserved_faces Number of leading source faces and fixed input constraints.
        /// @param[in] p_limits Configured normal-angle and minimum triangle-angle bounds.
        void validate_seams(const TriangleMesh &p_mesh, const std::size_t p_preserved_faces,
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
                if (!(triangle_quality(p_mesh.m_vertices, p_mesh.m_triangles[face]) > p_limits.m_minimum_angle))
                    throw NumericalError("A seam triangle violates the minimum-angle bound");
            for (std::size_t face = p_preserved_faces; face < p_mesh.m_triangles.size(); ++face)
                for (std::size_t corner = 0; corner < 3; ++corner)
                {
                    const auto adjacent = topology.twin(static_cast<Index>(3 * face + corner)) / 3;
                    if (!faces_compatible(p_mesh, p_mesh.m_triangles[face], p_mesh.m_triangles[adjacent],
                                          p_limits))
                        throw NumericalError("A stitched seam has incompatible adjacent normals");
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
                    if (std::ranges::any_of(first, [&](Index p_vertex) {
                            return std::ranges::find(second, p_vertex) != second.end();
                        }))
                        continue;
                    if (intersecting_triangles(p_mesh.m_vertices, first, second))
                        throw NumericalError("A stitched seam intersects a nonadjacent triangle");
                }
        }

        /// Closes junction loops between stitched boundary strips using their existing rim vertices.
        /// @param[in] p_mesh Copied source faces and inter-patch strips.
        /// @param[in] p_patch Original boundary vertex provenance.
        /// @param[in] p_group Copy transformations.
        /// @param[in] p_limits Configured normal-angle and minimum triangle-angle bounds.
        /// @return Closed mesh with the original vertices and source faces preserved.
        TriangleMesh close_junctions(TriangleMesh p_mesh, const SymmetryPatch &p_patch,
                                     std::span<const AffineTransform> p_group, const StitchingLimits &p_limits)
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
    } // namespace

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
            const auto difference_vector = difference(p_direction, apply_transform(transform, p_direction, true));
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
            std::vector<Point3> candidates{add_scaled(p_direction, -dot_product(p_direction, normal), normal)};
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
                if (length(candidate) > 1e-10 && std::ranges::all_of(p_planes, [&](const CuttingPlane &p_other) {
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

    SymmetryPatch SurfaceSymmetry::extract_patch(const SurfaceSnapshot &p_source,
                                                 std::span<const AffineTransform> p_group, const Point3 &p_center,
                                                 const Point3 &p_direction, const double p_spacing,
                                                 const double p_margin,
                                                 std::span<const Index> p_fixed_indices) const
    {
        const auto planes = cutting_planes(p_group, p_center, p_direction);
        const auto active = active_boundaries(planes, p_direction);
        const auto &source = p_source.m_control_mesh;
        const double tolerance = p_spacing * 1e-8;
        std::vector<double> clearance(source.m_vertices.size(), std::numeric_limits<double>::infinity());
        for (std::size_t vertex = 0; vertex < clearance.size(); ++vertex)
            for (const auto &plane : planes)
                clearance[vertex] = std::min(clearance[vertex], plane.signed_distance(source.m_vertices[vertex]));
        std::vector<char> fixed(source.m_vertices.size());
        for (const Index vertex : p_fixed_indices)
        {
            if (vertex < 0 || std::size_t(vertex) >= fixed.size())
                throw std::invalid_argument("Invalid fixed control index");
            fixed[vertex] = true;
        }
        double margin = p_margin;
        const auto retained = [&](Index p_vertex) {
            return clearance[p_vertex] > tolerance && (fixed[p_vertex] || clearance[p_vertex] >= margin);
        };
        if (std::ranges::none_of(source.m_triangles, [&](const Triangle &p_face) {
                return (retained(p_face[0]) + retained(p_face[1]) + retained(p_face[2])) >= 2;
            }))
            margin = tolerance;
        SymmetryPatch patch;
        std::vector<Index> local(source.m_vertices.size(), -1);
        for (std::size_t vertex = 0; vertex < local.size(); ++vertex)
            if (retained(static_cast<Index>(vertex)))
            {
                local[vertex] = static_cast<Index>(patch.m_mesh.m_vertices.size());
                patch.m_mesh.m_vertices.push_back(source.m_vertices[vertex]);
                patch.m_source_indices.push_back(static_cast<Index>(vertex));
            }
        std::map<std::pair<Index, Index>, std::vector<std::array<Index, 3>>> partial;
        for (const auto &face : source.m_triangles)
        {
            if (std::ranges::all_of(face, [&](Index p_vertex) { return local[p_vertex] >= 0; }))
            {
                patch.m_mesh.m_triangles.push_back({local[face[0]], local[face[1]], local[face[2]]});
                continue;
            }
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto start = face[corner], end = face[(corner + 1) % 3], outside = face[(corner + 2) % 3];
                if (local[start] < 0 || local[end] < 0)
                    continue;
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
                    throw NumericalError("A cut edge has no outward neighboring chamber");
                partial[std::minmax(local[start], local[end])].push_back({local[start], local[end], neighbor});
            }
        }
        for (const auto &[edge, sides] : partial)
        {
            if (sides.size() == 2 && sides[0][2] == sides[1][2])
                continue;
            patch.m_boundary_edges.insert(patch.m_boundary_edges.end(), sides.begin(), sides.end());
        }
        std::set<std::array<Index, 2>> corners;
        for (const auto &face : source.m_triangles)
            for (std::size_t corner = 0; corner < 3; ++corner)
            {
                const auto vertex = face[corner], outside = face[(corner + 1) % 3];
                if (local[vertex] < 0)
                    continue;
                for (std::size_t plane = 0; plane < planes.size(); ++plane)
                    if (active[plane] && planes[plane].signed_distance(source.m_vertices[outside]) <= tolerance)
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
                    auto candidate = std::lower_bound(prescribed.begin(), prescribed.end(), image[0] - tolerance,
                                                      [&](Index p_vertex, double p_coordinate) {
                                                          return source.m_vertices[p_vertex][0] < p_coordinate;
                                                      });
                    for (;
                         candidate != prescribed.end() && source.m_vertices[*candidate][0] <= image[0] + tolerance;
                         ++candidate)
                        if (length(difference(source.m_vertices[*candidate], image)) <= tolerance)
                        {
                            prescribed_images[*candidate] = static_cast<Index>(tile * primary_count + primary);
                            break;
                        }
                }
        const bool complete_fixed_orbits =
            std::ranges::all_of(p_fixed_indices, [&](Index p_vertex) { return prescribed_images[p_vertex] >= 0; });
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
        const auto source_edges = incident_faces(mesh);
        const auto open_chains = [&](const std::size_t p_tile, const Index p_neighbor) {
            std::vector<std::array<Index, 3>> remaining;
            for (const auto &edge : p_patch.m_boundary_edges)
            {
                if (edge[2] != p_neighbor)
                    continue;
                const auto found = source_edges.find(std::minmax(static_cast<Index>(p_tile * count + edge[0]),
                                                                 static_cast<Index>(p_tile * count + edge[1])));
                if (found == source_edges.end() || found->second.size() < 2)
                    remaining.push_back(edge);
            }
            return seam_chains(remaining, p_neighbor);
        };
        const auto preserved_faces = mesh.m_triangles.size();
        const auto &limits = p_limits;
        const TriangleMesh source_mesh = mesh;
        try
        {
            for (std::size_t neighbor = 1; neighbor < p_group.size(); ++neighbor)
            {
                const auto inverse =
                    std::ranges::find_if(p_group,
                                         [&](const AffineTransform &p_transform) {
                                             return equivalent_transform(compose(p_group[neighbor], p_transform),
                                                                         identity);
                                         }) -
                    p_group.begin();
                for (std::size_t tile = 0; tile < p_group.size(); ++tile)
                {
                    const auto other = transform_index(p_group, compose(p_group[tile], p_group[neighbor]));
                    if (static_cast<Index>(tile) > other)
                        continue;
                    const auto first_chains = open_chains(tile, static_cast<Index>(neighbor));
                    const auto second_chains =
                        open_chains(static_cast<std::size_t>(other), static_cast<Index>(inverse));
                    std::vector<char> used(second_chains.size());
                    for (const auto &first_chain : first_chains)
                    {
                        const bool closed = first_chain.front() == first_chain.back();
                        std::vector<Index> first;
                        for (const auto vertex : first_chain)
                            first.push_back(static_cast<Index>(tile * count + vertex));
                        std::vector<std::vector<Index>> candidates;
                        std::vector<std::size_t> owners;
                        std::multimap<double, std::size_t> priorities;
                        for (std::size_t candidate = 0; candidate < second_chains.size(); ++candidate)
                        {
                            if (used[candidate])
                                continue;
                            auto chain = second_chains[candidate];
                            if ((chain.front() == chain.back()) != closed)
                                continue;
                            if (determinant(p_group[neighbor]) > 0)
                                std::ranges::reverse(chain);
                            if (closed)
                                chain.pop_back();
                            const auto phases = closed ? chain.size() : 1;
                            for (std::size_t phase = 0; phase < phases; ++phase)
                            {
                                std::vector<Index> second;
                                for (std::size_t vertex = 0; vertex < chain.size(); ++vertex)
                                    second.push_back(static_cast<Index>(other * count +
                                                                        chain[(vertex + phase) % chain.size()]));
                                if (closed)
                                    second.push_back(second.front());
                                const double score = length(difference(mesh.m_vertices[first.front()],
                                                                       mesh.m_vertices[second.front()])) +
                                                     length(difference(mesh.m_vertices[first.back()],
                                                                       mesh.m_vertices[second.back()]));
                                priorities.emplace(score, candidates.size());
                                candidates.push_back(std::move(second));
                                owners.push_back(candidate);
                            }
                        }
                        double best_cost = std::numeric_limits<double>::infinity();
                        std::size_t selected_owner = 0;
                        std::vector<Triangle> selected_strip;
                        for (const auto &[endpoint_distance, candidate] : priorities)
                        {
                            try
                            {
                                auto strip = stitch_strip(first, candidates[candidate], mesh,
                                                          determinant(p_group[tile]) < 0, limits);
                                double cost = 0.;
                                for (const auto &triangle : strip)
                                    cost += 1. / triangle_score(mesh, triangle);
                                if (cost < best_cost)
                                {
                                    best_cost = cost;
                                    selected_strip = std::move(strip);
                                    selected_owner = owners[candidate];
                                }
                            }
                            catch (const NumericalError &)
                            {
                            }
                        }
                        if (selected_strip.empty())
                            throw NumericalError("No boundary pairing admits a manifold normal-compatible seam");
                        mesh.m_triangles.insert(mesh.m_triangles.end(), selected_strip.begin(),
                                                selected_strip.end());
                        used[selected_owner] = true;
                    }
                    if (std::ranges::count(used, true) != static_cast<std::ptrdiff_t>(second_chains.size()))
                        throw NumericalError("A periodic boundary chain has no partner");
                }
            }
            mesh = close_junctions(std::move(mesh), p_patch, p_group, limits);
            validate_seams(mesh, preserved_faces, limits);
        }
        catch (const NumericalError &)
        {
            if (limits.m_minimum_angle != 0. || limits.m_normal_cosine > -1. + 1e-12 || limits.m_prefer_smooth)
                throw;
            // Closing each source boundary with a disk cannot join separate symmetry copies.
            if (p_group.size() > 1 && (!limits.m_preserve_fixed_connectivity || p_patch.m_fixed_triangles.empty()))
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
        if (!std::isfinite(p_options.m_min_triangle_angle_degrees) ||
            p_options.m_min_triangle_angle_degrees < 0. || p_options.m_min_triangle_angle_degrees >= 60. ||
            !std::isfinite(p_options.m_max_normal_angle_degrees) || p_options.m_max_normal_angle_degrees < 0. ||
            p_options.m_max_normal_angle_degrees > 180.)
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
            std::cos(p_options.m_max_normal_angle_degrees * std::numbers::pi / 180.), false,
            planar_features(p_source.m_control_mesh)};
        SymmetryPatch patch;
        SymmetricMesh result;
        bool accepted = false;
        std::vector<StitchingLimits> preferences;
        /// Appends a distinct quality preference to the ordered search.
        /// @param[in] p_minimum_angle Preferred minimum interior angle in radians.
        /// @param[in] p_maximum_angle Preferred adjacent normal angle in degrees.
        /// @param[in] p_prefer_smooth Prioritizes smooth regions while retaining source creases.
        const auto add_preference = [&](const double p_minimum_angle, const double p_maximum_angle,
                                        const bool p_prefer_smooth) {
            auto limits = configured_limits;
            limits.m_minimum_angle = p_minimum_angle;
            limits.m_normal_cosine = std::cos(p_maximum_angle * std::numbers::pi / 180.);
            limits.m_prefer_smooth = p_prefer_smooth;
            // Fixed positions remain exact; crossing cap edges are reusable connectivity preferences.
            for (const bool preserve : {true, false})
            {
                if (!preserve && p_options.m_fixed_control_indices.empty())
                    continue;
                limits.m_preserve_fixed_connectivity = preserve;
                if (std::ranges::none_of(preferences, [&](const StitchingLimits &p_existing) {
                        return p_existing.m_minimum_angle == limits.m_minimum_angle &&
                               p_existing.m_normal_cosine == limits.m_normal_cosine &&
                               p_existing.m_prefer_smooth == limits.m_prefer_smooth &&
                               p_existing.m_preserve_fixed_connectivity == preserve;
                    }))
                    preferences.push_back(limits);
            }
        };
        // Quality targets guide the search. Topology and geometric validity govern acceptance.
        add_preference(configured_limits.m_minimum_angle, p_options.m_max_normal_angle_degrees, true);
        for (const double maximum :
             {std::min(90., p_options.m_max_normal_angle_degrees),
              std::min(150., p_options.m_max_normal_angle_degrees), p_options.m_max_normal_angle_degrees})
            add_preference(configured_limits.m_minimum_angle, maximum, false);
        // Preserve sharp source features before relaxing the requested angle targets globally.
        add_preference(0., p_options.m_max_normal_angle_degrees, true);
        add_preference(0., std::max(150., p_options.m_max_normal_angle_degrees), false);
        add_preference(0., 180., false);
        std::exception_ptr last_failure;
        for (std::size_t preference = 0; preference < preferences.size(); ++preference)
        {
            const auto &limits = preferences[preference];
            std::set<std::vector<Index>> attempted_regions;
            const auto trial_count = seam_refinement_trials + seam_widening_trials;
            for (std::size_t trial = 0; trial < trial_count; ++trial)
            {
                // A narrow jagged rim can admit no valid strip. Try a wider source band after refinement.
                const double fraction =
                    trial < seam_refinement_trials
                        ? std::ldexp(seam_clearance_fraction, -static_cast<int>(trial))
                        : seam_clearance_fraction * static_cast<double>(trial - seam_refinement_trials + 2);
                const double margin = fraction * p_options.m_spacing;
                try
                {
                    patch = extract_patch(p_source, group, center, direction, p_options.m_spacing, margin,
                                          p_options.m_fixed_control_indices);
                    // The retained source indices determine this candidate's coordinates and topology.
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
            auto candidate = std::lower_bound(fixed_indices.begin(), fixed_indices.end(), p_point[0] - tolerance,
                                              [&](const Index p_index, const double p_coordinate) {
                                                  return source.m_vertices[p_index][0] < p_coordinate;
                                              });
            for (; candidate != fixed_indices.end(); ++candidate)
            {
                const auto &position = source.m_vertices[*candidate];
                if (position[0] > p_point[0] + tolerance)
                    break;
                if (std::hypot(position[0] - p_point[0], position[1] - p_point[1], position[2] - p_point[2]) <=
                    tolerance)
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
