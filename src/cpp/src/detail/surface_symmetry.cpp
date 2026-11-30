#include "detail/surface_symmetry.h"
#include "half_edge_mesh.h"
#include "types/numerical_error.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <set>

namespace cpgeo::detail
{
    namespace
    {
        constexpr double seam_clearance_fraction = .18;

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

        /// Triangulates an open strip between two directed boundary chains.
        /// @param[in] p_first First rim in strip order.
        /// @param[in] p_second Other rim in reverse boundary order.
        /// @param[in] p_positions Copied physical vertices.
        /// @return Triangles maximizing the smallest angle along the strip.
        std::vector<Triangle> stitch_strip(std::span<const Index> p_first, std::span<const Index> p_second,
                                           std::span<const Point3> p_positions)
        {
            const auto first_count = p_first.size(), second_count = p_second.size();
            if (first_count < 2 || second_count < 2 ||
                first_count > std::numeric_limits<std::size_t>::max() / second_count)
                throw NumericalError("Invalid periodic seam chain");
            std::vector<double> scores(first_count * second_count, -1.);
            std::vector<char> previous(scores.size(), -1);
            scores[0] = std::numbers::pi;
            for (std::size_t first = 0; first < first_count; ++first)
                for (std::size_t second = 0; second < second_count; ++second)
                    for (int step = 0; step < 2; ++step)
                    {
                        if ((step == 0 && first == 0) || (step == 1 && second == 0))
                            continue;
                        const auto before_first = first - (step == 0), before_second = second - (step == 1);
                        const auto before = before_first * second_count + before_second;
                        if (scores[before] < 0)
                            continue;
                        const Triangle triangle =
                            step == 0 ? Triangle{p_first[before_first], p_first[first], p_second[second]}
                                      : Triangle{p_first[first], p_second[second], p_second[before_second]};
                        const double score = std::min(scores[before], triangle_quality(p_positions, triangle));
                        const auto target = first * second_count + second;
                        if (score > scores[target])
                        {
                            scores[target] = score;
                            previous[target] = static_cast<char>(step);
                        }
                    }
            std::vector<Triangle> triangles;
            auto first = first_count - 1, second = second_count - 1;
            while (first || second)
            {
                const auto step = previous[first * second_count + second];
                if (step == 0)
                {
                    triangles.push_back({p_first[first - 1], p_first[first], p_second[second]});
                    --first;
                }
                else if (step == 1)
                {
                    triangles.push_back({p_first[first], p_second[second], p_second[second - 1]});
                    --second;
                }
                else
                    throw NumericalError("Periodic seam strip has no valid triangulation");
            }
            std::ranges::reverse(triangles);
            return triangles;
        }

        /// Closes junction loops between stitched boundary strips using their existing rim vertices.
        /// @param[in] p_mesh Copied source faces and inter-patch strips.
        /// @param[in] p_patch Original boundary vertex provenance.
        /// @param[in] p_group Copy transformations.
        /// @return Closed mesh with the original vertices and source faces preserved.
        TriangleMesh close_junctions(TriangleMesh p_mesh, const SymmetryPatch &p_patch,
                                     std::span<const AffineTransform> p_group)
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
                    for (std::size_t edge = 0; edge < loop.size(); ++edge)
                    {
                        const auto next = (edge + 1) % loop.size();
                        p_mesh.m_triangles.push_back({loop[next], loop[edge], image[edge]});
                        p_mesh.m_triangles.push_back({loop[next], image[edge], image[next]});
                    }
                    joined[index] = joined[found->second] = true;
                    break;
                }
            }
            for (std::size_t index = 0; index < loops.size(); ++index)
            {
                if (joined[index])
                    continue;
                auto loop = loops[index];
                Point3 loop_normal{};
                for (std::size_t corner = 0; corner < loop.size(); ++corner)
                    loop_normal = add_scaled(
                        loop_normal, 1.,
                        cross_product(difference(p_mesh.m_vertices[loop[corner]], p_mesh.m_vertices[loop.front()]),
                                      difference(p_mesh.m_vertices[loop[(corner + 1) % loop.size()]],
                                                 p_mesh.m_vertices[loop.front()])));
                while (loop.size() > 3)
                {
                    std::size_t best_corner = loop.size();
                    double best_quality = -1.;
                    for (std::size_t corner = 0; corner < loop.size(); ++corner)
                    {
                        const Index previous = loop[(corner + loop.size() - 1) % loop.size()],
                                    current = loop[corner], next = loop[(corner + 1) % loop.size()];
                        if (existing.contains(std::minmax(previous, next)))
                            continue;
                        const Triangle candidate{next, current, previous};
                        const auto face_normal = normal(p_mesh.m_vertices[previous], p_mesh.m_vertices[current],
                                                        p_mesh.m_vertices[next]);
                        if (dot_product(loop_normal, face_normal) < 0)
                            continue;
                        const double quality = triangle_quality(p_mesh.m_vertices, candidate);
                        if (quality > best_quality)
                        {
                            best_corner = corner;
                            best_quality = quality;
                        }
                    }
                    if (best_corner == loop.size())
                        throw NumericalError("Cannot triangulate the symmetry junction boundary");
                    const Index previous = loop[(best_corner + loop.size() - 1) % loop.size()],
                                current = loop[best_corner], next = loop[(best_corner + 1) % loop.size()];
                    p_mesh.m_triangles.push_back({next, current, previous});
                    existing.insert(std::minmax(previous, next));
                    loop.erase(loop.begin() + best_corner);
                }
                p_mesh.m_triangles.push_back({loop[2], loop[1], loop[0]});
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
        return patch;
    }

    SymmetricMesh SurfaceSymmetry::copy_and_stitch(const SymmetryPatch &p_patch,
                                                   std::span<const AffineTransform> p_group) const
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
        for (std::size_t tile = 0; tile < p_group.size(); ++tile)
            for (const auto &[start, end, neighbor] : p_patch.m_boundary_edges)
            {
                if (determinant(p_group[neighbor]) > 0)
                    continue;
                const auto other = transform_index(p_group, compose(p_group[tile], p_group[neighbor]));
                if (static_cast<Index>(tile) > other)
                    continue;
                const Index first = static_cast<Index>(tile * count + start),
                            second = static_cast<Index>(tile * count + end),
                            mirror_first = static_cast<Index>(other * count + start),
                            mirror_second = static_cast<Index>(other * count + end);
                Triangle first_face{first, second, mirror_first}, second_face{second, mirror_second, mirror_first};
                if (determinant(p_group[tile]) < 0)
                {
                    std::swap(first_face[0], first_face[2]);
                    std::swap(second_face[0], second_face[2]);
                }
                mesh.m_triangles.push_back(first_face);
                mesh.m_triangles.push_back(second_face);
            }
        for (std::size_t neighbor = 1; neighbor < p_group.size(); ++neighbor)
        {
            if (determinant(p_group[neighbor]) < 0)
                continue;
            const auto inverse = std::ranges::find_if(p_group,
                                                      [&](const AffineTransform &p_transform) {
                                                          return equivalent_transform(
                                                              compose(p_group[neighbor], p_transform), identity);
                                                      }) -
                                 p_group.begin();
            const auto first_chains = seam_chains(p_patch.m_boundary_edges, static_cast<Index>(neighbor));
            const auto second_chains = seam_chains(p_patch.m_boundary_edges, static_cast<Index>(inverse));
            for (std::size_t tile = 0; tile < p_group.size(); ++tile)
            {
                const auto other = transform_index(p_group, compose(p_group[tile], p_group[neighbor]));
                if (static_cast<Index>(tile) > other)
                    continue;
                std::vector<char> used(second_chains.size());
                for (const auto &first_chain : first_chains)
                {
                    const bool closed = first_chain.front() == first_chain.back();
                    std::vector<Index> first;
                    for (const auto vertex : first_chain)
                        first.push_back(static_cast<Index>(tile * count + vertex));
                    std::vector<Index> best_chain;
                    std::size_t best_index = second_chains.size();
                    double best = std::numeric_limits<double>::infinity();
                    for (std::size_t candidate = 0; candidate < second_chains.size(); ++candidate)
                    {
                        if (used[candidate])
                            continue;
                        auto chain = second_chains[candidate];
                        if ((chain.front() == chain.back()) != closed)
                            continue;
                        std::ranges::reverse(chain);
                        if (closed)
                            chain.pop_back();
                        const auto phases = closed ? chain.size() : 1;
                        for (std::size_t phase = 0; phase < phases; ++phase)
                        {
                            std::vector<Index> second;
                            for (std::size_t vertex = 0; vertex < chain.size(); ++vertex)
                                second.push_back(
                                    static_cast<Index>(other * count + chain[(vertex + phase) % chain.size()]));
                            if (closed)
                                second.push_back(second.front());
                            const double score =
                                length(
                                    difference(mesh.m_vertices[first.front()], mesh.m_vertices[second.front()])) +
                                length(difference(mesh.m_vertices[first.back()], mesh.m_vertices[second.back()]));
                            if (score < best)
                            {
                                best = score;
                                best_index = candidate;
                                best_chain = std::move(second);
                            }
                        }
                    }
                    if (best_index == second_chains.size())
                        throw NumericalError("Periodic boundary chains have incompatible topology");
                    used[best_index] = true;
                    auto strip = stitch_strip(first, best_chain, mesh.m_vertices);
                    for (auto face : strip)
                    {
                        if (determinant(p_group[tile]) < 0)
                            std::swap(face[0], face[2]);
                        mesh.m_triangles.push_back(face);
                    }
                }
                if (std::ranges::count(used, true) != static_cast<std::ptrdiff_t>(second_chains.size()))
                    throw NumericalError("A periodic boundary chain has no partner");
            }
        }
        mesh = close_junctions(std::move(mesh), p_patch, p_group);
        return result;
    }

    SymmetricMesh SurfaceSymmetry::build_group(const SurfaceSnapshot &p_source,
                                               const SymmetryGroup &p_options) const
    {
        if (!std::isfinite(p_options.m_spacing) || p_options.m_spacing <= 0)
            throw std::invalid_argument("Control spacing must be positive");
        const auto group = symmetry_group(p_options.m_generators);
        const auto direction = unit_direction(p_options.m_primary_direction);
        if (!std::ranges::all_of(direction, [](double p_value) { return std::isfinite(p_value); }))
            throw std::invalid_argument("Primary direction must be finite and nonzero");
        Point3 center{};
        for (const auto &transform : group)
            center = add_scaled(center, 1. / group.size(), apply_transform(transform, {}));
        SymmetryPatch patch;
        SymmetricMesh result;
        double margin = seam_clearance_fraction * p_options.m_spacing;
        for (std::size_t trial = 0;; ++trial, margin *= .5)
        {
            patch = extract_patch(p_source, group, center, direction, p_options.m_spacing, margin,
                                  p_options.m_fixed_control_indices);
            try
            {
                result = copy_and_stitch(patch, group);
                break;
            }
            catch (const NumericalError &)
            {
                if (trial == 12)
                    throw;
            }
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
