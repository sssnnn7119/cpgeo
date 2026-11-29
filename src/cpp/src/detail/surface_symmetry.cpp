#include "detail/surface_symmetry.h"
#include "half_edge_mesh.h"
#include "types/numerical_error.h"
#include "types/mesh_cut.h"
#include "utils/triangulation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <set>
#include <tuple>

namespace cpgeo::detail
{
    namespace
    {
        constexpr double turn = 2 * std::numbers::pi;

        Point3 difference(const Point3 &p_first_point, const Point3 &p_second_point)
        {
            return {p_first_point[0] - p_second_point[0], p_first_point[1] - p_second_point[1],
                    p_first_point[2] - p_second_point[2]};
        }

        double dot_product(const Point3 &p_first_point, const Point3 &p_second_point)
        {
            return p_first_point[0] * p_second_point[0] + p_first_point[1] * p_second_point[1] +
                   p_first_point[2] * p_second_point[2];
        }

        double length(const Point3 &p_vector_components)
        {
            return std::sqrt(dot_product(p_vector_components, p_vector_components));
        }

        Point3 normal(const Point3 &p_first_point, const Point3 &p_second_point, const Point3 &p_third_point)
        {
            const auto first_edge_vector = difference(p_second_point, p_first_point),
                       second_edge_vector = difference(p_third_point, p_first_point);
            return {first_edge_vector[1] * second_edge_vector[2] - first_edge_vector[2] * second_edge_vector[1],
                    first_edge_vector[2] * second_edge_vector[0] - first_edge_vector[0] * second_edge_vector[2],
                    first_edge_vector[0] * second_edge_vector[1] -
                        first_edge_vector[1] * second_edge_vector[0]};
        }

        // For a closed input every edge occurs twice, so the face-edge mean equals the unique-edge mean.
        double mean_edge(MeshView p_mesh)
        {
            double sum = 0;
            for (const auto &triangle : p_mesh.m_triangles)
                for (int corner_index = 0; corner_index < 3; ++corner_index)
                    sum += length(difference(p_mesh.m_vertices[triangle[corner_index]],
                                             p_mesh.m_vertices[triangle[(corner_index + 1) % 3]]));
            return sum / (3 * p_mesh.m_triangles.size());
        }

        // Preserve source control order, including when the cut drops the first few vertices.
        MeshCut compact(MeshView p_source, std::span<const Index> p_faces)
        {
            MeshCut cut;
            auto &result = cut.m_mesh;
            auto &local = cut.m_local_indices;
            local.assign(p_source.m_vertices.size(), -1);
            for (auto source_face_index : p_faces)
                for (auto source_vertex : p_source.m_triangles[source_face_index])
                    local[source_vertex] = 0;
            for (std::size_t source_vertex_index = 0; source_vertex_index < local.size(); ++source_vertex_index)
                if (local[source_vertex_index] == 0)
                {
                    local[source_vertex_index] = static_cast<Index>(result.m_vertices.size());
                    result.m_vertices.push_back(p_source.m_vertices[source_vertex_index]);
                    cut.m_source_indices.push_back(static_cast<Index>(source_vertex_index));
                }
            for (auto source_face_index : p_faces)
            {
                const auto triangle = p_source.m_triangles[source_face_index];
                result.m_triangles.push_back({local[triangle[0]], local[triangle[1]], local[triangle[2]]});
            }
            return cut;
        }

        // A cut can momentarily leave sheets touching at a single vertex. Retry a different cut.
        std::vector<std::vector<Index>> cut_loops(const TriangleMesh &p_mesh)
        {
            try
            {
                return HalfEdgeMesh(p_mesh.m_vertices.size(), p_mesh.m_triangles).boundary_loops();
            }
            catch (const std::invalid_argument &)
            {
                return {};
            }
        }

        SymmetricMesh finish_mesh(SymmetricMesh p_result)
        {
            auto &mesh = p_result.m_mesh;
            HalfEdgeMesh topology(mesh.m_vertices.size(), std::move(mesh.m_triangles));
            if (!topology.boundary_loops().empty() ||
                topology.triangles().size() != 2 * mesh.m_vertices.size() - 4)
                throw NumericalError("Symmetry stitching did not produce a closed genus-zero mesh");
            topology = utils::optimize_edge_flips(mesh.m_vertices, std::move(topology), 100);
            mesh.m_triangles.assign(topology.triangles().begin(), topology.triangles().end());
            return p_result;
        }

        Point3 rotate(const Point3 &p_source_point, double p_angle)
        {
            return {p_source_point[0] * std::cos(p_angle) - p_source_point[1] * std::sin(p_angle),
                    p_source_point[0] * std::sin(p_angle) + p_source_point[1] * std::cos(p_angle), p_source_point[2]};
        }

        // The two extreme intersections of source triangles with the physical rotation axis.
        using Pole = std::pair<double, Triangle>;
        std::array<std::optional<Pole>, 2> axis_poles(MeshView p_source)
        {
            std::array<std::optional<Pole>, 2> poles;
            for (const auto &triangle : p_source.m_triangles)
            {
                const auto &source_point = p_source.m_vertices[triangle[0]];
                const auto first_edge_vector = difference(p_source.m_vertices[triangle[1]], source_point),
                           second_edge_vector = difference(p_source.m_vertices[triangle[2]], source_point);
                const double projected_determinant =
                    first_edge_vector[0] * second_edge_vector[1] - first_edge_vector[1] * second_edge_vector[0];
                if (std::abs(projected_determinant) <= 1e-12)
                    continue;
                const double first_weight = (second_edge_vector[0] * source_point[1] -
                                             second_edge_vector[1] * source_point[0]) /
                                            projected_determinant,
                             second_weight = (first_edge_vector[1] * source_point[0] -
                                              first_edge_vector[0] * source_point[1]) /
                                             projected_determinant;
                if (std::min({first_weight, second_weight, 1 - first_weight - second_weight}) < -1e-8 ||
                    std::max({first_weight, second_weight, 1 - first_weight - second_weight}) > 1 + 1e-8)
                    continue;
                const double intersection_height = source_point[2] + first_weight * first_edge_vector[2] +
                                                   second_weight * second_edge_vector[2];
                if (!poles[0] || intersection_height < poles[0]->first)
                    poles[0] = Pole{intersection_height, triangle};
                if (!poles[1] || intersection_height > poles[1]->first)
                    poles[1] = Pole{intersection_height, triangle};
            }
            return poles;
        }

        // Split the sector boundary near the pole triangles, using a virtual anchor if all
        // three pole controls were discarded. The local vertex order follows source indices.
        std::size_t pole_offset(const std::optional<Pole> &p_pole, bool p_north, MeshView p_source,
                                const TriangleMesh &p_mesh, std::span<const Index> p_loop,
                                const std::vector<Index> &p_local, double p_mid_angle, double p_spacing)
        {
            if (!p_pole)
            {
                return std::min_element(
                           p_loop.begin(), p_loop.end(),
                           [&](Index p_first_vertex, Index p_second_vertex) {
                               return p_north ? p_mesh.m_vertices[p_first_vertex][2] > p_mesh.m_vertices[p_second_vertex][2]
                                            : p_mesh.m_vertices[p_first_vertex][2] < p_mesh.m_vertices[p_second_vertex][2];
                           }) -
                       p_loop.begin();
            }
            double radius = std::numeric_limits<double>::infinity(), kept_radius = radius;
            std::optional<Point3> anchor;
            for (auto source_vertex : p_pole->second)
            {
                const auto &pole_candidate = p_source.m_vertices[source_vertex];
                const double candidate_radius = std::hypot(pole_candidate[0], pole_candidate[1]);
                radius = std::min(radius, candidate_radius);
                if (p_local[source_vertex] >= 0 && candidate_radius < kept_radius)
                {
                    kept_radius = candidate_radius;
                    anchor = pole_candidate;
                }
            }
            if (!anchor)
            {
                const double candidate_radius =
                    std::clamp(std::max(1e-9, .55 * radius), .6 * p_spacing, 1.3 * p_spacing);
                anchor = Point3{candidate_radius * std::cos(p_mid_angle), candidate_radius * std::sin(p_mid_angle),
                                p_pole->first};
            }
            const auto anchor_distance = [&](Index p_boundary_vertex) {
                return length(difference(p_mesh.m_vertices[p_boundary_vertex], *anchor));
            };
            return std::min_element(p_loop.begin(), p_loop.end(),
                                    [&](Index p_first_vertex, Index p_second_vertex) {
                                        return anchor_distance(p_first_vertex) < anchor_distance(p_second_vertex);
                                    }) -
                   p_loop.begin();
        }

        // Select an edge-connected sheet touching both radial sides, then maximize its area.
        std::vector<Index> sector_faces(MeshView p_source, const HalfEdgeMesh &p_topology,
                                        std::span<const double> p_vertex_azimuths, double p_sector_angle,
                                        double p_margin)
        {
            std::vector<bool> pending(p_source.m_triangles.size());
            for (std::size_t face_index = 0; face_index < pending.size(); ++face_index)
                pending[face_index] =
                    std::ranges::all_of(p_source.m_triangles[face_index], [&](Index p_vertex_index) {
                        return p_vertex_azimuths[p_vertex_index] > p_margin &&
                               p_vertex_azimuths[p_vertex_index] < p_sector_angle - p_margin;
                    });
            std::pair<bool, double> best{false, -1.};
            std::vector<Index> selected;
            const double band = std::max(3 * p_margin, 5e-8);
            std::vector<Index> visited(p_source.m_vertices.size(), -1);
            for (Index face_index = 0; std::size_t(face_index) < pending.size(); ++face_index)
            {
                if (!pending[face_index])
                    continue;
                std::vector<Index> component{face_index};
                pending[face_index] = false;
                int left = 0, right = 0;
                double area = 0;
                for (std::size_t component_index = 0; component_index < component.size(); ++component_index)
                {
                    const auto face = component[component_index];
                    const auto &triangle = p_source.m_triangles[face];
                    area += length(normal(p_source.m_vertices[triangle[0]], p_source.m_vertices[triangle[1]],
                                          p_source.m_vertices[triangle[2]]));
                    for (int corner_index = 0; corner_index < 3; ++corner_index)
                    {
                        const Index vertex_index = triangle[corner_index];
                        if (visited[vertex_index] != face_index)
                        {
                            visited[vertex_index] = face_index;
                            left += p_vertex_azimuths[vertex_index] <= band;
                            right += p_sector_angle - p_vertex_azimuths[vertex_index] <= band;
                        }
                        const auto adjacent = p_topology.twin(3 * face + corner_index) / 3;
                        if (pending[adjacent])
                        {
                            pending[adjacent] = false;
                            component.push_back(adjacent);
                        }
                    }
                }
                const std::pair key{left >= 2 && right >= 2, area};
                if (key > best)
                {
                    best = key;
                    selected = std::move(component);
                }
            }
            return selected;
        }

        // Recover source faces behind interior cut loops. The main seam bounds the
        // exterior component; flooding from its unused side leaves only enclosed holes.
        std::vector<Index> restore_interior(MeshView p_source, const HalfEdgeMesh &p_topology,
                                            std::span<const Index> p_selected, const std::vector<Index> &p_local,
                                            std::span<const Index> p_seam)
        {
            std::vector<bool> blocked(p_source.m_triangles.size());
            for (auto face_index : p_selected)
                blocked[face_index] = true;
            std::vector<Index> outside;
            for (auto face_index : p_selected)
            {
                const auto &triangle = p_source.m_triangles[face_index];
                for (int corner_index = 0; corner_index < 3; ++corner_index)
                    if (p_local[triangle[corner_index]] == p_seam[0] &&
                        p_local[triangle[(corner_index + 1) % 3]] == p_seam[1])
                        outside.push_back(p_topology.twin(3 * face_index + corner_index) / 3);
            }
            if (outside.size() != 1)
                throw NumericalError("Invalid sector boundary");
            blocked[outside.front()] = true;
            for (std::size_t queue_index = 0; queue_index < outside.size(); ++queue_index)
                for (int corner_index = 0; corner_index < 3; ++corner_index)
                {
                    auto face_index = p_topology.twin(3 * outside[queue_index] + corner_index) / 3;
                    if (!blocked[face_index])
                    {
                        blocked[face_index] = true;
                        outside.push_back(face_index);
                    }
                }
            std::vector<Index> result(p_selected.begin(), p_selected.end());
            for (Index face_index = 0; std::size_t(face_index) < blocked.size(); ++face_index)
                if (!blocked[face_index])
                    result.push_back(face_index);
            return result;
        }
    } // namespace

    MirrorHalf SurfaceSymmetry::extract_mirror_half(MeshView p_source, const SymmetryMirrorOptions &p_options)
    {
        const int axis = 2 - static_cast<int>(p_options.m_plane);
        if (axis < 0 || axis > 2 || !std::isfinite(p_options.m_plane_offset))
            throw std::invalid_argument("Invalid mirror plane");
        const double sign = p_options.m_keep_positive ? 1. : -1.;
        std::vector<double> clearance;
        for (const auto &triangle : p_source.m_triangles)
        {
            const auto distance = [&](Index p_vertex_index) {
                return sign * (p_source.m_vertices[p_vertex_index][axis] - p_options.m_plane_offset);
            };
            clearance.push_back(
                std::min({distance(triangle[0]), distance(triangle[1]), distance(triangle[2])}));
        }
        for (double margin = .1 * mean_edge(p_source);;)
        {
            std::vector<Index> retained;
            double next = 0;
            for (Index face_index = 0; std::size_t(face_index) < clearance.size(); ++face_index)
            {
                if (clearance[face_index] > margin)
                    retained.push_back(face_index);
                else
                    next = std::max(next, clearance[face_index]);
            }
            auto mesh = compact(p_source, retained).m_mesh;
            auto loops = cut_loops(mesh);
            if (loops.size() == 1)
                return {std::move(mesh), std::move(loops.front())};
            if (next <= 0)
                throw std::invalid_argument("Mirror cut requires one simple boundary loop");
            margin = std::min(.5 * margin, std::nextafter(next, 0.));
        }
    }

    SymmetricMesh SurfaceSymmetry::reflect_and_stitch(const MirrorHalf &p_half,
                                                      const SymmetryMirrorOptions &p_options)
    {
        SymmetricMesh result{p_half.m_mesh, {2, {}}};
        const int axis = 2 - static_cast<int>(p_options.m_plane);
        if (p_half.m_mesh.m_vertices.size() > std::numeric_limits<Index>::max() / 2)
            throw std::length_error("Mirror mesh too large");
        const Index half_vertex_count = static_cast<Index>(p_half.m_mesh.m_vertices.size());
        for (Index vertex_index = 0; vertex_index < half_vertex_count; ++vertex_index)
        {
            auto reflected_point = p_half.m_mesh.m_vertices[vertex_index];
            reflected_point[axis] = 2 * p_options.m_plane_offset - reflected_point[axis];
            result.m_mesh.m_vertices.push_back(reflected_point);
            result.m_correspondence.m_control_point_indices.insert(
                result.m_correspondence.m_control_point_indices.end(),
                {vertex_index, vertex_index + half_vertex_count});
        }
        auto &faces = result.m_mesh.m_triangles;
        for (auto triangle : p_half.m_mesh.m_triangles)
            faces.push_back({triangle[2] + half_vertex_count, triangle[1] + half_vertex_count,
                             triangle[0] + half_vertex_count});
        const auto &loop = p_half.m_boundary_loop;
        for (std::size_t boundary_index = 0; boundary_index < loop.size(); ++boundary_index)
        {
            const auto boundary_start = loop[boundary_index],
                       boundary_end = loop[(boundary_index + 1) % loop.size()];
            faces.push_back({boundary_end, boundary_start, boundary_start + half_vertex_count});
            faces.push_back(
                {boundary_end + half_vertex_count, boundary_end, boundary_start + half_vertex_count});
        }
        return finish_mesh(std::move(result));
    }

    SymmetricMesh SurfaceSymmetry::mirror(const SurfaceSnapshot &p_source,
                                          const SymmetryMirrorOptions &p_options) const
    {
        const auto &mesh = p_source.m_control_mesh;
        return reflect_and_stitch(extract_mirror_half({mesh.m_vertices, mesh.m_triangles}, p_options), p_options);
    }

    RotationSector SurfaceSymmetry::extract_rotation_sector(MeshView p_source,
                                                            const SymmetryRotationalOptions &p_options)
    {
        if (p_options.m_periods < 2 || p_options.m_periods > std::size_t(std::numeric_limits<Index>::max()) / 3)
            throw std::invalid_argument("Invalid rotation period count for the source mesh");
        const double sector_angle = turn / p_options.m_periods;
        const auto poles = axis_poles(p_source);
        const HalfEdgeMesh topology(p_source.m_vertices.size(),
                                    {p_source.m_triangles.begin(), p_source.m_triangles.end()});
        std::vector<double> azimuth;
        double radius = 0;
        std::size_t count = 0;
        for (const auto &source_vertex : p_source.m_vertices)
        {
            azimuth.push_back(std::atan2(source_vertex[1], source_vertex[0]));
            const double radial_distance = std::hypot(source_vertex[0], source_vertex[1]);
            if (radial_distance > 1e-8)
            {
                radius += radial_distance;
                ++count;
            }
        }
        const double source_spacing = mean_edge(p_source);
        const double margin =
            std::max(1e-6, std::min(.24 * sector_angle,
                                    std::max(1e-8, .2 * source_spacing / (count ? radius / count : 1.))));
        const std::size_t phases = std::max<std::size_t>(8, p_options.m_periods);
        std::tuple<std::size_t, std::size_t, double> best;
        std::optional<RotationSector> result;
        for (std::size_t phase_id = 0; phase_id < phases; ++phase_id)
        {
            const double phase = sector_angle * phase_id / phases;
            std::vector<double> vertex_azimuths;
            for (auto azimuth_angle : azimuth)
            {
                azimuth_angle -= phase;
                vertex_azimuths.push_back(azimuth_angle < 0 ? azimuth_angle + turn : azimuth_angle);
            }
            double angular_margin = margin;
            for (int trial = 0; trial < 18; ++trial, angular_margin *= .5)
            {
                auto selected = sector_faces(p_source, topology, vertex_azimuths, sector_angle, angular_margin);
                if (selected.empty())
                    continue;
                auto cut = compact(p_source, selected);
                auto &mesh = cut.m_mesh;
                auto loops = cut_loops(mesh);
                if (loops.empty())
                    continue;
                const auto &local = cut.m_local_indices;
                const auto &source_indices = cut.m_source_indices;
                const auto seam_score = [&](const auto &p_loop) {
                    int left_count = 0, right_count = 0;
                    for (auto boundary_vertex : p_loop)
                    {
                        left_count += vertex_azimuths[source_indices[boundary_vertex]] <=
                                      std::max(3 * angular_margin, 5e-8);
                        right_count += sector_angle - vertex_azimuths[source_indices[boundary_vertex]] <=
                                       std::max(3 * angular_margin, 5e-8);
                    }
                    return std::tuple{std::min(left_count, right_count), left_count + right_count, p_loop.size()};
                };
                const auto &loop = *std::max_element(
                    loops.begin(), loops.end(), [&](const auto &p_first_loop, const auto &p_second_loop) {
                        return seam_score(p_first_loop) < seam_score(p_second_loop);
                    });
                const double spacing = mean_edge({mesh.m_vertices, mesh.m_triangles});
                const auto south =
                    pole_offset(poles[0], false, p_source, mesh, loop, local, phase + sector_angle / 2, spacing);
                const auto north =
                    pole_offset(poles[1], true, p_source, mesh, loop, local, phase + sector_angle / 2, spacing);
                if (south == north)
                    continue;
                const auto path = [&](bool p_forward) {
                    std::vector<Index> chain;
                    for (auto boundary_index = south;;
                         boundary_index = (boundary_index + (p_forward ? 1 : loop.size() - 1)) % loop.size())
                    {
                        chain.push_back(loop[boundary_index]);
                        if (boundary_index == north)
                            return chain;
                    }
                };
                auto left = path(true), right = path(false);
                const auto mean_angle = [&](const auto &p_chain) {
                    double total = 0;
                    for (auto boundary_vertex : p_chain)
                        total += vertex_azimuths[source_indices[boundary_vertex]];
                    return total / p_chain.size();
                };
                if (mean_angle(left) > mean_angle(right))
                    std::swap(left, right);
                if (loops.size() > 1)
                {
                    selected = restore_interior(p_source, topology, selected, local, loop);
                    auto restored = compact(p_source, selected);
                    if (cut_loops(restored.m_mesh).size() != 1)
                        continue;
                    for (auto &boundary_vertex : left)
                        boundary_vertex = restored.m_local_indices[source_indices[boundary_vertex]];
                    for (auto &boundary_vertex : right)
                        boundary_vertex = restored.m_local_indices[source_indices[boundary_vertex]];
                    mesh = std::move(restored.m_mesh);
                }
                double area = 0;
                for (auto triangle : mesh.m_triangles)
                    area += length(normal(mesh.m_vertices[triangle[0]], mesh.m_vertices[triangle[1]],
                                          mesh.m_vertices[triangle[2]]));
                const auto key = std::tuple{
                    loops.size() - 1,
                    std::max(left.size(), right.size()) - std::min(left.size(), right.size()), -area};
                if (!result || key < best)
                {
                    best = key;
                    result =
                        RotationSector{std::move(mesh), std::move(left), std::move(right), source_spacing};
                }
                break;
            }
        }
        if (!result)
            throw NumericalError("Cannot extract an open rotation sector from complete source triangles");
        return std::move(*result);
    }

    namespace
    {
        // Choose a path across the two boundary chains. Each step adds one triangle.
        // Maximize the worst triangle angle subject to the old 60-degree dihedral limit.
        std::vector<Triangle> zipper(std::span<const Index> p_right, std::span<const Index> p_left,
                                     std::span<const Point3> p_points)
        {
            const auto right_count = p_right.size(), left_count = p_left.size();
            if (right_count > std::numeric_limits<std::size_t>::max() / left_count)
                throw std::length_error("Seam too large");
            std::vector<std::array<double, 2>> score(right_count * left_count, {-1., -1.});
            std::vector<std::array<int, 2>> previous(right_count * left_count);
            const auto strip_triangle = [&](std::size_t p_right_index, std::size_t p_left_index,
                                            int p_step) -> Triangle {
                return p_step == 0 ? Triangle{p_right[p_right_index - 1], p_right[p_right_index], p_left[p_left_index]}
                                 : Triangle{p_right[p_right_index], p_left[p_left_index], p_left[p_left_index - 1]};
            };
            const auto face_normal = [&](Triangle p_triangle) {
                return normal(p_points[p_triangle[0]], p_points[p_triangle[1]], p_points[p_triangle[2]]);
            };
            for (std::size_t right_index = 0; right_index < right_count; ++right_index)
                for (std::size_t left_index = 0; left_index < left_count; ++left_index)
                {
                    for (int step = 0; step < 2; ++step)
                    {
                        if ((step == 0 && !right_index) || (step == 1 && !left_index))
                            continue;
                        const auto previous_right_index = right_index - (step == 0),
                                   previous_left_index = left_index - (step == 1);
                        const auto triangle = strip_triangle(right_index, left_index, step);
                        const auto norm = face_normal(triangle);
                        const double area = length(norm);
                        if (area == 0)
                            continue;
                        // The smallest angle is opposite the shortest edge.
                        std::array<double, 3> sides;
                        for (int corner_index = 0; corner_index < 3; ++corner_index)
                            sides[corner_index] = length(difference(p_points[triangle[corner_index]],
                                                                    p_points[triangle[(corner_index + 1) % 3]]));
                        std::sort(sides.begin(), sides.end());
                        const double quality = std::atan2(
                            2 * area, sides[1] * sides[1] + sides[2] * sides[2] - sides[0] * sides[0]);
                        if (!previous_right_index && !previous_left_index)
                        {
                            score[right_index * left_count + left_index][step] = quality;
                            continue;
                        }
                        for (int last = 0; last < 2; ++last)
                        {
                            const double candidate = std::min(
                                quality, score[previous_right_index * left_count + previous_left_index][last]);
                            if (candidate <= score[right_index * left_count + left_index][step])
                                continue;
                            const auto prior =
                                face_normal(strip_triangle(previous_right_index, previous_left_index, last));
                            if (dot_product(norm, prior) < .5 * area * length(prior))
                                continue;
                            score[right_index * left_count + left_index][step] = candidate;
                            previous[right_index * left_count + left_index][step] = last;
                        }
                    }
                }
            std::vector<Triangle> faces;
            if (std::max(score.back()[0], score.back()[1]) >= 0)
            {
                int step = score.back()[0] >= score.back()[1] ? 0 : 1;
                for (std::size_t right_index = right_count - 1, left_index = left_count - 1;
                     right_index || left_index;)
                {
                    faces.push_back(strip_triangle(right_index, left_index, step));
                    const auto last = previous[right_index * left_count + left_index][step];
                    if (step == 0)
                        --right_index;
                    else
                        --left_index;
                    step = last;
                }
                std::reverse(faces.begin(), faces.end());
            }
            else
            {
                // Same fallback as the original zipper: advance along the shorter diagonal.
                for (std::size_t right_index = 0, left_index = 0;
                     right_index + 1 < right_count || left_index + 1 < left_count;)
                {
                    if (left_index + 1 == left_count ||
                        (right_index + 1 < right_count &&
                         length(difference(p_points[p_right[right_index + 1]], p_points[p_left[left_index]])) <=
                             length(difference(p_points[p_right[right_index]], p_points[p_left[left_index + 1]]))))
                    {
                        ++right_index;
                        faces.push_back(strip_triangle(right_index, left_index, 0));
                    }
                    else
                    {
                        ++left_index;
                        faces.push_back(strip_triangle(right_index, left_index, 1));
                    }
                }
            }
            return faces;
        }

        // Cap in reverse boundary winding, using existing vertices. Skip diagonals
        // already in the mesh so that capping a nonconvex ring stays manifold.
        SymmetricMesh seal_poles(SymmetricMesh p_result, double p_spacing)
        {
            auto &mesh = p_result.m_mesh;
            const auto periods = p_result.m_correspondence.m_column_count;
            auto loops = HalfEdgeMesh(mesh.m_vertices.size(), mesh.m_triangles).boundary_loops();
            if (loops.empty())
                return p_result;
            std::vector<bool> remove(mesh.m_vertices.size());
            for (const auto &loop : loops)
            {
                double perimeter = 0;
                for (std::size_t boundary_index = 0; boundary_index < loop.size(); ++boundary_index)
                    perimeter += length(difference(mesh.m_vertices[loop[boundary_index]],
                                                   mesh.m_vertices[loop[(boundary_index + 1) % loop.size()]]));
                if (loop.size() <= periods && perimeter < .3 * periods * p_spacing)
                    for (auto vertex_index : loop)
                        remove[vertex_index] = true;
            }
            if (std::ranges::find(remove, true) != remove.end())
            {
                std::vector<Index> retained;
                for (Index face_index = 0; std::size_t(face_index) < mesh.m_triangles.size(); ++face_index)
                    if (std::ranges::none_of(mesh.m_triangles[face_index], [&](Index p_vertex_index) {
                            return remove[p_vertex_index];
                        }))
                        retained.push_back(face_index);
                if (!retained.empty())
                {
                    auto remaining = compact({mesh.m_vertices, mesh.m_triangles}, retained);
                    const auto &remap = remaining.m_local_indices;
                    auto &groups = p_result.m_correspondence.m_control_point_indices;
                    std::vector<Index> kept;
                    for (std::size_t group_offset = 0; group_offset < groups.size(); group_offset += periods)
                    {
                        for (const auto vertex_index : std::span(groups).subspan(group_offset, periods))
                        {
                            if ((remap[vertex_index] >= 0) != (remap[groups[group_offset]] >= 0))
                                throw NumericalError("Partial polar orbit");
                            if (remap[vertex_index] >= 0)
                                kept.push_back(remap[vertex_index]);
                        }
                    }
                    groups = std::move(kept);
                    mesh = std::move(remaining.m_mesh);
                    loops = HalfEdgeMesh(mesh.m_vertices.size(), mesh.m_triangles).boundary_loops();
                }
            }
            std::set<std::pair<Index, Index>> edges;
            for (const auto &triangle : mesh.m_triangles)
                for (int corner_index = 0; corner_index < 3; ++corner_index)
                    edges.insert(std::minmax(triangle[corner_index], triangle[(corner_index + 1) % 3]));
            for (auto &loop : loops)
            {
                while (loop.size() > 3)
                {
                    const auto boundary_count = loop.size();
                    std::size_t boundary_index = 0;
                    for (; boundary_index < boundary_count; ++boundary_index)
                    {
                        const auto previous_vertex =
                                       loop[(boundary_index + boundary_count - 1) % boundary_count],
                                   ear_vertex = loop[boundary_index],
                                   next_vertex = loop[(boundary_index + 1) % boundary_count];
                        if (!edges.insert(std::minmax(previous_vertex, next_vertex)).second)
                            continue;
                        mesh.m_triangles.push_back({next_vertex, ear_vertex, previous_vertex});
                        loop.erase(loop.begin() + boundary_index);
                        break;
                    }
                    if (boundary_index == boundary_count)
                        throw NumericalError("Cannot close polar boundary");
                }
                mesh.m_triangles.push_back({loop[2], loop[1], loop[0]});
            }
            return p_result;
        }
    } // namespace

    SymmetricMesh SurfaceSymmetry::rotate_and_stitch(const RotationSector &p_sector,
                                                     const SymmetryRotationalOptions &p_options)
    {
        const auto count = p_options.m_periods, sector_vertex_count = p_sector.m_mesh.m_vertices.size();
        if (sector_vertex_count > std::numeric_limits<Index>::max() / count)
            throw std::length_error("Rotation mesh too large");
        SymmetricMesh result{{}, {count, {}}};
        auto &mesh = result.m_mesh;
        for (std::size_t period_index = 0; period_index < count; ++period_index)
        {
            const auto offset = static_cast<Index>(period_index * sector_vertex_count);
            for (const auto &sector_point : p_sector.m_mesh.m_vertices)
                mesh.m_vertices.push_back(rotate(sector_point, turn * period_index / count));
            for (const auto &triangle : p_sector.m_mesh.m_triangles)
                mesh.m_triangles.push_back({offset + triangle[0], offset + triangle[1], offset + triangle[2]});
        }
        for (std::size_t vertex_index = 0; vertex_index < sector_vertex_count; ++vertex_index)
            for (std::size_t period_index = 0; period_index < count; ++period_index)
                result.m_correspondence.m_control_point_indices.push_back(
                    static_cast<Index>(period_index * sector_vertex_count + vertex_index));
        auto left = p_sector.m_left_seam;
        for (auto &vertex_index : left)
            vertex_index += static_cast<Index>(sector_vertex_count);
        auto strip = zipper(p_sector.m_right_seam, left, mesh.m_vertices);
        const HalfEdgeMesh topology(sector_vertex_count, p_sector.m_mesh.m_triangles);
        const auto seam_start = p_sector.m_right_seam[0], seam_next = p_sector.m_right_seam[1];
        const bool reverse = topology.origin(topology.next(topology.outgoing(seam_start))) == seam_next;
        for (std::size_t period_index = 0; period_index < count; ++period_index)
            for (auto triangle : strip)
            {
                for (auto &vertex_index : triangle)
                    vertex_index = static_cast<Index>((vertex_index + period_index * sector_vertex_count) %
                                                      (count * sector_vertex_count));
                if (reverse)
                    std::swap(triangle[0], triangle[1]);
                mesh.m_triangles.push_back(triangle);
            }
        return finish_mesh(seal_poles(std::move(result), p_sector.m_mean_edge_length));
    }

    SymmetricMesh SurfaceSymmetry::rotational(const SurfaceSnapshot &p_source,
                                              const SymmetryRotationalOptions &p_options) const
    {
        const auto &mesh = p_source.m_control_mesh;
        return rotate_and_stitch(extract_rotation_sector({mesh.m_vertices, mesh.m_triangles}, p_options), p_options);
    }
} // namespace cpgeo::detail
