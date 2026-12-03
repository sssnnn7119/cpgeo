#include "detail/surface_builder.h"
#include "utils/conjugate_gradient.h"
#include "utils/parallel_rows.h"
#include "utils/sphere_frame.h"
#include "types/numerical_error.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <future>
#include <numeric>
#include <queue>
#include <unordered_map>

namespace cpgeo::detail
{
    namespace
    {
        /// Visits all neighbors in a closed vertex fan in half-edge order.
        /// @param[in] p_topology Closed manifold mesh.
        /// @param[in] p_vertex Fan center.
        /// @param[in] p_visit Callback receiving the neighboring control index.
        template <class Visitor>
        void for_neighbors(const HalfEdgeMesh &p_topology, const Index p_vertex, const Visitor &p_visit)
        {
            const auto start = p_topology.outgoing(p_vertex);
            auto edge = start;
            do
            {
                p_visit(p_topology.origin(p_topology.next(edge)));
                edge = p_topology.next(p_topology.twin(edge));
            } while (edge != start);
        }

        /// Returns graph distances from a seed, with -1 for unreachable vertices.
        /// @param[in] p_topology Closed mesh with used vertices.
        /// @param[in] p_seed Source vertex.
        /// @return One hop count per mesh vertex.
        std::vector<Index> graph_distances(const HalfEdgeMesh &p_topology, const Index p_seed)
        {
            std::vector<Index> distances(p_topology.vertex_count(), -1), queue{p_seed};
            distances[p_seed] = 0;
            for (std::size_t queue_index = 0; queue_index < queue.size(); ++queue_index)
            {
                const Index vertex_index = queue[queue_index];
                for_neighbors(p_topology, vertex_index, [&](const Index p_neighbor_index) {
                    if (distances[p_neighbor_index] < 0)
                    {
                        distances[p_neighbor_index] = distances[vertex_index] + 1;
                        queue.push_back(p_neighbor_index);
                    }
                });
            }
            return distances;
        }

        /// Selects the original circle origin and direction for a half-edge boundary.
        /// @param[in] p_disk Oriented disk with faces in original control-mesh order.
        /// @param[in] p_loop Ordered half-edge boundary.
        /// @return The same loop phased to the legacy chart on this standard-library implementation.
        std::vector<Index> chart_boundary(const HalfEdgeMesh &p_disk, std::vector<Index> p_loop)
        {
            // The phase changes the subsequent overlapping-chart solves. Match the
            // legacy edge-key visitation solely to select its two chart anchors.
            std::unordered_map<std::uint64_t, Index> edges;
            for (Index half_edge_index = 0; std::size_t(half_edge_index) < 3 * p_disk.triangles().size();
                 ++half_edge_index)
            {
                const Index edge_start = p_disk.origin(half_edge_index),
                            edge_end = p_disk.origin(p_disk.next(half_edge_index));
                const auto key = (std::uint64_t(std::min(edge_start, edge_end)) << 32) |
                                 std::uint32_t(std::max(edge_start, edge_end));
                edges.emplace(key, half_edge_index);
            }
            std::unordered_map<Index, Index> first_neighbor;
            for (const auto &[key, edge] : edges)
            {
                if (p_disk.twin(edge) != HalfEdgeMesh::m_invalid)
                    continue;
                const auto edge_start = Index(key >> 32), edge_end = Index(std::uint32_t(key));
                first_neighbor.emplace(edge_start, edge_end);
                first_neighbor.emplace(edge_end, edge_start);
            }
            const auto [start, next] = *first_neighbor.begin();
            std::rotate(p_loop.begin(), std::find(p_loop.begin(), p_loop.end(), start), p_loop.end());
            if (p_loop[1] != next)
                std::reverse(p_loop.begin() + 1, p_loop.end());
            return p_loop;
        }

        /// Returns evenly spaced circle coordinates for the ordered boundary.
        /// @param[in] p_boundary_index Boundary position.
        /// @param[in] p_count Boundary size.
        /// @param[in] p_radius Circle radius in chart coordinates.
        /// @return Boundary vertex in the chart plane.
        Point2 circle_point(const std::size_t p_boundary_index, const std::size_t p_count, const double p_radius)
        {
            const double angle = 2 * std::numbers::pi * (double(p_boundary_index) / p_count);
            return {p_radius * std::cos(angle), p_radius * std::sin(angle)};
        }

        /// Reflects a solved chart to the stereographic winding used by the legacy charts.
        /// @param[in] p_chart_coordinates Owned chart coordinates.
        /// @param[in] p_orientation_triangle First oriented face of the original mesh.
        /// @return The oriented chart coordinates.
        std::vector<Point2> orient_chart(std::vector<Point2> p_chart_coordinates,
                                         const Triangle &p_orientation_triangle)
        {
            const auto &first_corner = p_chart_coordinates[p_orientation_triangle[0]],
                       &second_corner = p_chart_coordinates[p_orientation_triangle[1]],
                       &third_corner = p_chart_coordinates[p_orientation_triangle[2]];
            if ((second_corner[0] - first_corner[0]) * (third_corner[1] - first_corner[1]) >
                (second_corner[1] - first_corner[1]) * (third_corner[0] - first_corner[0]))
                for (auto &chart_point : p_chart_coordinates)
                    chart_point[0] = -chart_point[0];
            return p_chart_coordinates;
        }

        /// Measures mean inverse-squared triangle quality on the reference sphere.
        /// @param[in] p_nodes Unit-sphere reference nodes.
        /// @param[in] p_triangles Original control connectivity.
        /// @return Mean normalized shape distortion, equal to one for equilateral faces.
        double reference_shape_energy(std::span<const Point3> p_nodes, std::span<const Triangle> p_triangles)
        {
            double energy = 0.;
            for (const auto &triangle : p_triangles)
            {
                Point3 first{}, second{}, third{};
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    first[axis] = p_nodes[triangle[1]][axis] - p_nodes[triangle[0]][axis];
                    second[axis] = p_nodes[triangle[2]][axis] - p_nodes[triangle[0]][axis];
                    third[axis] = p_nodes[triangle[2]][axis] - p_nodes[triangle[1]][axis];
                }
                const Point3 normal{first[1] * second[2] - first[2] * second[1],
                                    first[2] * second[0] - first[0] * second[2],
                                    first[0] * second[1] - first[1] * second[0]};
                const double squared_edges = std::inner_product(first.begin(), first.end(), first.begin(), 0.) +
                                             std::inner_product(second.begin(), second.end(), second.begin(), 0.) +
                                             std::inner_product(third.begin(), third.end(), third.begin(), 0.);
                const double squared_area = std::inner_product(normal.begin(), normal.end(), normal.begin(), 0.);
                energy += squared_edges * squared_edges / (12. * squared_area);
            }
            return energy / static_cast<double>(p_triangles.size());
        }

    } // namespace

    std::optional<SurfaceBuilder::DiskCut> SurfaceBuilder::split_into_disks(const HalfEdgeMesh &p_topology, const Index p_seed)
    {
        const auto vertex_count = p_topology.vertex_count();
        const auto distances = graph_distances(p_topology, p_seed);
        const Index maximum = *std::max_element(distances.begin(), distances.end());
        std::vector<std::size_t> levels(static_cast<std::size_t>(maximum) + 2);
        for (const auto distance : distances)
            ++levels[static_cast<std::size_t>(distance) + 1];
        std::partial_sum(levels.begin(), levels.end(), levels.begin());
        std::vector<Index> thresholds;
        for (Index threshold = 2; threshold <= maximum; ++threshold)
            if (levels[threshold] >= 4 && vertex_count - levels[threshold] >= 4)
                thresholds.push_back(threshold);
        std::stable_sort(thresholds.begin(), thresholds.end(), [&](const Index p_first, const Index p_second) {
            const auto imbalance = [&](const Index p_threshold) {
                return std::abs(static_cast<std::ptrdiff_t>(2 * levels[p_threshold]) -
                                static_cast<std::ptrdiff_t>(vertex_count));
            };
            return imbalance(p_first) < imbalance(p_second);
        });
        for (const Index distance_threshold : thresholds)
        {
            DiskCut cut;
            for (const auto graph_distance : distances)
                cut.m_inside.push_back(graph_distance < distance_threshold);
            std::vector<Triangle> patch;
            for (const auto &face : p_topology.triangles())
                if (cut.m_inside[face[0]] && cut.m_inside[face[1]] && cut.m_inside[face[2]])
                    patch.push_back(face);
            try
            {
                const HalfEdgeMesh disk(vertex_count, std::move(patch));
                auto loops = disk.boundary_loops();
                if (loops.size() != 1)
                    continue;
                cut.m_boundary = chart_boundary(disk, std::move(loops.front()));
                for (std::size_t vertex = 0; vertex < vertex_count; ++vertex)
                    cut.m_inside[vertex] = disk.outgoing(static_cast<Index>(vertex)) != HalfEdgeMesh::m_invalid;
            }
            catch (const std::invalid_argument &)
            {
                continue; // This distance level can pinch a disk at a vertex.
            }
            std::vector<std::uint8_t> boundary(vertex_count);
            for (const auto vertex : cut.m_boundary)
                boundary[vertex] = true;
            // An equatorial face with three boundary corners has zero spherical area.
            if (std::ranges::any_of(p_topology.triangles(), [&](const Triangle &p_triangle) {
                    return boundary[p_triangle[0]] && boundary[p_triangle[1]] && boundary[p_triangle[2]];
                }))
                continue;
            if (2 * std::count(cut.m_inside.begin(), cut.m_inside.end(), 1) <
                static_cast<std::ptrdiff_t>(vertex_count))
                for (auto &inside : cut.m_inside)
                    inside = !inside;
            for (const auto vertex : cut.m_boundary)
                cut.m_inside[vertex] = true;
            return cut;
        }
        return {};
    }

    std::vector<Point2> SurfaceBuilder::solve_harmonic_chart(const HalfEdgeMesh &p_topology,
                                                             const std::span<const std::uint8_t> p_free_vertices,
                                                             std::vector<Point2> p_chart_coordinates)
    {
        std::vector<Index> row_index(p_chart_coordinates.size(), -1), vertices, columns;
        for (std::size_t vertex_index = 0; vertex_index < p_chart_coordinates.size(); ++vertex_index)
            if (p_free_vertices[vertex_index])
            {
                row_index[vertex_index] = static_cast<Index>(vertices.size());
                vertices.push_back(static_cast<Index>(vertex_index));
            }
        std::vector<std::size_t> offsets{0};
        std::vector<double> values;
        std::array<std::vector<double>, 2> right_hand_sides;
        for (const Index vertex_index : vertices)
        {
            const auto diagonal = values.size();
            columns.push_back(row_index[vertex_index]);
            values.push_back(0);
            Point2 boundary{};
            for_neighbors(p_topology, vertex_index, [&](const Index p_neighbor_index) {
                ++values[diagonal];
                if (p_free_vertices[p_neighbor_index])
                {
                    columns.push_back(row_index[p_neighbor_index]);
                    values.push_back(-1);
                }
                else
                {
                    for (int coordinate_axis = 0; coordinate_axis < 2; ++coordinate_axis)
                        boundary[coordinate_axis] += p_chart_coordinates[p_neighbor_index][coordinate_axis];
                }
            });
            offsets.push_back(values.size());
            for (int coordinate_axis = 0; coordinate_axis < 2; ++coordinate_axis)
                right_hand_sides[coordinate_axis].push_back(boundary[coordinate_axis]);
        }
        const auto solve = [&](const int p_axis) {
            const auto &axis_right_hand_side = right_hand_sides[p_axis];
            const double norm = std::sqrt(std::inner_product(
                axis_right_hand_side.begin(), axis_right_hand_side.end(), axis_right_hand_side.begin(), 0.));
            const CgOptions options{std::max<std::size_t>(100, 2 * axis_right_hand_side.size()),
                                    1e-14 * std::max(norm, 1.), 0};
            auto result = utils::conjugate_gradient({offsets, columns, values}, axis_right_hand_side, options);
            if (result.m_stop != CgStop::converged)
                throw NumericalError("Harmonic chart solve failed");
            return std::move(result.m_solution);
        };
        // Both right-hand sides use the same immutable Laplacian and boundary data.
        const auto launch =
            vertices.size() >= 512 && thread_budget() > 1 ? std::launch::async : std::launch::deferred;
        auto v_solution_future = std::async(launch, solve, 1);
        const auto u_solution = solve(0);
        const auto v_solution = v_solution_future.get();
        for (std::size_t solution_index = 0; solution_index < vertices.size(); ++solution_index)
            p_chart_coordinates[vertices[solution_index]] = {u_solution[solution_index],
                                                             v_solution[solution_index]};
        return p_chart_coordinates;
    }

    std::vector<Point3> SurfaceBuilder::embed_overlapping_charts(const DiskCut &p_cut,
                                                                 const HalfEdgeMesh &p_topology)
    {
        const auto count = p_topology.vertex_count();
        std::vector<std::uint8_t> boundary(count), south_free = p_cut.m_inside, north_free(count);
        std::vector<Point2> equator(count);
        for (std::size_t index = 0; index < p_cut.m_boundary.size(); ++index)
        {
            const auto vertex = p_cut.m_boundary[index];
            boundary[vertex] = true;
            equator[vertex] = circle_point(index, p_cut.m_boundary.size(), 2.);
        }
        for (std::size_t vertex = 0; vertex < count; ++vertex)
        {
            south_free[vertex] = p_cut.m_inside[vertex] && !boundary[vertex];
            north_free[vertex] = !p_cut.m_inside[vertex] && !boundary[vertex];
        }
        if (std::ranges::none_of(south_free, [](const auto p_free) { return p_free != 0; }) ||
            std::ranges::none_of(north_free, [](const auto p_free) { return p_free != 0; }))
            return {};
        const auto south = solve_harmonic_chart(p_topology, south_free, equator);
        const auto north = solve_harmonic_chart(p_topology, north_free, equator);
        std::vector<Point3> nodes(count);
        for (std::size_t vertex = 0; vertex < count; ++vertex)
        {
            if (boundary[vertex])
                nodes[vertex] = {equator[vertex][0] / 2., equator[vertex][1] / 2., 0.};
            else if (south_free[vertex])
                nodes[vertex] = utils::lift_from_chart(south[vertex], {});
            else
            {
                nodes[vertex] = utils::lift_from_chart(north[vertex], {});
                nodes[vertex][2] = -nodes[vertex][2];
            }
        }
        if (auto oriented = orient_reference_mesh(std::move(nodes), p_topology))
            return relax_hemisphere_charts(std::move(*oriented), p_topology);
        return {};
    }

    std::vector<Point3> SurfaceBuilder::relax_hemisphere_charts(std::vector<Point3> p_nodes,
                                                                const HalfEdgeMesh &p_topology)
    {
        const auto count = p_nodes.size();
        auto best_nodes = p_nodes;
        double previous_energy = reference_shape_energy(p_nodes, p_topology.triangles());
        double best_energy = previous_energy;
        for (std::size_t sweep = 0; sweep < 16; ++sweep)
        {
            const auto previous = p_nodes;
            for (const double pole_sign : {1., -1.})
            {
                std::vector<std::uint8_t> free(count), required(count);
                for (std::size_t vertex = 0; vertex < count; ++vertex)
                {
                    free[vertex] = pole_sign * p_nodes[vertex][2] < .7;
                    if (free[vertex])
                    {
                        required[vertex] = true;
                        for_neighbors(p_topology, static_cast<Index>(vertex),
                                      [&](const Index p_neighbor) { required[p_neighbor] = true; });
                    }
                }
                if (std::count(free.begin(), free.end(), 0) < 3)
                    continue;
                Point3 pole{0., 0., pole_sign};
                bool pole_required = false;
                for (std::size_t vertex = 0; vertex < count; ++vertex)
                    pole_required = pole_required || (required[vertex] && p_nodes[vertex] == pole);
                if (pole_required)
                {
                    const double norm = std::sqrt(1. + .1 * .1 + .07 * .07);
                    pole = {.1 * pole_sign / norm, .07 * pole_sign / norm, pole_sign / norm};
                }
                const double tangent_length = std::hypot(pole[2], pole[0]);
                const Point3 tangent{pole[2] / tangent_length, 0., -pole[0] / tangent_length};
                const Point3 bitangent{pole[1] * tangent[2], pole[2] * tangent[0] - pole[0] * tangent[2],
                                       -pole[1] * tangent[0]};
                const SphereFrame frame{tangent, bitangent, pole};
                std::vector<Point2> coordinates(count);
                for (std::size_t vertex = 0; vertex < count; ++vertex)
                    if (required[vertex])
                        coordinates[vertex] = utils::project_to_chart(p_nodes[vertex], frame);
                const auto solved = solve_harmonic_chart(p_topology, free, coordinates);
                for (double step = 1.; step >= 1. / 1024.; step *= .5)
                {
                    auto candidate = p_nodes;
                    for (std::size_t vertex = 0; vertex < count; ++vertex)
                        if (free[vertex])
                        {
                            Point2 point{};
                            for (std::size_t axis = 0; axis < 2; ++axis)
                                point[axis] = coordinates[vertex][axis] +
                                              step * (solved[vertex][axis] - coordinates[vertex][axis]);
                            candidate[vertex] = utils::lift_from_chart(point, frame);
                        }
                    if (auto oriented = orient_reference_mesh(std::move(candidate), p_topology))
                    {
                        p_nodes = std::move(*oriented);
                        break;
                    }
                }
            }
            double movement = 0.;
            for (std::size_t vertex = 0; vertex < count; ++vertex)
                for (std::size_t axis = 0; axis < 3; ++axis)
                    movement = std::max(movement, std::abs(previous[vertex][axis] - p_nodes[vertex][axis]));
            const double energy = reference_shape_energy(p_nodes, p_topology.triangles());
            if (energy < best_energy)
            {
                best_energy = energy;
                best_nodes = p_nodes;
            }
            // Shape convergence avoids drifting a settled harmonic map around the sphere.
            if (movement < 1e-8 || std::abs(energy - previous_energy) <= 1e-4 * std::max(1., previous_energy))
                break;
            previous_energy = energy;
        }
        return best_nodes;
    }

    std::vector<Point3> SurfaceBuilder::embed_polar_disk(const HalfEdgeMesh &p_topology)
    {
        const auto pole = p_topology.triangles().front()[0];
        std::vector<Triangle> faces;
        for (const auto &triangle_vertices : p_topology.triangles())
            if (std::find(triangle_vertices.begin(), triangle_vertices.end(), pole) != triangle_vertices.end())
                faces.push_back(triangle_vertices);
        const HalfEdgeMesh fan(p_topology.vertex_count(), std::move(faces));
        const auto loop = chart_boundary(fan, fan.boundary_loops().front());
        std::vector<std::uint8_t> free(p_topology.vertex_count(), 1);
        std::vector<Point2> chart_coordinates(free.size());
        free[pole] = 0;
        for (std::size_t vertex_index = 0; vertex_index < loop.size(); ++vertex_index)
        {
            free[loop[vertex_index]] = 0;
            chart_coordinates[loop[vertex_index]] = circle_point(vertex_index, loop.size(), 1.);
        }
        chart_coordinates = orient_chart(solve_harmonic_chart(p_topology, free, std::move(chart_coordinates)),
                                         p_topology.triangles().front());
        std::vector<Point3> knots;
        knots.reserve(chart_coordinates.size());
        for (const auto &[u_coordinate, v_coordinate] : chart_coordinates)
        {
            const double norm = std::hypot(u_coordinate, v_coordinate, 1.);
            // Keep every control node away from the stereographic chart singularity at +Z.
            knots.push_back({-1 / norm, v_coordinate / norm, -u_coordinate / norm});
        }
        knots[pole] = {1, 0, 0};
        return knots;
    }

    std::optional<std::vector<Point3>> SurfaceBuilder::orient_reference_mesh(std::vector<Point3> p_knots,
                                                                      const HalfEdgeMesh &p_topology, bool p_allow_reflection)
    {
        if (p_knots.empty())
            return {};
        double area = 0;
        int sign = 0;
        for (const auto &triangle : p_topology.triangles())
        {
            const auto &first_point = p_knots[triangle[0]], &second_point = p_knots[triangle[1]],
                       &third_point = p_knots[triangle[2]];
            // Local edge vectors retain the sign of small spherical triangles near a pole.
            Point3 first_edge_vector{}, second_edge_vector{};
            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
            {
                first_edge_vector[coordinate_axis] = second_point[coordinate_axis] - first_point[coordinate_axis];
                second_edge_vector[coordinate_axis] = third_point[coordinate_axis] - first_point[coordinate_axis];
            }
            const double signed_determinant =
                first_point[0] *
                    (first_edge_vector[1] * second_edge_vector[2] - first_edge_vector[2] * second_edge_vector[1]) +
                first_point[1] *
                    (first_edge_vector[2] * second_edge_vector[0] - first_edge_vector[0] * second_edge_vector[2]) +
                first_point[2] *
                    (first_edge_vector[0] * second_edge_vector[1] - first_edge_vector[1] * second_edge_vector[0]);
            if (!std::isfinite(signed_determinant) || signed_determinant == 0 || sign * signed_determinant < 0)
                return {};
            sign = signed_determinant > 0 ? 1 : -1;
            double denominator = 1;
            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                denominator += first_point[coordinate_axis] * second_point[coordinate_axis] +
                               second_point[coordinate_axis] * third_point[coordinate_axis] +
                               third_point[coordinate_axis] * first_point[coordinate_axis];
            area += 2 * std::atan2(std::abs(signed_determinant), denominator);
        }
        if (!(std::abs(area - 4 * std::numbers::pi) < 1e-8))
            return {};
        if (sign < 0 && !p_allow_reflection) return {};
        if (sign < 0)
            for (auto &reference_point : p_knots)
                reference_point[0] = -reference_point[0];
        return p_knots;
    }

    std::vector<Point3> SurfaceBuilder::initialize_knots(const HalfEdgeMesh &p_topology)
    {
        const auto count = p_topology.vertex_count();
        std::vector<Index> seeds{count > 50 ? Index{50} : Index{0}, Index{0}, static_cast<Index>(count / 2)};
        const auto distances = graph_distances(p_topology, seeds.front());
        const Index farthest =
            static_cast<Index>(std::max_element(distances.begin(), distances.end()) - distances.begin());
        seeds.push_back(farthest);
        const auto opposite_distances = graph_distances(p_topology, farthest);
        seeds.push_back(static_cast<Index>(std::max_element(opposite_distances.begin(), opposite_distances.end()) -
                                           opposite_distances.begin()));
        std::vector<Index> visited;
        for (const auto seed : seeds)
        {
            if (std::ranges::find(visited, seed) != visited.end())
                continue;
            visited.push_back(seed);
            if (const auto cut = split_into_disks(p_topology, seed))
            {
                try
                {
                    if (auto mesh = orient_reference_mesh(embed_overlapping_charts(*cut, p_topology),
                                                          p_topology))
                        return std::move(*mesh);
                }
                catch (const NumericalError &)
                {
                    // Another balanced disk cut can retain the two-hemisphere construction.
                }
            }
        }
        if (auto mesh = orient_reference_mesh(embed_polar_disk(p_topology), p_topology))
            return std::move(*mesh);
        throw NumericalError("Reference knots do not cover the unit sphere exactly once");
    }

    std::vector<double> SurfaceBuilder::compute_support_thresholds(const std::span<const Point3> p_knots,
                                                                   const std::size_t p_influence_count)
    {
        std::vector<Index> indices(p_knots.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::sort(indices.begin(), indices.end(), [&](Index p_first_node, Index p_second_node) {
            return p_knots[p_first_node][0] < p_knots[p_second_node][0];
        });
        std::vector<std::size_t> ranks(p_knots.size());
        for (std::size_t node_index = 0; node_index < indices.size(); ++node_index)
            ranks[indices[node_index]] = node_index;
        return utils::map_rows(p_knots.size(), [&](const auto p_node_index) {
            const auto &query_node = p_knots[p_node_index];
            std::priority_queue<double> nearest;
            for (const int step : {-1, 1})
            {
                for (auto candidate_rank = static_cast<std::ptrdiff_t>(ranks[p_node_index]) + step;
                     candidate_rank >= 0 && std::size_t(candidate_rank) < indices.size(); candidate_rank += step)
                {
                    const auto &candidate_node = p_knots[indices[candidate_rank]];
                    const double x_distance = candidate_node[0] - query_node[0];
                    if (nearest.size() == p_influence_count && x_distance * x_distance >= nearest.top())
                        break;
                    const double y_distance = candidate_node[1] - query_node[1],
                                 z_distance = candidate_node[2] - query_node[2];
                    const double squared =
                        x_distance * x_distance + y_distance * y_distance + z_distance * z_distance;
                    if (nearest.size() == p_influence_count && squared >= nearest.top())
                        continue;
                    if (nearest.size() == p_influence_count)
                        nearest.pop();
                    nearest.push(squared);
                }
            }
            const double radius = std::sqrt(nearest.top());
            if (!(radius > 0))
                throw NumericalError("Coincident reference knots");
            return radius;
        });
    }

    void SurfaceBuilder::validate_control_mesh(const TriangleMesh &p_mesh, std::size_t p_influence_count)
    {
        if (p_mesh.m_vertices.size() != p_mesh.m_topology.vertex_count())
            throw std::invalid_argument("Control positions and topology vertex range differ");
        if (p_influence_count == 0 || p_influence_count >= p_mesh.m_vertices.size())
            throw std::invalid_argument("Influence count must be between one and the number of other knots");
        for (const auto &control_point : p_mesh.m_vertices)
            for (const double coordinate : control_point)
                if (!std::isfinite(coordinate))
                    throw std::invalid_argument("Nonfinite control point");

        const auto &topology = p_mesh.m_topology;
        const auto vertex_count = topology.vertex_count();
        if (vertex_count < 4 || topology.triangles().size() != 2 * (vertex_count - 2) ||
            !topology.boundary_loops().empty())
            throw std::invalid_argument("Expected a closed genus-zero mesh");
        for (std::size_t vertex_index = 0; vertex_index < vertex_count; ++vertex_index)
            if (topology.outgoing(vertex_index) == HalfEdgeMesh::m_invalid)
                throw std::invalid_argument("Unused control vertex");
        const auto distances = graph_distances(topology, 0);
        if (std::find(distances.begin(), distances.end(), -1) != distances.end())
            throw std::invalid_argument("Disconnected control mesh");
    }

    std::vector<Point3> SurfaceBuilder::restore_reference_nodes(std::vector<Point3> p_reference,
                                                               const HalfEdgeMesh &p_topology)
    {
        if (p_reference.size() != p_topology.vertex_count())
            throw std::invalid_argument("Wrong number of reference nodes");
        for (const auto &point : p_reference)
            if (!(std::abs(std::hypot(point[0], point[1], point[2]) - 1.) < 1e-10))
                throw std::invalid_argument("Reference nodes must lie on the unit sphere");
        auto checked = orient_reference_mesh(std::move(p_reference), p_topology, false);
        if (!checked) throw std::invalid_argument("Invalid stored reference triangulation");
        return std::move(*checked);
    }

    SurfaceState SurfaceBuilder::build(TriangleMesh p_mesh, const SurfaceOptions &p_options,
                                       SymmetryMap p_correspondence, std::vector<Point3> p_reference) const
    {
        validate_control_mesh(p_mesh, p_options.m_influence_count);
        auto reference = p_reference.empty() ? initialize_knots(p_mesh.m_topology)
                                             : restore_reference_nodes(std::move(p_reference), p_mesh.m_topology);
        auto thresholds = compute_support_thresholds(reference, p_options.m_influence_count);
        SupportIndex index(reference, thresholds);
        return {{std::move(p_mesh), std::move(reference), std::move(thresholds),
                 std::move(p_correspondence), p_options},
                std::move(index)};
    }
} // namespace cpgeo::detail
