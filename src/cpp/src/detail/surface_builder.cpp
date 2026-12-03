#include "detail/surface_builder.h"
#include "utils/conjugate_gradient.h"
#include "utils/parallel_rows.h"
#include "utils/sphere_frame.h"
#include "types/numerical_error.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <future>
#include <functional>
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

    std::vector<Point2> SurfaceBuilder::solve_chart_springs(
        const HalfEdgeMesh &p_topology, std::span<const std::uint8_t> p_free_vertices,
        std::vector<Point2> p_chart_coordinates, double p_centroid_stiffness)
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
        std::vector<Index> neighbors;
        for (const Index vertex_index : vertices)
        {
            // Flipped and rebuilt half-edge meshes may start the same fan at different edges.
            neighbors.clear();
            for_neighbors(p_topology, vertex_index, [&](Index neighbor) { neighbors.push_back(neighbor); });
            std::ranges::sort(neighbors);
            columns.push_back(row_index[vertex_index]);
            values.push_back(static_cast<double>(neighbors.size()));
            Point2 boundary{};
            for (const auto p_neighbor_index : neighbors)
            {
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
            }
            offsets.push_back(values.size());
            for (int coordinate_axis = 0; coordinate_axis < 2; ++coordinate_axis)
                right_hand_sides[coordinate_axis].push_back(boundary[coordinate_axis]);
        }
        const auto solve = [&](const std::vector<double> &rhs) {
            const double norm = std::sqrt(std::inner_product(rhs.begin(), rhs.end(), rhs.begin(), 0.));
            const CgOptions options{std::max<std::size_t>(100, 2 * rhs.size()), 1e-14 * std::max(norm, 1.), 0};
            auto result = utils::conjugate_gradient({offsets, columns, values}, rhs, options);
            if (result.m_stop != CgStop::converged)
                throw NumericalError("Projected spring solve failed");
            return std::move(result.m_solution);
        };
        const auto launch =
            vertices.size() >= 512 && thread_budget() > 1 ? std::launch::async : std::launch::deferred;
        auto v_solution_future = std::async(launch, solve, std::cref(right_hand_sides[1]));
        const auto u_solution = solve(right_hand_sides[0]);
        const auto v_solution = v_solution_future.get();
        for (std::size_t row = 0; row < vertices.size(); ++row)
            p_chart_coordinates[vertices[row]] = {u_solution[row], v_solution[row]};

        // The centroid spring adds the same force to every free vertex in the chart.
        if (p_centroid_stiffness > 0. && !vertices.empty())
        {
            const auto response = solve(std::vector<double>(vertices.size(), 1.));
            Point2 sum{};
            for (const auto &uv : p_chart_coordinates)
                for (int axis = 0; axis < 2; ++axis)
                    sum[axis] += uv[axis];
            const double n = static_cast<double>(p_chart_coordinates.size());
            const double factor = 1. / (n * n / p_centroid_stiffness +
                std::accumulate(response.begin(), response.end(), 0.));
            for (std::size_t row = 0; row < vertices.size(); ++row)
                for (int axis = 0; axis < 2; ++axis)
                    p_chart_coordinates[vertices[row]][axis] -= response[row] * factor * sum[axis];
        }
        return p_chart_coordinates;
    }

    std::vector<Point3> SurfaceBuilder::embed_overlapping_charts(const DiskCut &p_cut,
                                                                 const HalfEdgeMesh &p_topology)
    {
        const auto count = p_topology.vertex_count();
        // The larger disk fixes the first rim. Its interior knot fraction sets the latitude.
        std::vector<std::uint8_t> first_free = p_cut.m_inside;
        for (const auto vertex : p_cut.m_boundary)
            first_free[vertex] = false;
        const std::size_t inside = std::count(first_free.begin(), first_free.end(), 1);
        const std::size_t outside = count - inside - p_cut.m_boundary.size();
        if (inside == 0 || outside == 0)
            return {};
        if (inside < outside)
            for (std::size_t i = 0; i < count; ++i)
                first_free[i] = !p_cut.m_inside[i];
        const double fraction = static_cast<double>(std::max(inside, outside)) / count;
        const double radius = 2. * std::sqrt(fraction / (1. - fraction));
        std::vector<Point2> rim(count);
        for (std::size_t i = 0; i < p_cut.m_boundary.size(); ++i)
            rim[p_cut.m_boundary[i]] = circle_point(i, p_cut.m_boundary.size(), radius);
        const auto first = solve_chart_springs(p_topology, first_free, std::move(rim));

        // Transfer the inner disk through the sphere. Its outer ring moves with the second disk.
        const SphereFrame south_pole{{-1., 0., 0.}, {0., 1., 0.}, {0., 0., -1.}};
        std::vector<Point3> nodes(count);
        std::vector<Point2> anchors(count);
        std::vector<std::uint8_t> second_free(count, true);
        for (std::size_t i = 0; i < count; ++i)
            if (first_free[i] && std::hypot(first[i][0], first[i][1]) <= .7 * radius)
            {
                second_free[i] = false;
                nodes[i] = utils::lift_from_chart(first[i], south_pole);
                if (nodes[i][2] < 1.)
                    anchors[i] = utils::project_to_chart(nodes[i], {});
            }
        if (std::count(second_free.begin(), second_free.end(), false) < 3)
            return {};
        const auto second = solve_chart_springs(p_topology, second_free, std::move(anchors));
        for (std::size_t i = 0; i < count; ++i)
            if (second_free[i])
                nodes[i] = utils::lift_from_chart(second[i], {});
        if (auto oriented = orient_reference_mesh(std::move(nodes), p_topology))
            return relax_hemisphere_charts(std::move(*oriented), p_topology);
        return {};
    }

    std::vector<Point3> SurfaceBuilder::relax_hemisphere_charts(std::vector<Point3> p_nodes,
                                                                const HalfEdgeMesh &p_topology)
    {
        const auto count = p_nodes.size();
        // Use the step-21 cavity as the calibration point for both complete projected charts.
        constexpr double reference_vertex_count = 3280.;
        constexpr double reference_stiffness = 10.25;
        const double centroid_stiffness = reference_stiffness * std::log1p(static_cast<double>(count)) /
                                          std::log1p(reference_vertex_count);
        for (std::size_t sweep = 0; sweep < 16; ++sweep)
        {
            double max_movement = 0.;
            // North chart from the south pole, then south chart from the north pole.
            for (const double pole_sign : {-1., 1.})
            {
                const SphereFrame frame{{pole_sign, 0., 0.}, {0., 1., 0.}, {0., 0., pole_sign}};
                std::vector<Point2> coordinates(count);
                std::vector<std::uint8_t> free(count);
                for (std::size_t vertex = 0; vertex < count; ++vertex)
                {
                    free[vertex] = pole_sign * p_nodes[vertex][2] < .7;
                    // At the fixed projection pole the Python knot initializer stores UV zero.
                    if (p_nodes[vertex] != frame.m_pole)
                        coordinates[vertex] = utils::project_to_chart(p_nodes[vertex], frame);
                }
                if (std::count(free.begin(), free.end(), false) < 3)
                    continue;
                const auto solved = solve_chart_springs(p_topology, free, coordinates, centroid_stiffness);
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
                    if (auto oriented = orient_reference_mesh(std::move(candidate), p_topology, false))
                    {
                        for (std::size_t vertex = 0; vertex < count; ++vertex)
                            for (int axis = 0; axis < 3; ++axis)
                                max_movement = std::max(max_movement,
                                    std::abs((*oriented)[vertex][axis] - p_nodes[vertex][axis]));
                        p_nodes = std::move(*oriented);
                        break;
                    }
                }
            }
            if (max_movement < 1e-8)
                break;
        }
        return p_nodes;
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
        chart_coordinates = orient_chart(solve_chart_springs(p_topology, free, std::move(chart_coordinates)),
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
