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
                for_neighbors(p_topology, vertex_index, [&](const Index p_neighbor_index)
                              {
                    if (distances[p_neighbor_index] < 0) {
                        distances[p_neighbor_index] = distances[vertex_index] + 1;
                        queue.push_back(p_neighbor_index);
                    } });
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

        /// Changes chart by lifting, reflecting the pole and optionally cycling axes.
        /// @param[in] p_chart_coordinates Current chart position.
        /// @param[in] p_reflect Selects the opposite pole.
        /// @param[in] p_cycle Rotates the axes in cyclic order.
        /// @return Coordinates in the next chart.
        Point2 change_chart(const Point2 &p_chart_coordinates, const bool p_reflect, const bool p_cycle)
        {
            auto reference_point = utils::lift_from_chart(p_chart_coordinates, {});
            if (p_reflect)
                reference_point[2] = -reference_point[2];
            if (p_cycle)
                reference_point = {reference_point[1], reference_point[2], reference_point[0]};
            return reference_point == Point3{0, 0, 1} ? Point2{} : utils::project_to_chart(reference_point, {});
        }
    } // namespace

    void SurfaceBuilder::validate_control_mesh(const HalfEdgeMesh &p_topology)
    {
        const auto vertex_count = p_topology.vertex_count();
        if (vertex_count < 4 || p_topology.triangles().size() != 2 * (vertex_count - 2) ||
            !p_topology.boundary_loops().empty())
            throw std::invalid_argument("Expected a closed genus-zero mesh");
        for (std::size_t vertex_index = 0; vertex_index < vertex_count; ++vertex_index)
            if (p_topology.outgoing(vertex_index) == HalfEdgeMesh::m_invalid)
                throw std::invalid_argument("Unused control vertex");
        const auto distances = graph_distances(p_topology, 0);
        if (std::find(distances.begin(), distances.end(), -1) != distances.end())
            throw std::invalid_argument("Disconnected control mesh");
    }

    std::optional<DiskCut> SurfaceBuilder::split_into_disks(const HalfEdgeMesh &p_topology)
    {
        const auto vertex_count = p_topology.vertex_count();
        const auto distances = graph_distances(p_topology, vertex_count > 50 ? 50 : 0);
        auto sorted = distances;
        const auto middle = sorted.begin() + vertex_count / 2 + (vertex_count % 4 == 3);
        std::nth_element(sorted.begin(), middle, sorted.end());
        for (Index distance_threshold = *middle; distance_threshold >= 2;
             distance_threshold = Index(distance_threshold / 1.5))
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
            }
            catch (const std::invalid_argument &)
            {
                continue; // This distance level can pinch a disk at a vertex.
            }
            if (2 * std::count(cut.m_inside.begin(), cut.m_inside.end(), 1) <
                static_cast<std::ptrdiff_t>(vertex_count))
                for (auto &inside : cut.m_inside)
                    inside = !inside;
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
            for_neighbors(p_topology, vertex_index, [&](const Index p_neighbor_index)
                          {
                ++values[diagonal];
                if (p_free_vertices[p_neighbor_index]) {
                    columns.push_back(row_index[p_neighbor_index]);
                    values.push_back(-1);
                }
                else {
                    for (int coordinate_axis = 0; coordinate_axis < 2; ++coordinate_axis)
                        boundary[coordinate_axis] += p_chart_coordinates[p_neighbor_index][coordinate_axis];
                } });
            offsets.push_back(values.size());
            for (int coordinate_axis = 0; coordinate_axis < 2; ++coordinate_axis)
                right_hand_sides[coordinate_axis].push_back(boundary[coordinate_axis]);
        }
        const auto solve = [&](const int p_axis)
        {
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
        const auto launch = vertices.size() >= 512 && thread_budget() > 1 ? std::launch::async : std::launch::deferred;
        auto v_solution_future = std::async(launch, solve, 1);
        const auto u_solution = solve(0);
        const auto v_solution = v_solution_future.get();
        for (std::size_t solution_index = 0; solution_index < vertices.size(); ++solution_index)
            p_chart_coordinates[vertices[solution_index]] = {u_solution[solution_index],
                                                           v_solution[solution_index]};
        return p_chart_coordinates;
    }

    std::vector<Point3> SurfaceBuilder::embed_overlapping_charts(const DiskCut &p_cut, const HalfEdgeMesh &p_topology)
    {
        const auto vertex_count = p_topology.vertex_count();
        auto free = p_cut.m_inside;
        for (const Index boundary_vertex : p_cut.m_boundary)
            free[boundary_vertex] = false;
        const auto interior = std::count(free.begin(), free.end(), 1);
        if (!interior || interior + p_cut.m_boundary.size() >= vertex_count)
            return {};
        const double cap_angle = std::acos(1. - 2. * interior / vertex_count);
        const double radius = 2 * std::tan(cap_angle / 2);
        std::vector<Point2> chart_coordinates(vertex_count);
        for (std::size_t vertex_index = 0; vertex_index < vertex_count; ++vertex_index)
            chart_coordinates[vertex_index].fill(-1. + vertex_index * (2. / (vertex_count - 1)));
        for (std::size_t boundary_index = 0; boundary_index < p_cut.m_boundary.size(); ++boundary_index)
            chart_coordinates[p_cut.m_boundary[boundary_index]] =
                circle_point(boundary_index, p_cut.m_boundary.size(), radius);
        const auto solve = [&]() {
            chart_coordinates = orient_chart(solve_harmonic_chart(p_topology, free, std::move(chart_coordinates)),
                                             p_topology.triangles().front());
        };
        solve();
        for (std::size_t vertex_index = 0; vertex_index < vertex_count; ++vertex_index)
        {
            free[vertex_index] =
                !free[vertex_index] || std::hypot(chart_coordinates[vertex_index][0],
                                                  chart_coordinates[vertex_index][1]) > 0.7 * radius;
            chart_coordinates[vertex_index] = change_chart(chart_coordinates[vertex_index], true, false);
        }
        if (std::count(free.begin(), free.end(), 0) < 3)
            return {};
        solve();
        std::vector<double> radii(vertex_count);
        for (int pass = 0; pass < 4; ++pass)
        {
            for (std::size_t vertex_index = 0; vertex_index < vertex_count; ++vertex_index)
            {
                chart_coordinates[vertex_index] =
                    change_chart(chart_coordinates[vertex_index], pass != 0, pass == 0 || pass == 2);
                radii[vertex_index] =
                    std::hypot(chart_coordinates[vertex_index][0], chart_coordinates[vertex_index][1]);
            }
            const auto cutoff = radii.begin() + std::size_t(0.9 * vertex_count);
            std::nth_element(radii.begin(), cutoff, radii.end());
            for (std::size_t vertex_index = 0; vertex_index < vertex_count; ++vertex_index)
                free[vertex_index] = std::hypot(chart_coordinates[vertex_index][0],
                                                chart_coordinates[vertex_index][1]) < *cutoff;
            if (std::count(free.begin(), free.end(), 0) >= 3)
                solve();
        }
        std::vector<Point3> knots;
        knots.reserve(vertex_count);
        for (const auto &chart_point : chart_coordinates)
        {
            const auto lifted_point = utils::lift_from_chart(chart_point, {});
            knots.push_back({lifted_point[1], lifted_point[2], lifted_point[0]});
        }
        return knots;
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

    std::optional<TriangleMesh> SurfaceBuilder::orient_reference_mesh(std::vector<Point3> p_knots,
                                                                      const std::span<const Triangle> p_triangles)
    {
        if (p_knots.empty())
            return {};
        double area = 0;
        int sign = 0;
        for (const auto &triangle : p_triangles)
        {
            const auto &first_point = p_knots[triangle[0]], &second_point = p_knots[triangle[1]],
                       &third_point = p_knots[triangle[2]];
            // Local edge vectors retain the sign of small spherical triangles near a pole.
            Point3 first_edge_vector{}, second_edge_vector{};
            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
            {
                first_edge_vector[coordinate_axis] =
                    second_point[coordinate_axis] - first_point[coordinate_axis];
                second_edge_vector[coordinate_axis] =
                    third_point[coordinate_axis] - first_point[coordinate_axis];
            }
            const double signed_determinant = first_point[0] * (first_edge_vector[1] * second_edge_vector[2] -
                                                                first_edge_vector[2] * second_edge_vector[1]) +
                                              first_point[1] * (first_edge_vector[2] * second_edge_vector[0] -
                                                                first_edge_vector[0] * second_edge_vector[2]) +
                                              first_point[2] * (first_edge_vector[0] * second_edge_vector[1] -
                                                                first_edge_vector[1] * second_edge_vector[0]);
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
        if (sign < 0)
            for (auto &reference_point : p_knots)
                reference_point[0] = -reference_point[0];
        return TriangleMesh{std::move(p_knots), {p_triangles.begin(), p_triangles.end()}};
    }

    TriangleMesh SurfaceBuilder::initialize_knots(const HalfEdgeMesh &p_topology)
    {
        if (const auto cut = split_into_disks(p_topology))
        {
            try
            {
                if (auto mesh =
                        orient_reference_mesh(embed_overlapping_charts(*cut, p_topology), p_topology.triangles()))
                    return std::move(*mesh);
            }
            catch (const NumericalError &)
            {
                // A singular overlapping chart can still admit a polar-disk embedding.
            }
        }
        if (auto mesh = orient_reference_mesh(embed_polar_disk(p_topology), p_topology.triangles()))
            return std::move(*mesh);
        throw NumericalError("Reference knots do not cover the unit sphere exactly once");
    }

    std::vector<double> SurfaceBuilder::compute_support_thresholds(const std::span<const Point3> p_knots,
                                                                   const std::size_t p_influence_count)
    {
        std::vector<Index> indices(p_knots.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::sort(indices.begin(), indices.end(), [&](Index p_first_node, Index p_second_node)
                  { return p_knots[p_first_node][0] < p_knots[p_second_node][0]; });
        std::vector<std::size_t> ranks(p_knots.size());
        for (std::size_t node_index = 0; node_index < indices.size(); ++node_index)
            ranks[indices[node_index]] = node_index;
        return utils::map_rows(p_knots.size(), [&](const auto p_node_index)
                               {
            const auto &query_node = p_knots[p_node_index];
            std::priority_queue<double> nearest;
            for (const int step : {-1, 1}) {
                for (auto candidate_rank = static_cast<std::ptrdiff_t>(ranks[p_node_index]) + step;
                     candidate_rank >= 0 && std::size_t(candidate_rank) < indices.size();
                     candidate_rank += step)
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
            return radius; });
    }

    SurfaceState SurfaceBuilder::build(TriangleMesh p_mesh, const SurfaceOptions &p_options,
                                       SymmetryMap p_correspondence) const
    {
        if (p_options.m_influence_count == 0 || p_options.m_influence_count >= p_mesh.m_vertices.size())
            throw std::invalid_argument("Influence count must be between one and the number of other knots");
        for (const auto &control_point : p_mesh.m_vertices)
            for (const double coordinate : control_point)
                if (!std::isfinite(coordinate))
                    throw std::invalid_argument("Nonfinite control point");
        const HalfEdgeMesh topology(p_mesh.m_vertices.size(), std::move(p_mesh.m_triangles));
        validate_control_mesh(topology);
        auto reference = initialize_knots(topology);
        auto thresholds = compute_support_thresholds(reference.m_vertices, p_options.m_influence_count);
        SupportIndex index(reference.m_vertices, thresholds);
        p_mesh.m_triangles = std::move(reference.m_triangles);
        return {{std::move(p_mesh), std::move(reference.m_vertices), std::move(thresholds), std::move(p_correspondence),
                 p_options},
                std::move(index)};
    }
} // namespace cpgeo::detail
