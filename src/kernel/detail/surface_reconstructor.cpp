#include "detail/surface_reconstructor.h"
#include "detail/surface_symmetry.h"
#include "detail/face_index.h"
#include "utils/triangulation.h"
#include "utils/mesh_quality.h"
#include "utils/sphere_frame.h"
#include "utils/conjugate_gradient.h"
#include "types/numerical_error.h"
#include "runtime.h"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <utility>

namespace cpgeo::detail
{
    Point3 SurfaceReconstructor::normalize_chart_axis(Point3 p_direction)
    {
        const double norm = std::hypot(p_direction[0], p_direction[1], p_direction[2]);
        for (auto &component : p_direction)
            component /= norm;
        return p_direction;
    }

    SphereFrame SurfaceReconstructor::choose_patch_frame(const std::span<const Point3> p_movable_vertices)
    {
        Point3 opposite_center{}, pole{};
        for (const auto &reference_point : p_movable_vertices)
            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                opposite_center[coordinate_axis] -= reference_point[coordinate_axis];
        double best = -1;
        const auto consider = [&](const Point3 &p_axis)
        {
            if (std::hypot(p_axis[0], p_axis[1], p_axis[2]) < 1e-12)
                return;
            const auto candidate = normalize_chart_axis(p_axis);
            double margin = 2;
            for (const auto &reference_point : p_movable_vertices)
                margin =
                    std::min(margin, 1. - std::inner_product(reference_point.begin(), reference_point.end(),
                                                             candidate.begin(), 0.));
            if (margin > best)
            {
                pole = candidate;
                best = margin;
            }
        };
        consider(opposite_center);
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
        {
            Point3 axis{};
            axis[coordinate_axis] = 1;
            consider(axis);
            axis[coordinate_axis] = -1;
            consider(axis);
        }
        consider({1, 1, 1});
        const auto least_aligned_component =
            std::min_element(pole.begin(), pole.end(), [](double p_first_component, double p_second_component)
                             { return std::abs(p_first_component) < std::abs(p_second_component); });
        const auto coordinate_axis = std::size_t(least_aligned_component - pole.begin());
        Point3 transverse{};
        transverse[(coordinate_axis + 1) % 3] = -pole[(coordinate_axis + 2) % 3];
        transverse[(coordinate_axis + 2) % 3] = pole[(coordinate_axis + 1) % 3];
        const auto tangent = normalize_chart_axis(transverse);
        return {tangent,
                {pole[1] * tangent[2] - pole[2] * tangent[1], pole[2] * tangent[0] - pole[0] * tangent[2],
                 pole[0] * tangent[1] - pole[1] * tangent[0]},
                pole};
    }

    SurfaceReconstructor::SurfaceReconstructor(const SurfaceBuilder &p_builder, const SurfaceMapper &p_mapper)
        : m_builder(p_builder), m_mapper(p_mapper)
    {
    }

    // Signed tetrahedral contribution relative to the sphere centre, multiplied by six.
    static double signed_sixfold_volume(const Point3 &p_first_point, const Point3 &p_second_point,
                                        const Point3 &p_third_point)
    {
        return p_first_point[0] * (p_second_point[1] * p_third_point[2] - p_second_point[2] * p_third_point[1]) +
               p_first_point[1] * (p_second_point[2] * p_third_point[0] - p_second_point[0] * p_third_point[2]) +
               p_first_point[2] * (p_second_point[0] * p_third_point[1] - p_second_point[1] * p_third_point[0]);
    }

    std::vector<SurfaceReconstructor::SeedEdge> SurfaceReconstructor::rank_seed_edges(
        const TriangleMesh &p_mesh, std::span<const Point3> p_positions, double p_size, std::size_t p_fixed)
    {
        std::vector<SeedEdge> candidates;
        for (const auto &face : p_mesh.m_topology.triangles())
            for (int corner_index = 0; corner_index < 3; ++corner_index)
            {
                const auto edge_start = face[corner_index], edge_end = face[(corner_index + 1) % 3];
                if (edge_start >= edge_end || std::size_t(edge_end) < p_fixed)
                    continue;
                const double length =
                    std::hypot(p_positions[edge_start][0] - p_positions[edge_end][0],
                               p_positions[edge_start][1] - p_positions[edge_end][1],
                               p_positions[edge_start][2] - p_positions[edge_end][2]);
                if (length < p_size * .5 && std::size_t(edge_start) >= p_fixed)
                    candidates.emplace_back(length, edge_start, edge_end);
                else if (length > p_size * 1.5)
                    candidates.emplace_back(-length, edge_start, edge_end);
            }
        std::sort(candidates.begin(), candidates.end(),
                  [](const SeedEdge &p_edge_start, const SeedEdge &p_edge_end)
                  {
                      const bool collapse_a = std::get<0>(p_edge_start) >= 0,
                                 collapse_b = std::get<0>(p_edge_end) >= 0;
                      return collapse_a != collapse_b ? collapse_a : p_edge_start < p_edge_end;
                  });
        return candidates;
    }

    SurfaceReconstructor::DensityChange SurfaceReconstructor::apply_seed_edits(
        const SurfaceState &p_state, TriangleMesh &p_mesh, const std::span<const SeedEdge> p_candidates,
        std::vector<Point3> p_positions, const MeshQualityOptions &p_quality)
    {
        if (p_candidates.empty())
            return DensityChange::none;
        using Edge = std::pair<Index, Index>;
        auto &topology = p_mesh.m_topology;
        const auto faces = topology.triangles();
        std::vector<bool> locked(p_mesh.m_vertices.size());
        std::vector<Index> collapse(p_mesh.m_vertices.size(), -1);
        std::map<Edge, Index> midpoints;
        bool changed = false;
        SurfaceMapper::PositionWorkspace workspace;
        std::vector<Index> affected;
        std::vector<Triangle> before, after;
        std::map<Edge, Index> neighbors;
        std::vector<bool> edited(faces.size());
        FaceIndex collisions(p_positions, topology);
        for (const auto &[edge_priority, edge_start, edge_end] : p_candidates)
        {
            if (locked[edge_start] || locked[edge_end])
                continue;
            Point3 reference_midpoint{};
            for (std::size_t axis = 0; axis < 3; ++axis)
                reference_midpoint[axis] = p_mesh.m_vertices[edge_start][axis] + p_mesh.m_vertices[edge_end][axis];
            const double norm = std::hypot(reference_midpoint[0], reference_midpoint[1], reference_midpoint[2]);
            if (norm < 1e-12)
                continue;
            for (auto &coordinate : reference_midpoint)
                coordinate /= norm;

            const bool splitting = edge_priority < 0.;
            affected.clear();
            before.clear();
            after.clear();
            neighbors.clear();
            const Index trial = static_cast<Index>(p_positions.size());
            if (splitting)
            {
                topology.visit_closed_fan(edge_start, [&](const Index p_edge) {
                    if (topology.origin(HalfEdgeMesh::next(p_edge)) != edge_end)
                        return;
                    for (const Index side : {p_edge, topology.twin(p_edge)})
                    {
                        const Index next = HalfEdgeMesh::next(side);
                        const Index opposite = topology.origin(HalfEdgeMesh::next(next));
                        affected.push_back(side / 3);
                        after.push_back({topology.origin(side), trial, opposite});
                        after.push_back({trial, topology.origin(next), opposite});
                    }
                });
            }
            else
            {
                // The two endpoint fans must have exactly the two opposite vertices in common.
                std::set<Index> adjacent;
                int common = 0, degree = 0;
                bool valid = true;
                for (const Index endpoint : {edge_start, edge_end})
                    topology.visit_closed_fan(endpoint, [&](const Index p_edge) {
                        const Index next = HalfEdgeMesh::next(p_edge);
                        const Index first = topology.origin(next), second = topology.origin(HalfEdgeMesh::next(next));
                        if (endpoint == edge_start)
                            adjacent.insert(first);
                        else
                        {
                            common += adjacent.contains(first);
                            ++degree;
                        }
                        const Index other = endpoint == edge_start ? edge_end : edge_start;
                        const bool removed = first == other || second == other;
                        if (!removed || endpoint == edge_start)
                            affected.push_back(p_edge / 3);
                        if (removed)
                            return;
                        valid &= signed_sixfold_volume(reference_midpoint, p_mesh.m_vertices[first],
                                                       p_mesh.m_vertices[second]) > 0.;
                        after.push_back({trial, first, second});
                    });
                if (!valid || common != 2 || (adjacent.size() == 3 && degree == 3))
                    continue;
            }

            bool overlaps = false;
            for (const Index slot : affected)
            {
                overlaps |= edited[slot];
                before.push_back(faces[slot]);
                for (Index edge = 3 * slot; edge < 3 * slot + 3; ++edge)
                {
                    const Index other = topology.twin(edge) / 3;
                    if (std::ranges::find(affected, other) != affected.end())
                        continue;
                    overlaps |= edited[other];
                    neighbors.emplace(std::minmax(topology.origin(edge), topology.origin(HalfEdgeMesh::next(edge))),
                                      other);
                }
            }
            if (overlaps)
                continue;
            Point3 position;
            try
            {
                position = SurfaceMapper::evaluate_position(p_state, reference_midpoint, workspace);
            }
            catch (const NumericalError &)
            {
                continue; // A trial outside basis coverage cannot replace the current faces.
            }
            if (workspace.m_control_indices.size() < 3)
                continue;
            p_positions.push_back(position);
            const double current = utils::patch_quality_cost(p_positions, before, faces, neighbors, p_quality);
            const double proposed = utils::patch_quality_cost(p_positions, after, faces, neighbors, p_quality);
            if (!(proposed < current * (1. - 1e-10)) || collisions.intersects(p_positions, affected, after))
            {
                p_positions.pop_back();
                continue;
            }

            collisions.replace(p_positions, affected, after);
            for (const Index slot : affected)
                edited[slot] = true;
            if (splitting)
            {
                midpoints[{edge_start, edge_end}] = static_cast<Index>(p_mesh.m_vertices.size());
                p_mesh.m_vertices.push_back(reference_midpoint);
            }
            else
            {
                for (const Index vertex : {edge_start, edge_end})
                    topology.visit_closed_fan(vertex, [&](const Index p_edge) {
                        locked[topology.origin(HalfEdgeMesh::next(p_edge))] = true;
                    });
                collapse[edge_end] = edge_start;
                p_mesh.m_vertices[edge_start] = reference_midpoint;
            }
            locked[edge_start] = locked[edge_end] = true;
            changed = true;
        }
        if (!changed)
            return DensityChange::none;
        std::vector<std::array<Index, 3>> edge_splits;
        for (const auto &[edge, midpoint] : midpoints)
            edge_splits.push_back({edge.first, edge.second, midpoint});
        std::vector<Index> next(p_mesh.m_vertices.size());
        Index kept = 0;
        for (std::size_t vertex_index = 0; vertex_index < p_mesh.m_vertices.size(); ++vertex_index)
            if (vertex_index >= collapse.size() || collapse[vertex_index] < 0)
            {
                next[vertex_index] = kept;
                p_mesh.m_vertices[kept++] = p_mesh.m_vertices[vertex_index];
            }
        p_mesh.m_vertices.resize(kept);
        topology.remesh_edges(edge_splits, collapse, next, p_mesh.m_vertices.size());
        return midpoints.empty() ? DensityChange::collapsed : DensityChange::split;
    }

    void SurfaceReconstructor::adapt_seed_density(const SurfaceState &p_state, TriangleMesh &p_mesh,
                                                  double p_size, std::size_t p_fixed,
                                                  std::span<const Index> p_fixed_control_indices) const
    {
        const auto quality = utils::mesh_quality_options(p_state.m_geometry.m_options.m_constraints, p_size);
        for (int split_rounds = 0;;)
        {
            auto positions = m_mapper.evaluate_reference(p_state, p_mesh.m_vertices).m_positions;
            // Reconstruction restores these exact positions before stitching the control mesh.
            for (std::size_t fixed_index = 0; fixed_index < p_fixed_control_indices.size(); ++fixed_index)
                positions[fixed_index] =
                    p_state.m_geometry.m_control_mesh.m_vertices[p_fixed_control_indices[fixed_index]];
            utils::optimize_edge_flips(positions, p_mesh.m_topology, 100, p_mesh.m_vertices,
                                       p_fixed, quality);
            if (split_rounds == 10)
                break;
            const auto edges = rank_seed_edges(p_mesh, positions, p_size, p_fixed);
            const auto change = apply_seed_edits(p_state, p_mesh, edges, std::move(positions), quality);
            if (change == DensityChange::none)
                break;
            if (change == DensityChange::split)
                ++split_rounds;
        }
    }

    std::vector<SurfaceReconstructor::SmoothingPatch> SurfaceReconstructor::build_smoothing_patches(std::span<const Point3> p_points,
                                                                                                    const HalfEdgeMesh &p_mesh,
                                                                                                    std::size_t p_fixed)
    {
        std::array<std::vector<Index>, 6> roots;
        for (std::size_t vertex_index = p_fixed; vertex_index < p_points.size(); ++vertex_index)
        {
            const auto &reference_point = p_points[vertex_index];
            const int axis = std::max_element(reference_point.begin(), reference_point.end(),
                                              [](double p_first_component, double p_second_component)
                                              {
                                                  return std::abs(p_first_component) < std::abs(p_second_component);
                                              }) -
                             reference_point.begin();
            roots[2 * axis + (reference_point[axis] < 0)].push_back(static_cast<Index>(vertex_index));
        }
        std::vector<SmoothingPatch> patches;
        std::vector<Index> index(p_points.size(), -1), uses(p_mesh.triangles().size());
        for (int face = 0; face < 6; ++face)
        {
            const auto split = [&](auto &&p_self, std::span<Index> p_core, int p_split_axis) -> void
            {
                if (p_core.empty())
                    return;
                if (p_core.size() > 64)
                {
                    const auto half = p_core.size() / 2;
                    const auto coordinate = [&](Index p_vertex_index)
                    {
                        return p_points[p_vertex_index][(face / 2 + 1 + p_split_axis) % 3] /
                               std::abs(p_points[p_vertex_index][face / 2]);
                    };
                    std::nth_element(p_core.begin(), p_core.begin() + half, p_core.end(),
                                     [&](Index p_first_vertex, Index p_second_vertex)
                                     {
                                         return std::pair{coordinate(p_first_vertex), p_first_vertex} <
                                                std::pair{coordinate(p_second_vertex), p_second_vertex};
                                     });
                    p_self(p_self, p_core.first(half), 1 - p_split_axis);
                    p_self(p_self, p_core.subspan(half), 1 - p_split_axis);
                    return;
                }
                auto &patch = patches.emplace_back();
                const auto add_patch_vertex = [&](Index p_vertex_index)
                {
                    if (index[p_vertex_index] < 0)
                    {
                        index[p_vertex_index] = static_cast<Index>(patch.m_vertex_indices.size());
                        patch.m_vertex_indices.push_back(p_vertex_index);
                    }
                };
                for (auto vertex_index : p_core)
                    add_patch_vertex(vertex_index);
                std::size_t start = 0;
                for (int ring = 0; ring < 2; ++ring)
                {
                    const auto ring_end = patch.m_vertex_indices.size();
                    for (auto patch_vertex_index = start; patch_vertex_index < ring_end; ++patch_vertex_index)
                        p_mesh.visit_closed_fan(patch.m_vertex_indices[patch_vertex_index], [&](const Index p_edge) {
                            const Index neighbor = p_mesh.origin(HalfEdgeMesh::next(p_edge));
                            if (std::size_t(neighbor) >= p_fixed)
                                add_patch_vertex(neighbor);
                        });
                    start = ring_end;
                }
                patch.m_active_count = patch.m_vertex_indices.size();
                for (Index patch_vertex_index = 0; std::size_t(patch_vertex_index) < patch.m_active_count;
                     ++patch_vertex_index)
                    p_mesh.visit_closed_fan(patch.m_vertex_indices[patch_vertex_index], [&](const Index p_edge) {
                        const Index neighbor = p_mesh.origin(HalfEdgeMesh::next(p_edge));
                        add_patch_vertex(neighbor);
                        if (index[neighbor] > patch_vertex_index)
                            patch.m_edges.push_back({patch_vertex_index, index[neighbor]});
                    });
                for (Index patch_vertex_index = 0; std::size_t(patch_vertex_index) < patch.m_active_count;
                     ++patch_vertex_index)
                    p_mesh.visit_closed_fan(patch.m_vertex_indices[patch_vertex_index], [&](const Index p_edge) {
                        const Index source_face = p_edge / 3;
                        auto local_triangle = p_mesh.triangles()[source_face];
                        for (auto &vertex_index : local_triangle)
                            vertex_index = index[vertex_index];
                        if (*std::min_element(local_triangle.begin(), local_triangle.end()) ==
                            patch_vertex_index)
                        {
                            patch.m_faces.push_back(local_triangle);
                            patch.m_source_faces.push_back(source_face);
                            ++uses[source_face];
                        }
                    });
                for (auto vertex_index : patch.m_vertex_indices)
                    index[vertex_index] = -1;
            };
            split(split, roots[face], 0);
        }
        for (auto &patch : patches)
            for (auto source_face_index : patch.m_source_faces)
            {
                const auto &triangle = p_mesh.triangles()[source_face_index];
                patch.m_volume_budget6 += .05 *
                                          std::abs(signed_sixfold_volume(p_points[triangle[0]], p_points[triangle[1]],
                                                                         p_points[triangle[2]])) /
                                          uses[source_face_index];
            }
        return patches;
    }

    std::vector<Point3> SurfaceReconstructor::smooth_patch(const SurfaceState &p_state,
                                                           const SmoothingPatch &p_patch,
                                                           std::vector<Point3> p_local,
                                                           std::span<const Index> p_fixed_control_indices) const
    {
        const auto active_vertex_count = p_patch.m_active_count;
        const auto frame = choose_patch_frame(std::span(p_local).first(active_vertex_count));
        const auto volume = [&](const auto &p_points)
        {
            double sum = 0;
            for (const auto &triangle : p_patch.m_faces)
            {
                const auto face_volume =
                    signed_sixfold_volume(p_points[triangle[0]], p_points[triangle[1]], p_points[triangle[2]]);
                if (!(face_volume > 0))
                    return -1.;
                sum += face_volume;
            }
            return sum;
        };
        const double initial = volume(p_local), budget = std::min(.05 * initial, p_patch.m_volume_budget6);
        const auto squared_distance = [](const Point3 &p_first, const Point3 &p_second) {
            double squared_length = 0.;
            for (std::size_t axis = 0; axis < p_first.size(); ++axis)
            {
                const double difference = p_first[axis] - p_second[axis];
                squared_length += difference * difference;
            }
            return squared_length;
        };
        const auto energy = [&](const auto &p_physical_points)
        {
            double sum = 0;
            for (auto [first_vertex, second_vertex] : p_patch.m_edges)
            {
                const double squared_length = squared_distance(p_physical_points[first_vertex],
                                                               p_physical_points[second_vertex]);
                sum += squared_length * squared_length;
            }
            return sum;
        };
        auto positions = m_mapper.evaluate_reference(p_state, p_local).m_positions;
        // Read-only patch vertices include both fixed controls and ordinary neighboring seeds.
        // Backtracking updates only the active prefix, so fixed endpoints stay exact for every trial.
        bool touches_fixed_control = false;
        for (std::size_t local_vertex = active_vertex_count; local_vertex < positions.size(); ++local_vertex)
        {
            const auto seed_index = static_cast<std::size_t>(p_patch.m_vertex_indices[local_vertex]);
            if (seed_index < p_fixed_control_indices.size())
            {
                const Index control_index = p_fixed_control_indices[seed_index];
                positions[local_vertex] = p_state.m_geometry.m_control_mesh.m_vertices[control_index];
                touches_fixed_control = true;
            }
        }
        // Measure both the patch scale and the full Newton displacement in physical space.
        double squared_step_tolerance = 0.;
        if (touches_fixed_control)
        {
            for (const auto &[first, second] : p_patch.m_edges)
                squared_step_tolerance += squared_distance(positions[first], positions[second]);
            constexpr double relative_step_tolerance = 1e-3;
            squared_step_tolerance *= relative_step_tolerance * relative_step_tolerance / p_patch.m_edges.size();
        }
        double loss = energy(positions);
        for (int iteration = 0; iteration < 500; ++iteration)
        {
            const auto derivatives = m_mapper.evaluate_in_chart(
                p_state, std::span(p_local).first(active_vertex_count), frame, EvaluationOrder::second);
            std::vector<std::map<Index, double>> hessian(2 * active_vertex_count);
            std::vector<double> right_hand_side(2 * active_vertex_count), scale(2 * active_vertex_count, 1);
            for (auto [edge_start, edge_end] : p_patch.m_edges)
            {
                Point3 edge_vector{};
                for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                    edge_vector[coordinate_axis] =
                        positions[edge_start][coordinate_axis] - positions[edge_end][coordinate_axis];
                const auto squared =
                    std::inner_product(edge_vector.begin(), edge_vector.end(), edge_vector.begin(), 0.);
                for (auto first_vertex : {edge_start, edge_end})
                    if (std::size_t(first_vertex) < active_vertex_count)
                        for (int first_parameter_axis = 0; first_parameter_axis < 2; ++first_parameter_axis)
                        {
                            const int row = 2 * first_vertex + first_parameter_axis;
                            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                            {
                                const double gradient_component = (first_vertex == edge_start ? 4 : -4) *
                                                                  squared * edge_vector[coordinate_axis];
                                right_hand_side[row] -=
                                    gradient_component *
                                    derivatives.m_first[first_vertex][coordinate_axis][first_parameter_axis];
                                for (int second_parameter_axis = 0; second_parameter_axis < 2;
                                     ++second_parameter_axis)
                                    hessian[row][2 * first_vertex + second_parameter_axis] +=
                                        gradient_component *
                                        derivatives.m_second[first_vertex][coordinate_axis][first_parameter_axis]
                                                            [second_parameter_axis];
                            }
                            for (auto second_vertex : {edge_start, edge_end})
                                if (std::size_t(second_vertex) < active_vertex_count)
                                    for (int second_parameter_axis = 0; second_parameter_axis < 2;
                                         ++second_parameter_axis)
                                    {
                                        double left = 0, right = 0, product = 0;
                                        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                                        {
                                            left +=
                                                edge_vector[coordinate_axis] *
                                                derivatives
                                                    .m_first[first_vertex][coordinate_axis][first_parameter_axis];
                                            right += edge_vector[coordinate_axis] *
                                                     derivatives.m_first[second_vertex][coordinate_axis]
                                                                        [second_parameter_axis];
                                            product += derivatives.m_first[first_vertex][coordinate_axis]
                                                                          [first_parameter_axis] *
                                                       derivatives.m_first[second_vertex][coordinate_axis]
                                                                          [second_parameter_axis];
                                        }
                                        hessian[row][2 * second_vertex + second_parameter_axis] +=
                                            (first_vertex == second_vertex ? 1 : -1) *
                                            (8 * left * right + 4 * squared * product);
                                    }
                        }
            }
            std::vector<std::size_t> offsets{0};
            std::vector<Index> columns;
            std::vector<double> values;
            for (std::size_t equation_index = 0; equation_index < 2 * active_vertex_count; ++equation_index)
                if (std::abs(hessian[equation_index][equation_index]) > 0)
                    scale[equation_index] = 1 / std::sqrt(std::abs(hessian[equation_index][equation_index]));
            for (std::size_t equation_index = 0; equation_index < 2 * active_vertex_count; ++equation_index)
            {
                for (auto [column_index, value] : hessian[equation_index])
                {
                    if (std::abs(value) < 1e-8)
                        continue;
                    columns.push_back(column_index);
                    values.push_back(value * scale[equation_index] * scale[column_index]);
                }
                offsets.push_back(values.size());
                right_hand_side[equation_index] *= scale[equation_index];
            }
            auto step =
                utils::conjugate_gradient({offsets, columns, values}, right_hand_side, {10000, 1e-6, 1e-20})
                    .m_solution;
            // Choose the descent sign of the scaled Newton direction.
            if (std::inner_product(step.begin(), step.end(), right_hand_side.begin(), 0.) < 0)
                for (auto &step_component : step)
                    step_component = -step_component;
            for (std::size_t equation_index = 0; equation_index < step.size(); ++equation_index)
                step[equation_index] *= scale[equation_index];
            if (!touches_fixed_control && std::inner_product(step.begin(), step.end(), step.begin(), 0.) < .01)
                break;
            std::vector<Point2> chart_coordinates;
            for (const auto &reference_point : std::span(p_local).first(active_vertex_count))
                chart_coordinates.push_back(utils::project_to_chart(reference_point, frame));
            bool accepted = false;
            auto trial = p_local;
            for (int backtrack_count = 0; backtrack_count < 30; ++backtrack_count)
            {
                const double step_scale = std::ldexp(1., -backtrack_count);
                for (std::size_t active_vertex_index = 0; active_vertex_index < active_vertex_count;
                     ++active_vertex_index)
                    trial[active_vertex_index] = utils::lift_from_chart(
                        {chart_coordinates[active_vertex_index][0] + step_scale * step[2 * active_vertex_index],
                         chart_coordinates[active_vertex_index][1] +
                             step_scale * step[2 * active_vertex_index + 1]},
                        frame);
                const auto trial_volume = volume(trial);
                if (trial_volume <= 0 || std::abs(trial_volume - initial) >= budget)
                    continue;
                const auto moved =
                    m_mapper.evaluate_reference(p_state, std::span(trial).first(active_vertex_count)).m_positions;
                if (touches_fixed_control && backtrack_count == 0 &&
                    std::equal(moved.begin(), moved.end(), positions.begin(),
                               [&](const Point3 &p_trial, const Point3 &p_current) {
                                   return squared_distance(p_trial, p_current) <= squared_step_tolerance;
                               }))
                    break;
                std::copy(moved.begin(), moved.end(), positions.begin());
                const double next = energy(positions);
                if (next < loss)
                {
                    p_local.swap(trial);
                    loss = next;
                    accepted = true;
                    break;
                }
            }
            if (!accepted)
                break;
        }
        p_local.resize(active_vertex_count);
        return p_local;
    }

    std::vector<Point3> SurfaceReconstructor::run_patch_sweep(const SurfaceState &p_state,
                                                              std::span<const SmoothingPatch> p_patches,
                                                              std::vector<Point3> p_vertices,
                                                              std::span<const Index> p_fixed_control_indices) const
    {
        if (p_patches.empty())
            return p_vertices;
        std::vector<std::vector<Index>> readers(p_vertices.size()), successors(p_patches.size());
        std::vector<Index> writer(p_vertices.size(), -1), pending(p_patches.size());
        std::deque<Index> ready;
        for (Index patch_index = 0; std::size_t(patch_index) < p_patches.size(); ++patch_index)
        {
            std::set<Index> dependencies;
            const auto &patch = p_patches[patch_index];
            for (std::size_t local_vertex_index = 0; local_vertex_index < patch.m_vertex_indices.size();
                 ++local_vertex_index)
            {
                const auto source_vertex = patch.m_vertex_indices[local_vertex_index];
                if (writer[source_vertex] >= 0)
                    dependencies.insert(writer[source_vertex]);
                if (local_vertex_index < patch.m_active_count)
                {
                    dependencies.insert(readers[source_vertex].begin(), readers[source_vertex].end());
                    readers[source_vertex].clear();
                    writer[source_vertex] = patch_index;
                }
                else
                    readers[source_vertex].push_back(patch_index);
            }
            for (auto dependency_index : dependencies)
                successors[dependency_index].push_back(patch_index);
            pending[patch_index] = static_cast<Index>(dependencies.size());
            if (!pending[patch_index])
                ready.push_back(patch_index);
        }
        std::mutex mutex;
        std::condition_variable available;
        std::size_t remaining = p_patches.size();
        std::exception_ptr failure;
        const std::function<void()> worker = [&]
        {
            try
            {
                while (true)
                {
                    std::unique_lock lock(mutex);
                    available.wait(lock, [&]
                                   { return failure || !remaining || !ready.empty(); });
                    if (failure || !remaining)
                        return;
                    const auto patch_index = ready.front();
                    ready.pop_front();
                    const auto &patch = p_patches[patch_index];
                    std::vector<Point3> local;
                    for (auto source_vertex : patch.m_vertex_indices)
                        local.push_back(p_vertices[source_vertex]);
                    lock.unlock();
                    auto moved = smooth_patch(p_state, patch, std::move(local), p_fixed_control_indices);
                    lock.lock();
                    for (std::size_t local_vertex_index = 0; local_vertex_index < moved.size();
                         ++local_vertex_index)
                        p_vertices[patch.m_vertex_indices[local_vertex_index]] = moved[local_vertex_index];
                    for (auto successor_index : successors[patch_index])
                        if (!--pending[successor_index])
                            ready.push_back(successor_index);
                    --remaining;
                    available.notify_all();
                }
            }
            catch (...)
            {
                std::lock_guard lock(mutex);
                failure = std::current_exception();
                available.notify_all();
            }
        };
        std::vector<std::thread> workers;
        const auto count = std::min(thread_budget(), p_patches.size());
        try
        {
            for (std::size_t worker_index = 1; worker_index < count; ++worker_index)
                workers.emplace_back(run_serially, std::cref(worker));
        }
        catch (...)
        {
            {
                const std::lock_guard lock(mutex);
                failure = std::current_exception();
            }
            available.notify_all();
        }
        run_serially(worker);
        for (auto &thread : workers)
            thread.join();
        if (failure)
            std::rethrow_exception(failure);
        return p_vertices;
    }

    TriangleMesh SurfaceReconstructor::sample_reference_mesh(
        const SurfaceState &p_state, const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes,
        std::size_t p_fixed_count, std::span<const Index> p_fixed_control_indices) const
    {
        if (!(p_options.m_seed_size > 0) || !std::isfinite(p_options.m_seed_size))
            throw std::invalid_argument("Invalid sampling options");
        if (!p_fixed_control_indices.empty() && (!p_initial_nodes.empty() || p_fixed_count != 0))
            throw std::invalid_argument("Prescribed controls require the source mesh in control numbering");

        const auto seed_count = p_initial_nodes.empty() ? p_state.m_geometry.m_reference_nodes.size()
                                                        : p_initial_nodes.size();
        if (p_fixed_count > seed_count)
            throw std::invalid_argument("Invalid fixed seed prefix");
        const auto &geometry = p_state.m_geometry;
        auto mesh = p_initial_nodes.empty()
                        ? TriangleMesh{geometry.m_reference_nodes, geometry.m_control_mesh.m_topology}
                        : TriangleMesh{{p_initial_nodes.begin(), p_initial_nodes.end()},
                                       utils::triangulate_unit_sphere(p_initial_nodes)};
        if (!p_fixed_control_indices.empty())
            (void)utils::move_vertices_to_front(mesh, p_fixed_control_indices);
        const auto fixed_count = p_fixed_control_indices.empty() ? p_fixed_count : p_fixed_control_indices.size();
        refine_reference_mesh(p_state, p_options, mesh, fixed_count, p_fixed_control_indices);
        return mesh;
    }

    void SurfaceReconstructor::refine_reference_mesh(const SurfaceState &p_state,
                                                     const SamplingOptions &p_options,
                                                     TriangleMesh &p_mesh, std::size_t p_fixed,
                                                     std::span<const Index> p_fixed_control_indices) const
    {
        adapt_seed_density(p_state, p_mesh, p_options.m_seed_size, p_fixed, p_fixed_control_indices);
        for (std::size_t sweep_index = 0; sweep_index < p_options.m_smoothing_sweeps; ++sweep_index)
        {
            // Minimize patch energy on the current connectivity before scoring edge flips.
            const auto patches = build_smoothing_patches(p_mesh.m_vertices, p_mesh.m_topology, p_fixed);
            p_mesh.m_vertices = run_patch_sweep(p_state, patches, std::move(p_mesh.m_vertices), p_fixed_control_indices);
            auto positions = m_mapper.evaluate_reference(p_state, p_mesh.m_vertices).m_positions;
            // Reconstruction restores these exact positions before stitching the control mesh.
            for (std::size_t fixed_index = 0; fixed_index < p_fixed_control_indices.size(); ++fixed_index)
                positions[fixed_index] =
                    p_state.m_geometry.m_control_mesh.m_vertices[p_fixed_control_indices[fixed_index]];
            utils::optimize_edge_flips(positions, p_mesh.m_topology, 10000, p_mesh.m_vertices, p_fixed,
                utils::mesh_quality_options(p_state.m_geometry.m_options.m_constraints, p_options.m_seed_size));
        }
    }

    TriangleMesh SurfaceReconstructor::sample_mesh(
        const SurfaceState &p_state, const SamplingOptions &p_options, std::span<const Point3> p_initial_nodes,
        std::size_t p_fixed_count, std::span<const Index> p_fixed_control_indices) const
    {
        auto mesh = sample_reference_mesh(p_state, p_options, p_initial_nodes, p_fixed_count, p_fixed_control_indices);
        mesh.m_vertices = m_mapper.evaluate_reference(p_state, mesh.m_vertices).m_positions;
        return mesh;
    }

    // Each row samples a control knot. Each free control contributes one scalar column per
    // fitted coordinate. Symmetric images share their primary control's columns.
    struct FitControls
    {
        std::vector<Index> m_query_vertices, m_free_vertices, m_columns, m_actions;
    };

    /// Selects query rows and free controls for an ordinary or orbit-constrained fit.
    /// @param[in] p_geometry Candidate control mesh with fixed labels and symmetry orbits.
    /// @return Row vertices, free vertices, and the column and action of each mesh vertex.
    static FitControls fitting_controls(const SurfaceSnapshot &p_geometry)
    {
        const auto &mesh = p_geometry.m_control_mesh;
        const auto &symmetry = p_geometry.m_symmetry;
        const auto vertex_count = mesh.m_vertices.size();
        const auto fixed_count = p_geometry.m_options.m_constraints.m_fixed_control_indices.size();
        FitControls controls;
        controls.m_columns.assign(vertex_count, -1);
        if (symmetry.m_relations.empty())
        {
            controls.m_query_vertices.resize(vertex_count);
            std::iota(controls.m_query_vertices.begin(), controls.m_query_vertices.end(), 0);
            controls.m_free_vertices.assign(controls.m_query_vertices.begin() + fixed_count,
                                            controls.m_query_vertices.end());
            std::iota(controls.m_columns.begin() + fixed_count, controls.m_columns.end(), 0);
            return controls;
        }

        controls.m_actions.resize(vertex_count);
        std::vector<Index> primary_vertices(vertex_count);
        std::vector<char> on_seam(vertex_count);
        for (const auto &[primary, image, action] : symmetry.m_relations)
        {
            primary_vertices[image] = primary;
            controls.m_actions[image] = action;
            if (action == 0)
                controls.m_query_vertices.push_back(primary);
        }
        for (const auto &face : mesh.m_topology.triangles())
            if (controls.m_actions[face[0]] != controls.m_actions[face[1]] ||
                controls.m_actions[face[0]] != controls.m_actions[face[2]])
                for (const Index vertex : face)
                    on_seam[primary_vertices[vertex]] = true;
        for (const Index primary : controls.m_query_vertices)
            if (static_cast<std::size_t>(primary) >= fixed_count && !on_seam[primary])
            {
                controls.m_columns[primary] = static_cast<Index>(controls.m_free_vertices.size());
                controls.m_free_vertices.push_back(primary);
            }
        for (const auto &[primary, image, action] : symmetry.m_relations)
            controls.m_columns[image] = controls.m_columns[primary];
        return controls;
    }

    /// Solves for the displacement that minimizes ||A delta - residual||² + alpha ||delta||².
    /// @param[in] p_residual Initial target minus the mapped position for each scalar equation.
    /// @param[in] p_multiply Applies the reduced basis or its transpose to a vector.
    /// @param[in] p_alpha Nonnegative displacement regularization.
    /// @param[in] p_iteration_limit Maximum number of conjugate-gradient steps.
    /// @return Displacements for the free scalar coordinates.
    template <class Product>
    static std::vector<double> solve_control_fit(std::vector<double> p_residual, const Product &p_multiply,
                                                 double p_alpha, std::size_t p_iteration_limit)
    {
        auto gradient = p_multiply(p_residual, true);
        auto direction = gradient;
        std::vector<double> displacement(gradient.size());
        const auto squared_norm = [](const std::vector<double> &p_values) {
            return std::inner_product(p_values.begin(), p_values.end(), p_values.begin(), 0.);
        };
        double gradient_squared = squared_norm(gradient);
        if (!std::isfinite(gradient_squared))
            throw NumericalError("Nonfinite control fitting gradient");
        const double tolerance = gradient_squared * 1e-20;
        for (std::size_t iteration = 0; gradient_squared > tolerance; ++iteration)
        {
            if (iteration >= p_iteration_limit)
                throw NumericalError("Control fitting failed to converge");
            const auto product = p_multiply(direction, false);
            const double curvature = squared_norm(product) + p_alpha * squared_norm(direction);
            if (!(curvature > 0.) || !std::isfinite(curvature))
                throw NumericalError("Singular control fitting system");
            const double step_length = gradient_squared / curvature;
            for (std::size_t column = 0; column < displacement.size(); ++column)
                displacement[column] += step_length * direction[column];
            for (std::size_t row = 0; row < p_residual.size(); ++row)
                p_residual[row] -= step_length * product[row];
            gradient = p_multiply(p_residual, true);
            for (std::size_t column = 0; column < displacement.size(); ++column)
                gradient[column] -= p_alpha * displacement[column];
            const double next_squared = squared_norm(gradient);
            if (!std::isfinite(next_squared))
                throw NumericalError("Nonfinite control fitting step");
            const double conjugacy = next_squared / gradient_squared;
            for (std::size_t column = 0; column < displacement.size(); ++column)
                direction[column] = gradient[column] + conjugacy * direction[column];
            gradient_squared = next_squared;
        }
        return displacement;
    }

    /// Applies fitted primary displacements with a seam-validated backtracking step.
    /// @param[in,out] p_geometry Candidate mesh receiving the accepted orbit positions.
    /// @param[in] p_free_vertices Primary vertices in displacement order.
    /// @param[in] p_displacements Fitted XYZ increment for each free primary vertex.
    static void move_primary_orbits(SurfaceSnapshot &p_geometry, std::span<const Index> p_free_vertices,
                                    std::span<const Point3> p_displacements)
    {
        auto &mesh = p_geometry.m_control_mesh;
        const auto original = mesh.m_vertices;
        for (int reduction = 0; reduction < 12; ++reduction)
        {
            const double step = std::ldexp(1., -reduction);
            for (std::size_t column = 0; column < p_free_vertices.size(); ++column)
                for (std::size_t axis = 0; axis < 3; ++axis)
                    mesh.m_vertices[p_free_vertices[column]][axis] =
                        original[p_free_vertices[column]][axis] + step * p_displacements[column][axis];
            p_geometry.m_symmetry.copy_images(mesh.m_vertices);
            try
            {
                SurfaceSymmetry::validate_seams(mesh, 0);
                return;
            }
            catch (const NumericalError &)
            {
            }
        }
        mesh.m_vertices = original;
    }

    void SurfaceReconstructor::fit_control_points(SurfaceState &p_candidate,
                                                  std::span<const Point3> p_fixed_targets,
                                                  double p_matching_alpha) const
    {
        auto &geometry = p_candidate.m_geometry;
        auto &vertices = geometry.m_control_mesh.m_vertices;
        const auto controls = fitting_controls(geometry);
        if (controls.m_free_vertices.empty())
            return;
        const bool symmetric = !controls.m_actions.empty();
        const std::size_t components = symmetric ? 3 : 1;
        std::vector<Point3> queries;
        queries.reserve(controls.m_query_vertices.size());
        for (const Index vertex : controls.m_query_vertices)
            queries.push_back(geometry.m_reference_nodes[vertex]);
        const auto basis = m_mapper.basis_reference(p_candidate, queries);
        std::vector<Point3> residuals(queries.size());
        for (std::size_t row = 0; row < queries.size(); ++row)
        {
            Point3 position{};
            for (auto entry = basis.m_query_point_offsets[row]; entry < basis.m_query_point_offsets[row + 1]; ++entry)
                for (std::size_t axis = 0; axis < 3; ++axis)
                    position[axis] += basis.m_value[entry] * vertices[basis.m_control_indices[entry]][axis];
            const auto vertex = static_cast<std::size_t>(controls.m_query_vertices[row]);
            const auto &target = !symmetric && vertex < p_fixed_targets.size()
                                     ? p_fixed_targets[vertex] : vertices[vertex];
            for (std::size_t axis = 0; axis < 3; ++axis)
                residuals[row][axis] = target[axis] - position[axis];
        }

        // Ordinary coordinates are independent. An orbit rotates XYZ increments together;
        // translations already enter the initial mapped positions and do not act on increments.
        const auto multiply = [&](const std::vector<double> &p_input, bool p_transpose) {
            std::vector<double> output(components * (p_transpose ? controls.m_free_vertices.size() : queries.size()));
            for (std::size_t row = 0; row < queries.size(); ++row)
                for (auto entry = basis.m_query_point_offsets[row]; entry < basis.m_query_point_offsets[row + 1]; ++entry)
                {
                    const Index vertex = basis.m_control_indices[entry];
                    const Index column = controls.m_columns[vertex];
                    if (column < 0)
                        continue;
                    const auto source = p_transpose ? row : static_cast<std::size_t>(column);
                    const auto destination = p_transpose ? static_cast<std::size_t>(column) : row;
                    const double weight = basis.m_value[entry];
                    if (!symmetric)
                        output[destination] += weight * p_input[source];
                    else
                    {
                        const auto &rotation = geometry.m_symmetry.m_transforms[controls.m_actions[vertex]];
                        for (std::size_t target_axis = 0; target_axis < 3; ++target_axis)
                            for (std::size_t source_axis = 0; source_axis < 3; ++source_axis)
                            {
                                const auto coefficient = p_transpose ? 4 * source_axis + target_axis
                                                                     : 4 * target_axis + source_axis;
                                output[3 * destination + target_axis] +=
                                    weight * rotation[coefficient] * p_input[3 * source + source_axis];
                            }
                    }
                }
            return output;
        };
        const auto iteration_limit = std::min(std::size_t{10000},
                                              symmetric ? 24 * controls.m_free_vertices.size() : 8 * vertices.size());
        std::vector<Point3> displacements(controls.m_free_vertices.size());
        for (std::size_t first_axis = 0; first_axis < 3; first_axis += components)
        {
            std::vector<double> residual(components * queries.size());
            for (std::size_t row = 0; row < queries.size(); ++row)
                std::copy_n(residuals[row].begin() + first_axis, components, residual.begin() + components * row);
            const auto solution = solve_control_fit(std::move(residual), multiply, p_matching_alpha, iteration_limit);
            for (std::size_t column = 0; column < displacements.size(); ++column)
                std::copy_n(solution.begin() + components * column, components,
                            displacements[column].begin() + first_axis);
        }
        if (symmetric)
            move_primary_orbits(geometry, controls.m_free_vertices, displacements);
        else
            for (std::size_t column = 0; column < displacements.size(); ++column)
                for (std::size_t axis = 0; axis < 3; ++axis)
                    vertices[controls.m_free_vertices[column]][axis] += displacements[column][axis];
    }

    SymmetricMesh SurfaceReconstructor::apply_sample_symmetry(const SurfaceState &p_source, const SurfaceSnapshot &p_samples,
                                                                const SymmetryGroup &p_constraints)
    {
        auto stitched = SurfaceSymmetry{}.build_group(p_samples, p_constraints, std::cref(p_source));
        if (stitched.m_correspondence.m_fixed_count != p_constraints.m_fixed_control_indices.size())
            throw NumericalError("The cut removes an established fixed orbit");
        SurfaceSymmetry::validate_seams(stitched.m_mesh, 0);
        return stitched;
    }

    SurfaceState SurfaceReconstructor::reconstruct(const SurfaceState &p_source,
                                                   const ReconstructionOptions &p_options) const
    {
        if (p_options.m_fit_controls && (!(p_options.m_matching_alpha >= 0) || !std::isfinite(p_options.m_matching_alpha)))
            throw std::invalid_argument("Invalid matching regularization");

        auto settings = p_source.m_geometry.m_options;
        auto &fixed = settings.m_constraints.m_fixed_control_indices;
        SurfaceSnapshot samples;
        samples.m_control_mesh = sample_reference_mesh(p_source, p_options.m_sampling, {}, 0, fixed);
        auto &vertices = samples.m_control_mesh.m_vertices;
        samples.m_reference_nodes = std::move(vertices);
        vertices = m_mapper.evaluate_reference(p_source, samples.m_reference_nodes).m_positions;
        // The sampled positions are fitting targets. The control mesh keeps the prescribed positions.
        const std::vector<Point3> fixed_targets(vertices.begin(), vertices.begin() + fixed.size());
        for (std::size_t seed = 0; seed < fixed.size(); ++seed)
            vertices[seed] = p_source.m_geometry.m_control_mesh.m_vertices[fixed[seed]];
        std::iota(fixed.begin(), fixed.end(), 0);

        // Replicate and stitch the primary region for models with symmetry constraints.
        const bool symmetric = !settings.m_constraints.m_generators.empty();
        auto controls = symmetric ? apply_sample_symmetry(p_source, samples, settings.m_constraints)
                                  : SymmetricMesh{std::move(samples.m_control_mesh), {}};

        // Parameterize the sampled mesh, then rebuild its basis if the edge sweep changes connectivity.
        auto candidate = m_builder.build(std::move(controls.m_mesh), settings, std::move(controls.m_correspondence));
        auto &geometry = candidate.m_geometry;
        if (SurfaceSymmetry::optimize_reconstruction_edges(geometry, p_options.m_sampling.m_seed_size))
            candidate = m_builder.build(std::move(geometry.m_control_mesh), settings, std::move(geometry.m_symmetry));

        // Fit control positions on the final connectivity.
        if (p_options.m_fit_controls)
            fit_control_points(candidate, fixed_targets, p_options.m_matching_alpha);
        return candidate;
    }

} // namespace cpgeo::detail
