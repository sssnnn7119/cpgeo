#include "mesh_fixture.h"
#include "runtime.h"
#include <functional>
#include <limits>
#include "detail/surface_builder.h"
#include "detail/surface_mapper.h"
#include "utils/sphere_frame.h"

using namespace fixture;

/// Evaluates the compact-support weights independently of the spatial index and CSR assembly.
///
/// @param[in] p_snapshot Surface snapshot supplying the nodes, support radii, and physical
///     controls.
/// @param[in] p_query Unit-sphere location for the reference evaluation.
/// @return The weighted position in physical space.
static Point3 reference_position(const SurfaceSnapshot &p_snapshot, const Point3 &p_query)
{
    Point3 result{};
    double total = 0;
    for (std::size_t node_index = 0; node_index < p_snapshot.m_reference_nodes.size(); ++node_index) {
        const auto &reference_node = p_snapshot.m_reference_nodes[node_index];
        const double normalized_distance =
            std::hypot(reference_node[0] - p_query[0], reference_node[1] - p_query[1],
                       reference_node[2] - p_query[2]) /
            p_snapshot.m_thresholds.at(node_index);
        if (normalized_distance >= 1) continue;
        const double weight =
            std::pow(1 - normalized_distance, 4) *
            (1 + normalized_distance * (4 + normalized_distance * (10 + 20 * normalized_distance)));
        total += weight;
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
            result[coordinate_axis] += weight * p_snapshot.m_control_mesh.m_vertices.at(node_index)[coordinate_axis];
    }
    CHECK(total > 0);
    for (auto &coordinate : result) coordinate /= total;
    return result;
}

/// Checks one sparse query row against its weighted physical value or derivatives. width is the
/// number of scalar components per active control.
///
/// @param[in] p_basis Sparse basis result for one query.
/// @param[in] p_entries Weight or derivative array from this result.
/// @param[in] p_controls Physical positions indexed by the CSR control indices.
/// @param[in] p_width Scalar components per control entry (1, 2, or 4).
/// @param[in] p_expected Expected position or UV derivatives flattened in Cartesian-component
///     order.
static void check_basis(const BasisValue &p_basis, std::span<const double> p_entries,
                        const std::vector<Point3> &p_controls,
                        std::size_t p_width, std::span<const double> p_expected)
{
    CHECK(p_basis.m_query_point_offsets == std::vector<std::size_t>({0, p_basis.m_control_indices.size()}));
    CHECK(!p_basis.m_control_indices.empty() && p_entries.size() == p_width * p_basis.m_control_indices.size());
    for (std::size_t derivative_component = 0; derivative_component < p_width; ++derivative_component) {
        double sum = 0;
        Point3 weighted{};
        for (std::size_t entry_index = 0; entry_index < p_basis.m_control_indices.size(); ++entry_index) {
            const auto index = p_basis.m_control_indices[entry_index];
            CHECK(index >= 0 && static_cast<std::size_t>(index) < p_controls.size());
            const double basis_weight = p_entries[entry_index*p_width+derivative_component];
            sum += basis_weight;
            for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
                weighted[coordinate_axis] += basis_weight * p_controls[index][coordinate_axis];
        }
        CHECK(std::abs(sum - (p_width == 1 ? 1 : 0)) < 1e-8);
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
            CHECK(std::abs(weighted[coordinate_axis] -
                           p_expected[coordinate_axis * p_width + derivative_component]) < 1e-8);
    }
}

/// Checks batched row ordering, derivative layout and deterministic parallel reduction.
///
/// @param[in] p_surface Surface with fixed control points.
static void check_parallel_mapping(const CPGEO &p_surface)
{
    std::vector<Point2> points;
    for (int query_index = 0; query_index < 320; ++query_index)
        points.push_back({0.01 * (query_index - 120), std::sin(0.1 * query_index)});
    const auto expected = p_surface.evaluate_uv(points, EvaluationOrder::second);
    const auto weights = p_surface.basis_uv(points, EvaluationOrder::second);
    set_max_threads(4);
    const auto actual = p_surface.evaluate_uv(points, EvaluationOrder::second);
    const auto parallel = p_surface.basis_uv(points, EvaluationOrder::second);
    // An invalid point in a worker block must surface as the same caller exception.
    auto invalid = points;
    invalid.back()[0] = std::numeric_limits<double>::infinity();
    try {
        (void)p_surface.evaluate_uv(invalid);
        CHECK(false);
    } catch (const std::invalid_argument &) {}

    set_max_threads(1);
    CHECK(actual.m_positions == expected.m_positions && actual.m_first == expected.m_first && actual.m_second == expected.m_second);
    CHECK(weights.m_query_point_offsets == parallel.m_query_point_offsets && weights.m_control_indices == parallel.m_control_indices);
    CHECK(weights.m_value == parallel.m_value && weights.m_first == parallel.m_first && weights.m_second == parallel.m_second);
}

/// Verifies reusable position queries and patch-frame derivatives at the fixed chart's north pole.
/// @param[in] p_mesh Physical control mesh.
static void check_local_frame(const TriangleMesh &p_mesh)
{
    const auto state = detail::SurfaceBuilder{}.build(p_mesh, {.m_influence_count=12});
    const detail::SurfaceMapper mapper;

    // Active sets vary between queries, including an empty support between two valid rows.
    const auto &nodes = state.m_geometry.m_reference_nodes;
    const auto batch = mapper.evaluate_reference(state, nodes).m_positions;
    std::vector<Point3> positions(nodes.size());
    detail::SurfaceMapper::PositionWorkspace workspace;
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        positions[index] = mapper.evaluate_position(state, nodes[index], workspace);
        CHECK(positions[index] == mapper.evaluate_position(state, nodes[index]));
    }
    // The single-point and batch loops can round multiply-adds differently.
    check_points(positions, batch, 64 * std::numeric_limits<double>::epsilon());
    const detail::SurfaceState empty{{}, detail::SupportIndex({}, {})};
    CHECK(mapper.evaluate_position(empty, nodes.front(), workspace) == Point3{});
    CHECK(mapper.evaluate_position(state, nodes.front(), workspace) == positions.front());

    const SphereFrame frame{{0,1,0},{0,0,1},{1,0,0}};
    const std::array<Point3,1> north{{{0,0,1}}};
    const auto result = mapper.evaluate_in_chart(state,north,frame,EvaluationOrder::second);
    const auto center = utils::project_to_chart(north.front(),frame);
    constexpr double difference_step = 1e-5;
    for (int perturbed_axis=0; perturbed_axis<2; ++perturbed_axis) {
        auto positive_query=center, negative_query=center;
        positive_query[perturbed_axis]+=difference_step;
        negative_query[perturbed_axis]-=difference_step;
        const std::array<Point3, 2> queries{utils::lift_from_chart(positive_query, frame),
                                            utils::lift_from_chart(negative_query, frame)};
        const auto pair=mapper.evaluate_in_chart(state,queries,frame,EvaluationOrder::first);
        for (int coordinate_axis=0; coordinate_axis<3; ++coordinate_axis) {
            CHECK(std::abs(result.m_first[0][coordinate_axis][perturbed_axis] -
                           (pair.m_positions[0][coordinate_axis] - pair.m_positions[1][coordinate_axis]) /
                               (2 * difference_step)) < 1e-5);
            for (int derivative_axis=0; derivative_axis<2; ++derivative_axis)
                CHECK(std::abs(result.m_second[0][coordinate_axis][derivative_axis][perturbed_axis] -
                               (pair.m_first[0][coordinate_axis][derivative_axis] -
                                pair.m_first[1][coordinate_axis][derivative_axis]) /
                                   (2 * difference_step)) < 1e-4);
        }
    }
}

/// Checks surface values against a dense reference and compares UV derivatives against central
/// differences.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    set_max_threads(1);
    const auto mesh = waisted_mesh();
    const CPGEO surface(view(mesh), {.m_influence_count = 12});
    check_parallel_mapping(surface);
    check_local_frame(mesh);
    const std::array<Point2, 1> uv_points{{{0.37, -0.51}}};
    const auto sphere = uv_to_reference(uv_points).m_positions;
    const auto uv_value = surface.evaluate_uv(uv_points);
    const auto uv_first = surface.evaluate_uv(uv_points, EvaluationOrder::first);
    const auto uv_second = surface.evaluate_uv(uv_points, EvaluationOrder::second);
    const auto &[positions, first, second] = uv_second;
    CHECK(positions.size() == 1 && first.size() == 1 && second.size() == 1);
    CHECK(uv_value.m_first.empty() && uv_value.m_second.empty() && uv_first.m_second.empty());
    CHECK(uv_value.m_positions == positions);
    CHECK(uv_first.m_positions == positions);
    CHECK(uv_first.m_first == first);
    const std::array<Point3, 1> expected{reference_position(surface.snapshot(), sphere.at(0))};
    check_points(positions, expected, 1e-9);
    const auto ref_value = surface.evaluate_reference(sphere);
    const auto ref_first_order = surface.evaluate_reference(sphere, EvaluationOrder::first);
    const auto reference_evaluation = surface.evaluate_reference(sphere, EvaluationOrder::second);
    CHECK(ref_value.m_first.empty() && ref_value.m_second.empty() && ref_first_order.m_second.empty());
    CHECK(ref_value.m_positions == reference_evaluation.m_positions);
    CHECK(ref_first_order.m_positions == reference_evaluation.m_positions);
    CHECK(ref_first_order.m_first == reference_evaluation.m_first);
    check_points(reference_evaluation.m_positions, positions, 1e-10);
    const auto &ref_first = reference_evaluation.m_first;
    const auto &ref_second = reference_evaluation.m_second;
    CHECK(ref_first.size() == 1 && ref_second.size() == 1);
    std::vector<double> first_flat, second_flat;
    for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis)
        for (int perturbed_axis = 0; perturbed_axis < 2; ++perturbed_axis) {
            first_flat.push_back(first[0][coordinate_axis][perturbed_axis]);
            CHECK(std::abs(first[0][coordinate_axis][perturbed_axis] -
                           ref_first[0][coordinate_axis][perturbed_axis]) < 1e-8);
            for (int derivative_axis = 0; derivative_axis < 2; ++derivative_axis) {
                second_flat.push_back(second[0][coordinate_axis][perturbed_axis][derivative_axis]);
                CHECK(std::abs(second[0][coordinate_axis][perturbed_axis][derivative_axis] -
                               ref_second[0][coordinate_axis][perturbed_axis][derivative_axis]) < 1e-8);
            }
        }
    for (const auto order : {EvaluationOrder::position, EvaluationOrder::first, EvaluationOrder::second}) {
        const auto uv_basis = surface.basis_uv(uv_points, order);
        const auto sphere_basis = surface.basis_reference(sphere, order);
        for (const BasisValue &basis : {std::cref(uv_basis), std::cref(sphere_basis)}) {
            check_basis(basis, basis.m_value, mesh.m_vertices, 1, positions[0]);
            if (order >= EvaluationOrder::first)
                check_basis(basis, basis.m_first, mesh.m_vertices, 2, first_flat);
            else
                CHECK(basis.m_first.empty());
            if (order == EvaluationOrder::second)
                check_basis(basis, basis.m_second, mesh.m_vertices, 4, second_flat);
            else
                CHECK(basis.m_second.empty());
        }
    }
    const auto empty_basis = surface.basis_reference({}, EvaluationOrder::second);
    CHECK(empty_basis.m_query_point_offsets == std::vector<std::size_t>{0});
    CHECK(empty_basis.m_control_indices.empty() && empty_basis.m_value.empty());
    CHECK(empty_basis.m_first.empty() && empty_basis.m_second.empty());

    const double difference_step = 1e-5;
    for (int perturbed_axis = 0; perturbed_axis < 2; ++perturbed_axis) {
        auto plus = uv_points, minus = uv_points;
        plus[0][perturbed_axis] += difference_step;
        minus[0][perturbed_axis] -= difference_step;
        const auto positive_evaluation = surface.evaluate_uv(plus, EvaluationOrder::first);
        const auto negative_evaluation = surface.evaluate_uv(minus, EvaluationOrder::first);
        for (int coordinate_axis = 0; coordinate_axis < 3; ++coordinate_axis) {
            CHECK(std::abs((positive_evaluation.m_positions.at(0)[coordinate_axis] -
                            negative_evaluation.m_positions.at(0)[coordinate_axis]) /
                               (2 * difference_step) -
                           first[0][coordinate_axis][perturbed_axis]) < 1e-5);
            for (int derivative_axis = 0; derivative_axis < 2; ++derivative_axis)
                CHECK(std::abs((positive_evaluation.m_first.at(0)[coordinate_axis][derivative_axis] -
                                negative_evaluation.m_first.at(0)[coordinate_axis][derivative_axis]) /
                                   (2 * difference_step) -
                               second[0][coordinate_axis][derivative_axis][perturbed_axis]) < 1e-4);
        }
    }
}
