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
/// @param[in] snapshot Surface snapshot supplying the nodes, support radii, and physical
///     controls.
/// @param[in] query Unit-sphere location for the reference evaluation.
/// @return The weighted position in physical space.
static Point3 reference_position(const SurfaceSnapshot &snapshot, const Point3 &query)
{
    Point3 result{};
    double total = 0;
    for (std::size_t i = 0; i < snapshot.reference_nodes.size(); ++i) {
        const auto &p = snapshot.reference_nodes[i];
        const double t = std::hypot(p[0]-query[0], p[1]-query[1], p[2]-query[2]) / snapshot.thresholds.at(i);
        if (t >= 1) continue;
        const double weight = std::pow(1-t, 4) * (1 + t*(4 + t*(10 + 20*t)));
        total += weight;
        for (int d = 0; d < 3; ++d) result[d] += weight * snapshot.control_mesh.vertices.at(i)[d];
    }
    CHECK(total > 0);
    for (auto &x : result) x /= total;
    return result;
}

/// Checks one sparse query row against its weighted physical value or derivatives. width is the
/// number of scalar components per active control.
///
/// @param[in] basis Sparse basis result for one query.
/// @param[in] entries Weight or derivative array from this result.
/// @param[in] controls Physical positions indexed by the CSR control indices.
/// @param[in] width Scalar components per control entry (1, 2, or 4).
/// @param[in] expected Expected position or UV derivatives flattened in Cartesian-component
///     order.
static void check_basis(const BasisValue &basis, std::span<const double> entries,
                        const std::vector<Point3> &controls,
                        std::size_t width, std::span<const double> expected)
{
    CHECK(basis.query_point_offsets == std::vector<std::size_t>({0, basis.control_indices.size()}));
    CHECK(!basis.control_indices.empty() && entries.size() == width * basis.control_indices.size());
    for (std::size_t d = 0; d < width; ++d) {
        double sum = 0;
        Point3 weighted{};
        for (std::size_t i = 0; i < basis.control_indices.size(); ++i) {
            const auto index = basis.control_indices[i];
            CHECK(index >= 0 && static_cast<std::size_t>(index) < controls.size());
            const double w = entries[i*width+d];
            sum += w;
            for (int xyz = 0; xyz < 3; ++xyz) weighted[xyz] += w * controls[index][xyz];
        }
        CHECK(std::abs(sum - (width == 1 ? 1 : 0)) < 1e-8);
        for (int xyz = 0; xyz < 3; ++xyz) CHECK(std::abs(weighted[xyz] - expected[xyz*width+d]) < 1e-8);
    }
}

/// Checks batched row ordering, derivative layout and deterministic parallel reduction.
///
/// @param[in] surface Surface with fixed control points.
static void check_parallel_mapping(const Surface &surface)
{
    std::vector<Point2> points;
    for (int i = 0; i < 320; ++i)
        points.push_back({0.01 * (i - 120), std::sin(0.1 * i)});
    const auto expected = surface.evaluate_uv(points, EvaluationOrder::second);
    const auto weights = surface.basis_uv(points, EvaluationOrder::second);
    set_max_threads(4);
    const auto actual = surface.evaluate_uv(points, EvaluationOrder::second);
    const auto parallel = surface.basis_uv(points, EvaluationOrder::second);
    // An invalid point in a worker block must surface as the same caller exception.
    auto invalid = points;
    invalid.back()[0] = std::numeric_limits<double>::infinity();
    try {
        (void)surface.evaluate_uv(invalid);
        CHECK(false);
    } catch (const std::invalid_argument &) {}

    set_max_threads(1);
    CHECK(actual.positions == expected.positions && actual.first == expected.first && actual.second == expected.second);
    CHECK(weights.query_point_offsets == parallel.query_point_offsets && weights.control_indices == parallel.control_indices);
    CHECK(weights.value == parallel.value && weights.first == parallel.first && weights.second == parallel.second);
}

/// Verifies patch-frame derivatives, including a query at the fixed chart's north pole.
/// @param[in] mesh Physical control mesh.
static void check_local_frame(const TriangleMesh &mesh)
{
    const auto state = detail::SurfaceBuilder{}.build(mesh, {.influence_count=12});
    const detail::SurfaceMapper mapper;
    const SphereFrame frame{{0,1,0},{0,0,1},{1,0,0}};
    const std::array<Point3,1> north{{{0,0,1}}};
    const auto result = mapper.evaluate_in_chart(state,north,frame,EvaluationOrder::second);
    const auto center = utils::project_to_chart(north.front(),frame);
    constexpr double h = 1e-5;
    for (int a=0; a<2; ++a) {
        auto hi=center, lo=center;
        hi[a]+=h;
        lo[a]-=h;
        const std::array<Point3,2> queries{utils::lift_from_chart(hi,frame),utils::lift_from_chart(lo,frame)};
        const auto pair=mapper.evaluate_in_chart(state,queries,frame,EvaluationOrder::first);
        for (int k=0; k<3; ++k) {
            CHECK(std::abs(result.first[0][k][a]-(pair.positions[0][k]-pair.positions[1][k])/(2*h))<1e-5);
            for (int b=0; b<2; ++b)
                CHECK(std::abs(result.second[0][k][b][a]-(pair.first[0][k][b]-pair.first[1][k][b])/(2*h))<1e-4);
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
    const Surface surface(view(mesh), {.influence_count = 12});
    check_parallel_mapping(surface);
    check_local_frame(mesh);
    const std::array<Point2, 1> uv{{{0.37, -0.51}}};
    const auto sphere = uv_to_reference(uv).positions;
    const auto uv_value = surface.evaluate_uv(uv);
    const auto uv_first = surface.evaluate_uv(uv, EvaluationOrder::first);
    const auto uv_second = surface.evaluate_uv(uv, EvaluationOrder::second);
    const auto &[positions, first, second] = uv_second;
    CHECK(positions.size() == 1 && first.size() == 1 && second.size() == 1);
    CHECK(uv_value.first.empty() && uv_value.second.empty() && uv_first.second.empty());
    CHECK(uv_first.positions == positions && uv_value.positions == positions && uv_first.first == first);
    const std::array<Point3, 1> expected{reference_position(surface.snapshot(), sphere.at(0))};
    check_points(positions, expected, 1e-9);
    const auto ref_value = surface.evaluate_reference(sphere);
    const auto ref_first_order = surface.evaluate_reference(sphere, EvaluationOrder::first);
    const auto ref = surface.evaluate_reference(sphere, EvaluationOrder::second);
    CHECK(ref_value.first.empty() && ref_value.second.empty() && ref_first_order.second.empty());
    CHECK(ref_first_order.positions == ref.positions && ref_value.positions == ref.positions);
    CHECK(ref_first_order.first == ref.first);
    check_points(ref.positions, positions, 1e-10);
    const auto &ref_first = ref.first;
    const auto &ref_second = ref.second;
    CHECK(ref_first.size() == 1 && ref_second.size() == 1);
    std::vector<double> first_flat, second_flat;
    for (int xyz = 0; xyz < 3; ++xyz)
        for (int a = 0; a < 2; ++a) {
            first_flat.push_back(first[0][xyz][a]);
            CHECK(std::abs(first[0][xyz][a] - ref_first[0][xyz][a]) < 1e-8);
            for (int b = 0; b < 2; ++b) {
                second_flat.push_back(second[0][xyz][a][b]);
                CHECK(std::abs(second[0][xyz][a][b] - ref_second[0][xyz][a][b]) < 1e-8);
            }
        }
    for (const auto order : {EvaluationOrder::position, EvaluationOrder::first, EvaluationOrder::second}) {
        const auto uv_basis = surface.basis_uv(uv, order);
        const auto sphere_basis = surface.basis_reference(sphere, order);
        for (const BasisValue &basis : {std::cref(uv_basis), std::cref(sphere_basis)}) {
            check_basis(basis, basis.value, mesh.vertices, 1, positions[0]);
            if (order >= EvaluationOrder::first)
                check_basis(basis, basis.first, mesh.vertices, 2, first_flat);
            else
                CHECK(basis.first.empty());
            if (order == EvaluationOrder::second)
                check_basis(basis, basis.second, mesh.vertices, 4, second_flat);
            else
                CHECK(basis.second.empty());
        }
    }
    const auto empty_basis = surface.basis_reference({}, EvaluationOrder::second);
    CHECK(empty_basis.query_point_offsets == std::vector<std::size_t>{0});
    CHECK(empty_basis.control_indices.empty() && empty_basis.value.empty());
    CHECK(empty_basis.first.empty() && empty_basis.second.empty());

    const double h = 1e-5;
    for (int a = 0; a < 2; ++a) {
        auto plus = uv, minus = uv;
        plus[0][a] += h;
        minus[0][a] -= h;
        const auto p = surface.evaluate_uv(plus, EvaluationOrder::first);
        const auto m = surface.evaluate_uv(minus, EvaluationOrder::first);
        for (int xyz = 0; xyz < 3; ++xyz) {
            CHECK(std::abs((p.positions.at(0)[xyz]-m.positions.at(0)[xyz])/(2*h) - first[0][xyz][a]) < 1e-5);
            for (int b = 0; b < 2; ++b)
                CHECK(std::abs((p.first.at(0)[xyz][b]-m.first.at(0)[xyz][b])/(2*h) - second[0][xyz][b][a]) < 1e-4);
        }
    }
}
