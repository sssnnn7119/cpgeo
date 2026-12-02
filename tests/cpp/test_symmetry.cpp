#include "mesh_fixture.h"
#include "utils/triangulation.h"

using namespace fixture;

/// Verifies shared transforms for every action, closed topology and atomic publication.
/// @param[in] p_group Mirror, cyclic or combined finite group.
/// @param[in] p_expected_count Number of distinct homogeneous transformations.
static void check_symmetry(const SymmetryGroup &p_group, const std::size_t p_expected_count)
{
    auto mesh = waisted_mesh();
    for (auto &point : mesh.m_vertices)
        if (point[0] < 0)
            point[0] *= 1.15;
    Surface surface(view(mesh), {.m_influence_count = 8});
    const auto before = surface.snapshot();
    const auto result = surface.symmetry_preview(p_group);
    auto optimized = result.m_mesh.m_topology;
    utils::optimize_edge_flips(result.m_mesh.m_vertices, optimized, 10000, {}, 0,
        {p_group.m_min_triangle_angle_degrees * std::numbers::pi / 180.,
         std::cos(p_group.m_max_normal_angle_degrees * std::numbers::pi / 180.), p_group.m_spacing});
    CHECK(std::ranges::equal(optimized.triangles(), result.m_mesh.m_topology.triangles()));
    CHECK(surface.snapshot().m_control_mesh.m_vertices == before.m_control_mesh.m_vertices);
    const auto &mapping = result.m_correspondence;
    CHECK(mapping.m_transforms.size() == p_expected_count);
    std::vector<bool> covered(result.m_mesh.m_vertices.size());
    for (const auto &[primary, image, transform] : mapping.m_relations)
    {
        const auto &matrix = mapping.m_transforms.at(transform);
        const auto &point = result.m_mesh.m_vertices.at(primary);
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const auto offset = 4 * axis;
            const double value = matrix[offset] * point[0] + matrix[offset + 1] * point[1] +
                                 matrix[offset + 2] * point[2] + matrix[offset + 3];
            CHECK(std::abs(value - result.m_mesh.m_vertices.at(image)[axis]) < 1e-9);
        }
        CHECK(matrix[12] == 0 && matrix[13] == 0 && matrix[14] == 0 && matrix[15] == 1);
        CHECK(!covered.at(image));
        covered.at(image) = true;
    }
    CHECK(std::ranges::find(covered, false) == covered.end());
    surface.symmetry_apply(p_group);
    const auto after = surface.snapshot();
    CHECK(after.m_symmetry.m_relations == mapping.m_relations);
    CHECK(after.m_symmetry.m_transforms == mapping.m_transforms);
    CHECK(after.m_control_mesh.m_vertices == result.m_mesh.m_vertices);
    check_reference_mesh({after.m_reference_nodes, after.m_control_mesh.m_topology});
    CHECK(signed_volume(view(after.m_control_mesh)) * signed_volume(view(before.m_control_mesh)) > 0);
}

/// Exercises single and combined symmetry through the common kernel entry point.
int main()
{
    const AffineTransform mirror{-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    const AffineTransform rotate{0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0};
    const AffineTransform oblique{0, -1, 0, .2, -1, 0, 0, .2, 0, 0, 1, 0};
    check_symmetry({{mirror}, .35}, 2);
    check_symmetry({{oblique}, .35}, 2);
    check_symmetry({{rotate}, .35}, 4);
    check_symmetry({{mirror, rotate}, .35}, 8);
    const AffineTransform horizontal_mirror{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0};
    check_symmetry({{mirror, horizontal_mirror, rotate}, .35}, 16);
    const AffineTransform half_turn{1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0};
    check_symmetry({{half_turn, rotate}, .35}, 8);
}
