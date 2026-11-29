#include "mesh_fixture.h"

using namespace fixture;

/// Checks reflected pairs or fourfold rotation groups, then compares the committed model with
/// its preview.
///
/// @param[in] p_mirror True selects reflection. False selects fourfold rotation.
static void check_symmetry(bool p_mirror)
{
    auto mesh = waisted_mesh();
    // Break both symmetries on one side of the control net.
    for (auto &source_point : mesh.m_vertices)
        if (source_point[0] < 0) source_point[0] *= 1.15;
    Surface surface(view(mesh), {.m_influence_count = 8});
    const auto before = surface.snapshot();
    const std::size_t columns = p_mirror ? 2 : 4;
    const SymmetryRotationalOptions rotation{columns};
    const auto preview = p_mirror ? surface.symmetry_mirror_preview() : surface.symmetry_rotational_preview(rotation);
    const auto unchanged = surface.snapshot();
    CHECK(unchanged.m_control_mesh.m_vertices == before.m_control_mesh.m_vertices);
    CHECK(unchanged.m_control_mesh.m_triangles == before.m_control_mesh.m_triangles);
    CHECK(unchanged.m_symmetry.m_control_point_indices == before.m_symmetry.m_control_point_indices);
    const auto &symmetry_map = preview.m_correspondence;
    CHECK(symmetry_map.m_column_count == columns && symmetry_map.row_count() > 0);
    CHECK(symmetry_map.row_count() * columns == symmetry_map.m_control_point_indices.size());
    for (std::size_t group_offset = 0; group_offset < symmetry_map.m_control_point_indices.size();
         group_offset += columns) {
        const auto &source_point = preview.m_mesh.m_vertices.at(symmetry_map.m_control_point_indices[group_offset]);
        for (std::size_t copy_index = 1; copy_index < columns; ++copy_index) {
            const auto &symmetric_point =
                preview.m_mesh.m_vertices.at(symmetry_map.m_control_point_indices[group_offset + copy_index]);
            CHECK(std::abs(source_point[2] - symmetric_point[2]) < 1e-9);
            if (p_mirror) {
                CHECK(std::abs(source_point[0] + symmetric_point[0]) < 1e-9 &&
                      std::abs(source_point[1] - symmetric_point[1]) < 1e-9);
            } else {
                const double angle = 2*std::numbers::pi*copy_index/columns;
                CHECK(std::abs(symmetric_point[0] -
                               (source_point[0] * std::cos(angle) - source_point[1] * std::sin(angle))) < 1e-9);
                CHECK(std::abs(symmetric_point[1] -
                               (source_point[0] * std::sin(angle) + source_point[1] * std::cos(angle))) < 1e-9);
            }
        }
    }
    if (p_mirror) surface.symmetry_mirror_apply();
    else surface.symmetry_rotational_apply(rotation);
    const auto applied = surface.snapshot();
    check_points(applied.m_control_mesh.m_vertices, preview.m_mesh.m_vertices, 1e-10);
    CHECK(applied.m_symmetry.m_column_count == columns &&
          applied.m_symmetry.m_control_point_indices == symmetry_map.m_control_point_indices);
    check_reference_mesh({applied.m_reference_nodes, applied.m_control_mesh.m_triangles});
    CHECK(signed_volume(view(applied.m_control_mesh)) * signed_volume(view(before.m_control_mesh)) > 0);
}

/// Checks preview and commit for reflection and fourfold rotation on an asymmetric control
/// mesh.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    check_symmetry(true);
    check_symmetry(false);
}
