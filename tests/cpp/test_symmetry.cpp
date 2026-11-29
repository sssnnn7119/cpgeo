#include "mesh_fixture.h"

using namespace fixture;

/// Checks reflected pairs or fourfold rotation groups, then compares the committed model with
/// its preview.
///
/// @param[in] mirror True selects reflection. False selects fourfold rotation.
static void check_symmetry(bool mirror)
{
    auto mesh = waisted_mesh();
    // Break both symmetries on one side of the control net.
    for (auto &p : mesh.vertices)
        if (p[0] < 0) p[0] *= 1.15;
    Surface surface(view(mesh), {.influence_count = 8});
    const auto before = surface.snapshot();
    const std::size_t columns = mirror ? 2 : 4;
    const SymmetryRotationalOptions rotation{columns};
    const auto preview = mirror ? surface.symmetry_mirror_preview() : surface.symmetry_rotational_preview(rotation);
    const auto unchanged = surface.snapshot();
    CHECK(unchanged.control_mesh.vertices == before.control_mesh.vertices);
    CHECK(unchanged.control_mesh.triangles == before.control_mesh.triangles);
    CHECK(unchanged.symmetry.control_point_indices == before.symmetry.control_point_indices);
    const auto &map = preview.correspondence;
    CHECK(map.column_count == columns && map.row_count() > 0);
    CHECK(map.row_count() * columns == map.control_point_indices.size());
    for (std::size_t i = 0; i < map.control_point_indices.size(); i += columns) {
        const auto &p = preview.mesh.vertices.at(map.control_point_indices[i]);
        for (std::size_t j = 1; j < columns; ++j) {
            const auto &q = preview.mesh.vertices.at(map.control_point_indices[i+j]);
            CHECK(std::abs(p[2] - q[2]) < 1e-9);
            if (mirror) {
                CHECK(std::abs(p[0]+q[0]) < 1e-9 && std::abs(p[1]-q[1]) < 1e-9);
            } else {
                const double angle = 2*std::numbers::pi*j/columns;
                CHECK(std::abs(q[0] - (p[0]*std::cos(angle)-p[1]*std::sin(angle))) < 1e-9);
                CHECK(std::abs(q[1] - (p[0]*std::sin(angle)+p[1]*std::cos(angle))) < 1e-9);
            }
        }
    }
    if (mirror) surface.symmetry_mirror_apply();
    else surface.symmetry_rotational_apply(rotation);
    const auto applied = surface.snapshot();
    check_points(applied.control_mesh.vertices, preview.mesh.vertices, 1e-10);
    CHECK(applied.symmetry.column_count == columns && applied.symmetry.control_point_indices == map.control_point_indices);
    check_reference_mesh({applied.reference_nodes, applied.control_mesh.triangles});
    CHECK(signed_volume(view(applied.control_mesh)) * signed_volume(view(before.control_mesh)) > 0);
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
