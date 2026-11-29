#include "mesh_fixture.h"
#include "runtime.h"
#include <stdexcept>

using namespace fixture;

/// Checks reference coverage, support radii, and state preservation across a coordinate update
/// and a rejected mesh replacement.
///
/// @param[in] mesh Triangle mesh in physical space.
static void check_construction(const TriangleMesh &mesh)
{
    Surface surface(view(mesh), {.influence_count = 8});
    const auto before = surface.snapshot();
    CHECK(before.control_mesh.vertices == mesh.vertices);
    CHECK(before.control_mesh.triangles == mesh.triangles);
    CHECK(before.reference_nodes.size() == mesh.vertices.size());
    check_reference_mesh({before.reference_nodes, before.control_mesh.triangles});
    CHECK(signed_volume(view(mesh)) * signed_volume(view(before.control_mesh)) > 0);
    CHECK(before.thresholds.size() == before.reference_nodes.size());
    for (std::size_t i = 0; i < before.reference_nodes.size(); ++i) {
        const auto &p = before.reference_nodes[i];
        std::vector<double> distances;
        for (std::size_t j = 0; j < before.reference_nodes.size(); ++j) {
            if (i == j) continue;
            const auto &q = before.reference_nodes[j];
            distances.push_back(std::hypot(p[0]-q[0], p[1]-q[1], p[2]-q[2]));
        }
        std::sort(distances.begin(), distances.end());
        CHECK(std::abs(before.thresholds[i] - distances.at(7)) < 1e-10);
    }

    auto controls = mesh.vertices;
    for (auto &p : controls) p[0] += 0.75;
    surface.set_control_points(controls);
    const auto moved = surface.snapshot();
    CHECK(moved.control_mesh.vertices == controls && before.control_mesh.vertices == mesh.vertices);
    CHECK(moved.reference_nodes == before.reference_nodes && moved.thresholds == before.thresholds);
    auto open = mesh;
    open.triangles.pop_back();
    try {
        surface.replace_control_mesh(view(open));
        CHECK(false);
    } catch (const std::invalid_argument &) {}
    const auto after = surface.snapshot();
    CHECK(after.control_mesh.vertices == controls && after.control_mesh.triangles == moved.control_mesh.triangles);
    CHECK(after.reference_nodes == moved.reference_nodes && after.thresholds == moved.thresholds);
}

/// Checks that both input windings survive parameterization and failed model replacement.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    set_max_threads(1);
    auto mesh = waisted_mesh();
    check_construction(mesh);
    for (auto &t : mesh.triangles) std::swap(t[1], t[2]);
    check_construction(mesh);
}
