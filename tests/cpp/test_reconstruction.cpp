#include "mesh_fixture.h"
#include "runtime.h"

using namespace fixture;

/// Checks that reconstruction preserves input winding and the physical positions of fixed
/// controls in the requested order.
///
/// @param[in] mesh Triangle mesh in physical space.
static void check_reconstruction(const TriangleMesh &mesh)
{
    Surface surface(view(mesh), {.influence_count = 8});
    const std::array<Index, 3> fixed{23, 0, 5};
    const auto mapped = surface.reconstruct({.sampling = {0.35, 1}}, fixed);
    const auto snapshot = surface.snapshot();
    CHECK(mapped.size() == fixed.size());
    for (std::size_t i = 0; i < fixed.size(); ++i) {
        CHECK(mapped[i] >= 0);
        CHECK(snapshot.control_mesh.vertices.at(mapped[i]) == mesh.vertices[fixed[i]]);
    }
    CHECK(snapshot.reference_nodes.size() == snapshot.control_mesh.vertices.size());
    check_reference_mesh({snapshot.reference_nodes, snapshot.control_mesh.triangles});
    CHECK(signed_volume(view(mesh)) * signed_volume(view(snapshot.control_mesh)) > 0);
}

/// Checks fixed-control correspondence and physical orientation for both input windings.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    set_max_threads(2);
    auto mesh = waisted_mesh();
    check_reconstruction(mesh);
    for (auto &t : mesh.triangles) std::swap(t[1], t[2]);
    check_reconstruction(mesh);
}
