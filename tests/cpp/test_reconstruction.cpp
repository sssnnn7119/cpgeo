#include "mesh_fixture.h"
#include "runtime.h"

using namespace fixture;

/// Checks that reconstruction preserves input winding and the physical positions of fixed
/// controls in the requested order.
///
/// @param[in] p_mesh Triangle mesh in physical space.
static void check_reconstruction(const TriangleMesh &p_mesh)
{
    Surface surface(view(p_mesh), {.m_influence_count = 8});
    const std::array<Index, 3> fixed{23, 0, 5};
    const auto mapped = surface.reconstruct({.m_sampling = {0.35, 1}}, fixed);
    const auto snapshot = surface.snapshot();
    CHECK(mapped.size() == fixed.size());
    for (std::size_t fixed_point_index = 0; fixed_point_index < fixed.size(); ++fixed_point_index) {
        CHECK(mapped[fixed_point_index] >= 0);
        CHECK(snapshot.m_control_mesh.m_vertices.at(mapped[fixed_point_index]) ==
              p_mesh.m_vertices[fixed[fixed_point_index]]);
    }
    CHECK(snapshot.m_reference_nodes.size() == snapshot.m_control_mesh.m_vertices.size());
    check_reference_mesh({snapshot.m_reference_nodes, snapshot.m_control_mesh.m_triangles});
    CHECK(signed_volume(view(p_mesh)) * signed_volume(view(snapshot.m_control_mesh)) > 0);
}

/// Checks fixed-control correspondence and physical orientation for both input windings.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    set_max_threads(2);
    auto mesh = waisted_mesh();
    check_reconstruction(mesh);
    for (auto &triangle : mesh.m_triangles) std::swap(triangle[1], triangle[2]);
    check_reconstruction(mesh);
}
