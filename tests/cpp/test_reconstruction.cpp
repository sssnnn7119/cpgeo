#include "mesh_fixture.h"
#include "runtime.h"

using namespace fixture;

/// Checks that reconstruction preserves input winding and the physical positions of fixed
/// controls in the requested order.
///
/// @param[in] p_mesh Triangle mesh in physical space.
static void check_reconstruction(const TriangleMesh &p_mesh)
{
    SurfaceOptions options{.m_influence_count = 8};
    const auto &fixed = options.m_constraints.m_fixed_control_indices = {23, 0, 5};
    CPGEO surface(view(p_mesh), options);
    surface.reconstruct({.m_sampling = {0.35, 1}});
    const auto mapped = surface.fixed_control_indices();
    const auto snapshot = surface.snapshot();
    CHECK(mapped.size() == fixed.size());
    for (std::size_t fixed_point_index = 0; fixed_point_index < fixed.size(); ++fixed_point_index) {
        CHECK(mapped[fixed_point_index] >= 0);
        CHECK(snapshot.m_control_mesh.m_vertices.at(mapped[fixed_point_index]) ==
              p_mesh.m_vertices[fixed[fixed_point_index]]);
    }
    CHECK(snapshot.m_reference_nodes.size() == snapshot.m_control_mesh.m_vertices.size());
    check_reference_mesh({snapshot.m_reference_nodes, snapshot.m_control_mesh.m_topology});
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
    mesh.m_topology.reverse_winding();
    check_reconstruction(mesh);
}
