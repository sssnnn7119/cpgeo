#include "mesh_fixture.h"

/// Checks outward winding and single sphere coverage for both integration-test mesh sizes.
///
/// @return Zero when all acceptance checks pass.
int main()
{
    for (const auto &physical : {fixture::waisted_mesh(), fixture::waisted_mesh(11, 24)}) {
        CHECK(fixture::signed_volume(fixture::view(physical)) > 0);
        auto sphere = physical;
        for (auto &sphere_vertex : sphere.m_vertices) {
            const double length = std::sqrt(fixture::dot_product(sphere_vertex, sphere_vertex));
            for (auto &coordinate : sphere_vertex) coordinate /= length;
        }
        fixture::check_reference_mesh(fixture::view(sphere));
    }
}
