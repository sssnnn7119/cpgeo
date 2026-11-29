#include "check.h"
#include <cpgeo.h>

// Checks that snapshots taken before and after an update retain independent data after
// surface destruction.
static void test_snapshot_lifetime(void)
{
    /* Outward octahedron. Use an influence count below its six vertices. */
    double vertices[] = {1,0,0, 0,1,0, -1,0,0, 0,-1,0, 0,0,1, 0,0,-1};
    const int32_t triangles[] = {4,0,1, 4,1,2, 4,2,3, 4,3,0, 5,1,0, 5,2,1, 5,3,2, 5,0,3};
    const cpgeo_mesh mesh = {6, vertices, 8, triangles};
    const cpgeo_surface_options options = {3};
    cpgeo_surface *surface = NULL;
    const cpgeo_snapshot *before = NULL, *after = NULL;
    CHECK(cpgeo_surface_create(&mesh, &options, &surface) == CPGEO_OK && surface);
    const double uv_point[2] = {0.2, 0.4};
    double position[3], first[6], second[12], reference[3];
    const cpgeo_evaluation_result value = {position, NULL, NULL};
    const cpgeo_evaluation_result tangent = {position, first, NULL};
    const cpgeo_evaluation_result full = {position, first, second};
    const cpgeo_evaluation_result skipped = {position, NULL, second};
    CHECK(cpgeo_uv_to_reference(uv_point, 1, (cpgeo_evaluation_result){reference, NULL, NULL}) == CPGEO_OK);
    CHECK(cpgeo_surface_evaluate_uv(surface, uv_point, 1, full) == CPGEO_OK);
    CHECK(cpgeo_surface_evaluate_uv(surface, uv_point, 1, tangent) == CPGEO_OK);
    CHECK(cpgeo_surface_evaluate_reference(surface, reference, 1, full) == CPGEO_OK);
    CHECK(cpgeo_surface_evaluate_reference(surface, reference, 1, value) == CPGEO_OK);
    CHECK(cpgeo_surface_evaluate_reference(surface, reference, 1, skipped) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_surface_evaluate_uv(surface, uv_point, 1, skipped) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_surface_evaluate_uv(surface, uv_point, 1, (cpgeo_evaluation_result){first+1,first,NULL})
          == CPGEO_INVALID_ARGUMENT);
    const double north[3] = {0, 0, 1};
    CHECK(cpgeo_surface_evaluate_reference(surface, north, 1, value) == CPGEO_OK);
    CHECK(cpgeo_surface_evaluate_reference(surface, north, 1, tangent) == CPGEO_INVALID_ARGUMENT);
    const cpgeo_basis_order orders[] = {CPGEO_BASIS_VALUE, CPGEO_BASIS_FIRST, CPGEO_BASIS_SECOND};
    for (size_t i = 0; i < 3; ++i) {
        const cpgeo_basis_value *basis = NULL;
        CHECK(cpgeo_surface_basis_uv(surface, uv_point, 1, orders[i], &basis) == CPGEO_OK);
        CHECK(basis && basis->query_count == 1 && basis->nonzero_count > 0);
        CHECK(basis->query_point_offsets[0] == 0 && basis->query_point_offsets[1] == basis->nonzero_count);
        CHECK(basis->control_indices && basis->value);
        CHECK((basis->first != NULL) == (i >= 1) && (basis->second != NULL) == (i == 2));
        cpgeo_basis_value_destroy(basis);
    }
    const cpgeo_basis_value *basis = NULL;
    CHECK(cpgeo_surface_basis_reference(surface, reference, 1, CPGEO_BASIS_SECOND, &basis) == CPGEO_OK);
    CHECK(basis && basis->value && basis->first && basis->second);
    cpgeo_basis_value_destroy(basis);
    basis = NULL;
    CHECK(cpgeo_surface_basis_reference(surface, north, 1, CPGEO_BASIS_FIRST, &basis) == CPGEO_INVALID_ARGUMENT);
    CHECK(basis == NULL);
    CHECK(cpgeo_surface_basis_uv(surface, uv_point, 1, (cpgeo_basis_order)3, &basis) == CPGEO_INVALID_ARGUMENT);
    CHECK(basis == NULL);
    CHECK(cpgeo_surface_basis_uv(surface, NULL, 0, (cpgeo_basis_order)-1, &basis) == CPGEO_INVALID_ARGUMENT);
    CHECK(basis == NULL);
    CHECK(cpgeo_snapshot_create(surface, &before) == CPGEO_OK && before);
    const cpgeo_snapshot *failed = before;
    CHECK(cpgeo_snapshot_create(NULL, &failed) == CPGEO_INVALID_ARGUMENT && failed == NULL);
    vertices[0] = 1.25;
    CHECK(cpgeo_surface_set_control_points(surface, vertices, 5) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_snapshot_create(surface, &after) == CPGEO_OK && after);
    CHECK(after->control_mesh.vertices[0] == 1.0);
    cpgeo_snapshot_destroy(after);
    CHECK(cpgeo_surface_set_control_points(surface, vertices, 6) == CPGEO_OK);
    CHECK(cpgeo_snapshot_create(surface, &after) == CPGEO_OK && after);
    const cpgeo_mesh open = {6,vertices,7,triangles};
    CHECK(cpgeo_surface_replace_control_mesh(surface,&open) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_surface_replace_control_mesh(surface,&mesh) == CPGEO_OK);
    const cpgeo_basis_value *persistent = NULL;
    CHECK(cpgeo_surface_basis_uv(surface,uv_point,1,CPGEO_BASIS_SECOND,&persistent) == CPGEO_OK);
    cpgeo_surface_destroy(surface);
    CHECK(persistent->query_count == 1 && persistent->nonzero_count > 0);
    double sum = 0;
    for (size_t i = 0; i < persistent->nonzero_count; ++i) sum += persistent->value[i];
    CHECK(sum > 0.999999999 && sum < 1.000000001);
    cpgeo_basis_value_destroy(persistent);
    CHECK(before->control_mesh.vertex_count == 6 && before->control_mesh.vertices[0] == 1.0);
    CHECK(after->control_mesh.vertices[0] == 1.25);
    for (size_t i = 0; i < 18; ++i) CHECK(after->reference_nodes[i] == before->reference_nodes[i]);
    cpgeo_snapshot_destroy(before);
    cpgeo_snapshot_destroy(after);
}

// Checks the empty projection batch and the error returned for a north-pole query.
static void test_projection_arguments(void)
{
    const double north[] = {0, 0, 1};
    double uv[2];
    CHECK(cpgeo_reference_to_uv(NULL, 0, NULL) == CPGEO_OK);
    CHECK(cpgeo_reference_to_uv(north, 1, uv) == CPGEO_INVALID_ARGUMENT);
}

// Checks ABI version, snapshot ownership, argument errors, and destruction of null
// handles.
int main(void)
{
    CHECK(cpgeo_abi_version() == CPGEO_ABI_VERSION);
    CHECK(cpgeo_set_max_threads(1) == CPGEO_OK);
    test_snapshot_lifetime();
    test_projection_arguments();
    cpgeo_surface_destroy(NULL);
    cpgeo_snapshot_destroy(NULL);
    cpgeo_mesh_destroy(NULL);
    cpgeo_symmetric_mesh_destroy(NULL);
    cpgeo_basis_value_destroy(NULL);
    cpgeo_spline_fit_destroy(NULL);
    return 0;
}
