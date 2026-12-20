#include "check.h"
#include <cpgeo.h>
#include <string.h>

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
    size_t fixed_count = 1;
    CHECK(cpgeo_surface_fixed_control_indices(surface, NULL, 0, &fixed_count) == CPGEO_OK && fixed_count == 0);
    cpgeo_symmetry_group group = CPGEO_SYMMETRY_GROUP_INIT;
    const double reflection[12] = {-1,0,0,-0.5, 0,1,0,0, 0,0,1,0};
    group.m_generators = reflection;
    group.m_generator_count = 1;
    const int32_t fixed_primary = 0;
    group.m_fixed_control_indices = &fixed_primary;
    group.m_fixed_count = 1;
    const cpgeo_symmetric_mesh *candidate = NULL;
    CHECK(cpgeo_surface_symmetry_preview(surface, &group, &candidate) == CPGEO_OK);
    CHECK(candidate->m_mesh.m_vertex_count == 10 && candidate->m_correspondence.m_transform_count == 2);
    CHECK(candidate->m_correspondence.m_relation_count == 10 && candidate->m_correspondence.m_fixed_count == 2);
    /* The reflection follows the identity at a stride of 12 doubles. */
    for (size_t i = 0; i < 12; ++i)
        CHECK(candidate->m_correspondence.m_transforms[12 + i] == reflection[i]);
    cpgeo_symmetric_mesh_destroy(candidate);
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
    for (size_t order_index = 0; order_index < 3; ++order_index) {
        const cpgeo_basis_value *basis = NULL;
        CHECK(cpgeo_surface_basis_uv(surface, uv_point, 1, orders[order_index], &basis) == CPGEO_OK);
        CHECK(basis && basis->m_query_count == 1 && basis->m_nonzero_count > 0);
        CHECK(basis->m_query_point_offsets[0] == 0 && basis->m_query_point_offsets[1] == basis->m_nonzero_count);
        CHECK(basis->m_control_indices && basis->m_value);
        CHECK((basis->m_first != NULL) == (order_index >= 1) && (basis->m_second != NULL) == (order_index == 2));
        cpgeo_basis_value_destroy(basis);
    }
    const cpgeo_basis_value *basis = NULL;
    CHECK(cpgeo_surface_basis_reference(surface, reference, 1, CPGEO_BASIS_SECOND, &basis) == CPGEO_OK);
    CHECK(basis && basis->m_value && basis->m_first && basis->m_second);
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
    CHECK(cpgeo_surface_set_control_points(surface, vertices, 5, false) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_snapshot_create(surface, &after) == CPGEO_OK && after);
    CHECK(after->m_control_mesh.m_vertices[0] == 1.0);
    cpgeo_snapshot_destroy(after);
    CHECK(cpgeo_surface_set_control_points(surface, vertices, 6, false) == CPGEO_OK);
    CHECK(cpgeo_snapshot_create(surface, &after) == CPGEO_OK && after);
    const cpgeo_basis_value *persistent = NULL;
    CHECK(cpgeo_surface_basis_uv(surface,uv_point,1,CPGEO_BASIS_SECOND,&persistent) == CPGEO_OK);
    const cpgeo_html *html = NULL;
    CHECK(cpgeo_surface_export_html(NULL, &html) == CPGEO_INVALID_ARGUMENT && html == NULL);
    CHECK(cpgeo_surface_export_html(surface, &html) == CPGEO_OK && html);
    const cpgeo_buffer *archive = NULL;
    CHECK(cpgeo_surface_serialize(NULL, &archive) == CPGEO_INVALID_ARGUMENT && archive == NULL);
    CHECK(cpgeo_surface_serialize(surface, NULL) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_surface_save(surface, NULL) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_surface_export_step(surface, NULL, NULL) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_surface_export_step(surface, "", NULL) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_surface_serialize(surface, &archive) == CPGEO_OK && archive);
    cpgeo_surface_destroy(surface);
    CHECK(archive->m_size > 0 && archive->m_data);
    cpgeo_surface *restored = NULL;
    CHECK(cpgeo_surface_load(NULL, &restored) == CPGEO_INVALID_ARGUMENT && !restored);
    CHECK(cpgeo_surface_deserialize(NULL, 1, &restored) == CPGEO_INVALID_ARGUMENT && !restored);
    CHECK(cpgeo_surface_deserialize(archive->m_data, 1, &restored) == CPGEO_INVALID_ARGUMENT && !restored);
    CHECK(cpgeo_surface_deserialize(archive->m_data, archive->m_size, &restored) == CPGEO_OK && restored);
    cpgeo_buffer_destroy(archive);
    const cpgeo_snapshot *loaded = NULL;
    CHECK(cpgeo_snapshot_create(restored, &loaded) == CPGEO_OK && loaded);
    CHECK(memcmp(loaded->m_control_mesh.m_vertices, vertices, sizeof(vertices)) == 0);
    cpgeo_snapshot_destroy(loaded);
    cpgeo_surface_destroy(restored);
    CHECK(html->m_size >= 15 && memcmp(html->m_data, "<!doctype html>", 15) == 0);
    cpgeo_html_destroy(html);
    CHECK(persistent->m_query_count == 1 && persistent->m_nonzero_count > 0);
    double sum = 0;
    for (size_t entry_index = 0; entry_index < persistent->m_nonzero_count; ++entry_index)
        sum += persistent->m_value[entry_index];
    CHECK(sum > 0.999999999 && sum < 1.000000001);
    cpgeo_basis_value_destroy(persistent);
    CHECK(before->m_control_mesh.m_vertex_count == 6 && before->m_control_mesh.m_vertices[0] == 1.0);
    CHECK(after->m_control_mesh.m_vertices[0] == 1.25);
    for (size_t coordinate_index = 0; coordinate_index < 18; ++coordinate_index)
        CHECK(after->m_reference_nodes[coordinate_index] == before->m_reference_nodes[coordinate_index]);
    cpgeo_snapshot_destroy(before);
    cpgeo_snapshot_destroy(after);
}

// Checks the empty projection batch and the error returned for a north-pole query.
static void test_projection_arguments(void)
{
    const double north[] = {0, 0, 1};
    double uv_points[2];
    CHECK(cpgeo_reference_to_uv(NULL, 0, NULL) == CPGEO_OK);
    CHECK(cpgeo_reference_to_uv(north, 1, uv_points) == CPGEO_INVALID_ARGUMENT);
}

/// Checks C99 axis helpers, finite input validation and caller-owned output buffers.
static void test_symmetry_generators(void)
{
    double matrix[12];
    CHECK(cpgeo_symmetry_mirror_axis(CPGEO_AXIS_Z, 40., matrix) == CPGEO_OK);
    CHECK(matrix[10] == -1. && matrix[11] == 80.);
    CHECK(cpgeo_symmetry_mirror_axis((cpgeo_axis)3, 0., matrix) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_symmetry_mirror_axis(CPGEO_AXIS_X, 0., NULL) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_symmetry_rotation_axis(CPGEO_AXIS_Z, NULL, 2, matrix) == CPGEO_OK);
    CHECK(matrix[0] == -1. && matrix[5] == -1. && matrix[10] == 1.);
    const double direction[3] = {0., 0., 0.};
    CHECK(cpgeo_symmetry_mirror_plane(direction, 0., matrix) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_symmetry_rotation(direction, NULL, 4, matrix) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_symmetry_rotation_axis(CPGEO_AXIS_X, NULL, 1, matrix) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_symmetry_rotation(NULL, NULL, 4, matrix) == CPGEO_INVALID_ARGUMENT);
}

// Checks ABI version, snapshot ownership, argument errors, and destruction of null
// handles.
int main(void)
{
    CHECK(cpgeo_abi_version() == CPGEO_ABI_VERSION);
    CHECK(cpgeo_set_max_threads(1) == CPGEO_OK);
    test_snapshot_lifetime();
    test_projection_arguments();
    test_symmetry_generators();
    const cpgeo_spline_fit empty_fit = {0};
    CHECK(cpgeo_surface_export_step(NULL, "empty.stp", NULL) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_spline_fit_write_step(NULL, "empty.stp") == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_spline_fit_write_step(&empty_fit, NULL) == CPGEO_INVALID_ARGUMENT);
    CHECK(cpgeo_spline_fit_write_step(&empty_fit, "empty.stp") == CPGEO_INVALID_ARGUMENT);
    cpgeo_surface_destroy(NULL);
    cpgeo_snapshot_destroy(NULL);
    cpgeo_html_destroy(NULL);
    cpgeo_buffer_destroy(NULL);
    cpgeo_mesh_destroy(NULL);
    cpgeo_symmetric_mesh_destroy(NULL);
    cpgeo_basis_value_destroy(NULL);
    cpgeo_spline_fit_destroy(NULL);
    return 0;
}
