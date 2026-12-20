"""Generated from include/cpgeo.h by tools/generate_bindings.py."""

from ctypes import (
    POINTER,
    Structure,
    c_bool,
    c_char_p,
    c_double,
    c_int,
    c_int32,
    c_size_t,
    c_uint,
)

uint32_t = c_uint


class struct_cpgeo_surface(Structure):
    pass


cpgeo_surface = struct_cpgeo_surface
enum_cpgeo_status = c_int
CPGEO_OK = 0
CPGEO_INVALID_ARGUMENT = 1
CPGEO_NUMERICAL_FAILURE = 2
CPGEO_OUT_OF_MEMORY = 3
CPGEO_BACKEND_UNAVAILABLE = 4
CPGEO_IO_ERROR = 5
CPGEO_INTERNAL_ERROR = 6
cpgeo_status = enum_cpgeo_status


class struct_cpgeo_symmetry_group(Structure):
    pass


class struct_cpgeo_symmetry_map(Structure):
    pass


class struct_cpgeo_surface_options(Structure):
    pass


struct_cpgeo_surface_options._fields_ = [
    ("m_influence_count", c_size_t),
    ("m_constraints", POINTER(struct_cpgeo_symmetry_group)),
    ("m_restored_map", POINTER(struct_cpgeo_symmetry_map)),
]
cpgeo_surface_options = struct_cpgeo_surface_options


class struct_cpgeo_sampling_options(Structure):
    pass


struct_cpgeo_sampling_options._fields_ = [
    ("m_seed_size", c_double),
    ("m_smoothing_sweeps", c_size_t),
]
cpgeo_sampling_options = struct_cpgeo_sampling_options


class struct_cpgeo_reconstruction_options(Structure):
    pass


struct_cpgeo_reconstruction_options._fields_ = [
    ("m_sampling", cpgeo_sampling_options),
    ("m_fit_controls", c_int32),
    ("m_matching_alpha", c_double),
]
cpgeo_reconstruction_options = struct_cpgeo_reconstruction_options


class struct_cpgeo_fit_options(Structure):
    pass


struct_cpgeo_fit_options._fields_ = [
    ("m_tolerance", c_double),
    ("m_max_spans", c_size_t),
    ("m_target_nodes", c_size_t),
]
cpgeo_fit_options = struct_cpgeo_fit_options
enum_cpgeo_axis = c_int
CPGEO_AXIS_X = 0
CPGEO_AXIS_Y = 1
CPGEO_AXIS_Z = 2
cpgeo_axis = enum_cpgeo_axis
struct_cpgeo_symmetry_group._fields_ = [
    ("m_generators", POINTER(c_double)),
    ("m_generator_count", c_size_t),
    ("m_spacing", c_double),
    ("m_fixed_control_indices", POINTER(c_int32)),
    ("m_fixed_count", c_size_t),
    ("m_primary_direction", c_double * 3),
    ("m_min_triangle_angle_degrees", c_double),
    ("m_max_normal_angle_degrees", c_double),
]
cpgeo_symmetry_group = struct_cpgeo_symmetry_group


class struct_cpgeo_mesh(Structure):
    pass


struct_cpgeo_mesh._fields_ = [
    ("m_vertex_count", c_size_t),
    ("m_vertices", POINTER(c_double)),
    ("m_triangle_count", c_size_t),
    ("m_triangles", POINTER(c_int32)),
]
cpgeo_mesh = struct_cpgeo_mesh
struct_cpgeo_symmetry_map._fields_ = [
    ("m_relation_count", c_size_t),
    ("m_relations", POINTER(c_int32)),
    ("m_transform_count", c_size_t),
    ("m_transforms", POINTER(c_double)),
    ("m_fixed_count", c_size_t),
]
cpgeo_symmetry_map = struct_cpgeo_symmetry_map


class struct_cpgeo_snapshot(Structure):
    pass


struct_cpgeo_snapshot._fields_ = [
    ("m_control_mesh", cpgeo_mesh),
    ("m_reference_nodes", POINTER(c_double)),
    ("m_thresholds", POINTER(c_double)),
    ("m_symmetry", cpgeo_symmetry_map),
    ("m_options", cpgeo_surface_options),
]
cpgeo_snapshot = struct_cpgeo_snapshot


class struct_cpgeo_buffer(Structure):
    pass


struct_cpgeo_buffer._fields_ = [("m_size", c_size_t), ("m_data", POINTER(None))]
cpgeo_buffer = struct_cpgeo_buffer


class struct_cpgeo_html(Structure):
    pass


struct_cpgeo_html._fields_ = [("m_size", c_size_t), ("m_data", POINTER(None))]
cpgeo_html = struct_cpgeo_html


class struct_cpgeo_evaluation_result(Structure):
    pass


struct_cpgeo_evaluation_result._fields_ = [
    ("m_positions", POINTER(c_double)),
    ("m_first", POINTER(c_double)),
    ("m_second", POINTER(c_double)),
]
cpgeo_evaluation_result = struct_cpgeo_evaluation_result
enum_cpgeo_basis_order = c_int
CPGEO_BASIS_VALUE = 0
CPGEO_BASIS_FIRST = 1
CPGEO_BASIS_SECOND = 2
cpgeo_basis_order = enum_cpgeo_basis_order


class struct_cpgeo_basis_value(Structure):
    pass


struct_cpgeo_basis_value._fields_ = [
    ("m_query_count", c_size_t),
    ("m_nonzero_count", c_size_t),
    ("m_query_point_offsets", POINTER(c_size_t)),
    ("m_control_indices", POINTER(c_int32)),
    ("m_value", POINTER(c_double)),
    ("m_first", POINTER(c_double)),
    ("m_second", POINTER(c_double)),
]
cpgeo_basis_value = struct_cpgeo_basis_value


class struct_cpgeo_symmetric_mesh(Structure):
    pass


struct_cpgeo_symmetric_mesh._fields_ = [
    ("m_mesh", cpgeo_mesh),
    ("m_correspondence", cpgeo_symmetry_map),
]
cpgeo_symmetric_mesh = struct_cpgeo_symmetric_mesh


class struct_cpgeo_spline_patch(Structure):
    pass


struct_cpgeo_spline_patch._fields_ = [
    ("m_u_break_count", c_size_t),
    ("m_u_breaks", POINTER(c_double)),
    ("m_v_break_count", c_size_t),
    ("m_v_breaks", POINTER(c_double)),
    ("m_poles", POINTER(c_double)),
    ("m_root_face", c_int32),
    ("m_bounds", c_double * 4),
    ("m_source_node_count", c_size_t),
]
cpgeo_spline_patch = struct_cpgeo_spline_patch


class struct_cpgeo_axial_chart(Structure):
    pass


struct_cpgeo_axial_chart._fields_ = [
    ("m_north", c_double * 3),
    ("m_tangent", c_double * 3),
    ("m_bitangent", c_double * 3),
    ("m_inverse_pole", c_double),
    ("m_north_radius", c_double),
    ("m_south_radius", c_double),
]
cpgeo_axial_chart = struct_cpgeo_axial_chart


class struct_cpgeo_spline_fit(Structure):
    pass


struct_cpgeo_spline_fit._fields_ = [
    ("m_patch_count", c_size_t),
    ("m_patches", POINTER(cpgeo_spline_patch)),
    ("m_chart", POINTER(cpgeo_axial_chart)),
    ("m_max_error", c_double),
    ("m_rms_error", c_double),
    ("m_max_seam_angle_deg", c_double),
]
cpgeo_spline_fit = struct_cpgeo_spline_fit
CPGEO_ABI_VERSION = 2
cpgeo_surface = struct_cpgeo_surface
cpgeo_symmetry_group = struct_cpgeo_symmetry_group
cpgeo_symmetry_map = struct_cpgeo_symmetry_map
cpgeo_surface_options = struct_cpgeo_surface_options
cpgeo_sampling_options = struct_cpgeo_sampling_options
cpgeo_reconstruction_options = struct_cpgeo_reconstruction_options
cpgeo_fit_options = struct_cpgeo_fit_options
cpgeo_mesh = struct_cpgeo_mesh
cpgeo_snapshot = struct_cpgeo_snapshot
cpgeo_buffer = struct_cpgeo_buffer
cpgeo_html = struct_cpgeo_html
cpgeo_evaluation_result = struct_cpgeo_evaluation_result
cpgeo_basis_value = struct_cpgeo_basis_value
cpgeo_symmetric_mesh = struct_cpgeo_symmetric_mesh
cpgeo_spline_patch = struct_cpgeo_spline_patch
cpgeo_axial_chart = struct_cpgeo_axial_chart
cpgeo_spline_fit = struct_cpgeo_spline_fit


def bind(library, check_status):
    """Declare CPGEO functions on a loaded ctypes.CDLL."""
    library.cpgeo_abi_version.argtypes = []
    library.cpgeo_abi_version.restype = uint32_t
    library.cpgeo_set_max_threads.argtypes = [c_size_t]
    library.cpgeo_set_max_threads.restype = cpgeo_status
    library.cpgeo_set_max_threads.errcheck = check_status
    library.cpgeo_get_max_threads.argtypes = [POINTER(c_size_t)]
    library.cpgeo_get_max_threads.restype = cpgeo_status
    library.cpgeo_get_max_threads.errcheck = check_status
    library.cpgeo_surface_create.argtypes = [
        POINTER(cpgeo_mesh),
        POINTER(cpgeo_surface_options),
        POINTER(POINTER(cpgeo_surface)),
    ]
    library.cpgeo_surface_create.restype = cpgeo_status
    library.cpgeo_surface_create.errcheck = check_status
    library.cpgeo_surface_create_with_reference.argtypes = [
        POINTER(cpgeo_mesh),
        POINTER(cpgeo_surface_options),
        POINTER(c_double),
        POINTER(POINTER(cpgeo_surface)),
    ]
    library.cpgeo_surface_create_with_reference.restype = cpgeo_status
    library.cpgeo_surface_create_with_reference.errcheck = check_status
    library.cpgeo_surface_save.argtypes = [POINTER(cpgeo_surface), c_char_p]
    library.cpgeo_surface_save.restype = cpgeo_status
    library.cpgeo_surface_save.errcheck = check_status
    library.cpgeo_surface_load.argtypes = [c_char_p, POINTER(POINTER(cpgeo_surface))]
    library.cpgeo_surface_load.restype = cpgeo_status
    library.cpgeo_surface_load.errcheck = check_status
    library.cpgeo_surface_serialize.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(POINTER(cpgeo_buffer)),
    ]
    library.cpgeo_surface_serialize.restype = cpgeo_status
    library.cpgeo_surface_serialize.errcheck = check_status
    library.cpgeo_surface_deserialize.argtypes = [
        POINTER(None),
        c_size_t,
        POINTER(POINTER(cpgeo_surface)),
    ]
    library.cpgeo_surface_deserialize.restype = cpgeo_status
    library.cpgeo_surface_deserialize.errcheck = check_status
    library.cpgeo_buffer_destroy.argtypes = [POINTER(cpgeo_buffer)]
    library.cpgeo_buffer_destroy.restype = None
    library.cpgeo_surface_destroy.argtypes = [POINTER(cpgeo_surface)]
    library.cpgeo_surface_destroy.restype = None
    library.cpgeo_snapshot_create.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(POINTER(cpgeo_snapshot)),
    ]
    library.cpgeo_snapshot_create.restype = cpgeo_status
    library.cpgeo_snapshot_create.errcheck = check_status
    library.cpgeo_snapshot_destroy.argtypes = [POINTER(cpgeo_snapshot)]
    library.cpgeo_snapshot_destroy.restype = None
    library.cpgeo_surface_export_html.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(POINTER(cpgeo_html)),
    ]
    library.cpgeo_surface_export_html.restype = cpgeo_status
    library.cpgeo_surface_export_html.errcheck = check_status
    library.cpgeo_html_destroy.argtypes = [POINTER(cpgeo_html)]
    library.cpgeo_html_destroy.restype = None
    library.cpgeo_surface_fixed_control_indices.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(c_int32),
        c_size_t,
        POINTER(c_size_t),
    ]
    library.cpgeo_surface_fixed_control_indices.restype = cpgeo_status
    library.cpgeo_surface_fixed_control_indices.errcheck = check_status
    library.cpgeo_surface_set_control_points.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(c_double),
        c_size_t,
        c_bool,
    ]
    library.cpgeo_surface_set_control_points.restype = cpgeo_status
    library.cpgeo_surface_set_control_points.errcheck = check_status
    library.cpgeo_reference_to_uv.argtypes = [
        POINTER(c_double),
        c_size_t,
        POINTER(c_double),
    ]
    library.cpgeo_reference_to_uv.restype = cpgeo_status
    library.cpgeo_reference_to_uv.errcheck = check_status
    library.cpgeo_uv_to_reference.argtypes = [
        POINTER(c_double),
        c_size_t,
        cpgeo_evaluation_result,
    ]
    library.cpgeo_uv_to_reference.restype = cpgeo_status
    library.cpgeo_uv_to_reference.errcheck = check_status
    library.cpgeo_surface_evaluate_reference.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(c_double),
        c_size_t,
        cpgeo_evaluation_result,
    ]
    library.cpgeo_surface_evaluate_reference.restype = cpgeo_status
    library.cpgeo_surface_evaluate_reference.errcheck = check_status
    library.cpgeo_surface_evaluate_uv.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(c_double),
        c_size_t,
        cpgeo_evaluation_result,
    ]
    library.cpgeo_surface_evaluate_uv.restype = cpgeo_status
    library.cpgeo_surface_evaluate_uv.errcheck = check_status
    library.cpgeo_surface_basis_reference.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(c_double),
        c_size_t,
        cpgeo_basis_order,
        POINTER(POINTER(cpgeo_basis_value)),
    ]
    library.cpgeo_surface_basis_reference.restype = cpgeo_status
    library.cpgeo_surface_basis_reference.errcheck = check_status
    library.cpgeo_surface_basis_uv.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(c_double),
        c_size_t,
        cpgeo_basis_order,
        POINTER(POINTER(cpgeo_basis_value)),
    ]
    library.cpgeo_surface_basis_uv.restype = cpgeo_status
    library.cpgeo_surface_basis_uv.errcheck = check_status
    library.cpgeo_basis_value_destroy.argtypes = [POINTER(cpgeo_basis_value)]
    library.cpgeo_basis_value_destroy.restype = None
    library.cpgeo_triangulate_reference.argtypes = [
        POINTER(c_double),
        c_size_t,
        POINTER(POINTER(cpgeo_mesh)),
    ]
    library.cpgeo_triangulate_reference.restype = cpgeo_status
    library.cpgeo_triangulate_reference.errcheck = check_status
    library.cpgeo_optimize_mesh_edges.argtypes = [
        POINTER(cpgeo_mesh),
        c_size_t,
        POINTER(POINTER(cpgeo_mesh)),
    ]
    library.cpgeo_optimize_mesh_edges.restype = cpgeo_status
    library.cpgeo_optimize_mesh_edges.errcheck = check_status
    library.cpgeo_surface_sample_reference_mesh.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(cpgeo_sampling_options),
        POINTER(c_double),
        c_size_t,
        c_size_t,
        POINTER(POINTER(cpgeo_mesh)),
    ]
    library.cpgeo_surface_sample_reference_mesh.restype = cpgeo_status
    library.cpgeo_surface_sample_reference_mesh.errcheck = check_status
    library.cpgeo_surface_sample_mesh.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(cpgeo_sampling_options),
        POINTER(c_double),
        c_size_t,
        c_size_t,
        POINTER(POINTER(cpgeo_mesh)),
    ]
    library.cpgeo_surface_sample_mesh.restype = cpgeo_status
    library.cpgeo_surface_sample_mesh.errcheck = check_status
    library.cpgeo_mesh_destroy.argtypes = [POINTER(cpgeo_mesh)]
    library.cpgeo_mesh_destroy.restype = None
    library.cpgeo_surface_reconstruct.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(cpgeo_reconstruction_options),
    ]
    library.cpgeo_surface_reconstruct.restype = cpgeo_status
    library.cpgeo_surface_reconstruct.errcheck = check_status
    library.cpgeo_symmetry_mirror_axis.argtypes = [
        cpgeo_axis,
        c_double,
        POINTER(c_double),
    ]
    library.cpgeo_symmetry_mirror_axis.restype = cpgeo_status
    library.cpgeo_symmetry_mirror_axis.errcheck = check_status
    library.cpgeo_symmetry_mirror_plane.argtypes = [
        POINTER(c_double),
        c_double,
        POINTER(c_double),
    ]
    library.cpgeo_symmetry_mirror_plane.restype = cpgeo_status
    library.cpgeo_symmetry_mirror_plane.errcheck = check_status
    library.cpgeo_symmetry_rotation_axis.argtypes = [
        cpgeo_axis,
        POINTER(c_double),
        c_size_t,
        POINTER(c_double),
    ]
    library.cpgeo_symmetry_rotation_axis.restype = cpgeo_status
    library.cpgeo_symmetry_rotation_axis.errcheck = check_status
    library.cpgeo_symmetry_rotation.argtypes = [
        POINTER(c_double),
        POINTER(c_double),
        c_size_t,
        POINTER(c_double),
    ]
    library.cpgeo_symmetry_rotation.restype = cpgeo_status
    library.cpgeo_symmetry_rotation.errcheck = check_status
    library.cpgeo_surface_symmetry_preview.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(cpgeo_symmetry_group),
        POINTER(POINTER(cpgeo_symmetric_mesh)),
    ]
    library.cpgeo_surface_symmetry_preview.restype = cpgeo_status
    library.cpgeo_surface_symmetry_preview.errcheck = check_status
    library.cpgeo_surface_symmetry_apply.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(cpgeo_symmetry_group),
    ]
    library.cpgeo_surface_symmetry_apply.restype = cpgeo_status
    library.cpgeo_surface_symmetry_apply.errcheck = check_status
    library.cpgeo_symmetric_mesh_destroy.argtypes = [POINTER(cpgeo_symmetric_mesh)]
    library.cpgeo_symmetric_mesh_destroy.restype = None
    library.cpgeo_surface_fit_spline_patches.argtypes = [
        POINTER(cpgeo_surface),
        POINTER(cpgeo_fit_options),
        POINTER(POINTER(cpgeo_spline_fit)),
    ]
    library.cpgeo_surface_fit_spline_patches.restype = cpgeo_status
    library.cpgeo_surface_fit_spline_patches.errcheck = check_status
    library.cpgeo_surface_export_step.argtypes = [
        POINTER(cpgeo_surface),
        c_char_p,
        POINTER(cpgeo_fit_options),
    ]
    library.cpgeo_surface_export_step.restype = cpgeo_status
    library.cpgeo_surface_export_step.errcheck = check_status
    library.cpgeo_spline_fit_write_step.argtypes = [POINTER(cpgeo_spline_fit), c_char_p]
    library.cpgeo_spline_fit_write_step.restype = cpgeo_status
    library.cpgeo_spline_fit_write_step.errcheck = check_status
    library.cpgeo_spline_fit_destroy.argtypes = [POINTER(cpgeo_spline_fit)]
    library.cpgeo_spline_fit_destroy.restype = None
