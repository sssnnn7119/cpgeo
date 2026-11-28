#ifndef CPGEO_H
#define CPGEO_H

#if defined(CPGEO_STATIC)
#  define CPGEO_API
#elif defined(_WIN32)
#  if defined(CPGEO_BUILDING_LIBRARY)
#    define CPGEO_API __declspec(dllexport)
#  else
#    define CPGEO_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define CPGEO_API __attribute__((visibility("default")))
#else
#  define CPGEO_API
#endif

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* C99 surface ABI, revision 1. All counts are element counts. Arrays are
 * contiguous, row-major, zero-based, and borrowed only during a call unless
 * identified as library-owned results. A null array is valid at count zero.
 * No C++ exceptions escape. On failure, the surface retains its entry state,
 * output handles/results are null, and caller-owned output arrays are unspecified.
 * Operations report success (CPGEO_OK) or failure through the return value.
 *
 * Reads on the same surface may overlap. Mutations serialize with reads and
 * other mutations. Distinct surfaces and result objects are independent.
 * The caller must finish all uses of an object before destroying it.
 */
#define CPGEO_ABI_VERSION 1
CPGEO_API uint32_t cpgeo_abi_version(void);

typedef struct cpgeo_surface cpgeo_surface;
/* ABI revision 1 uses 32-bit enum storage for status returns. */
typedef enum cpgeo_status {
    CPGEO_OK = 0,
    CPGEO_INVALID_ARGUMENT = 1,
    CPGEO_NUMERICAL_FAILURE = 2,
    CPGEO_OUT_OF_MEMORY = 3,
    CPGEO_BACKEND_UNAVAILABLE = 4,
    CPGEO_IO_ERROR = 5,
    CPGEO_INTERNAL_ERROR = 6
} cpgeo_status;

/* Passing NULL for an options pointer selects its default initializer. */
typedef struct cpgeo_surface_options {
    size_t influence_count; /* 1 <= count < number of control points */
    size_t max_threads;     /* 0 runtime default, 1 serial, else per-call cap */
} cpgeo_surface_options;
#define CPGEO_SURFACE_OPTIONS_INIT {20, 0}

typedef struct cpgeo_sampling_options {
    double seed_size;       /* target physical edge length in model units */
    size_t smoothing_sweeps;
} cpgeo_sampling_options;
#define CPGEO_SAMPLING_OPTIONS_INIT {1.0, 10}

typedef struct cpgeo_reconstruction_options {
    cpgeo_sampling_options sampling;
    int32_t fit_controls;   /* 0 skips matching, 1 enables it */
    double matching_alpha;  /* >= 0 when matching */
} cpgeo_reconstruction_options;
#define CPGEO_RECONSTRUCTION_OPTIONS_INIT {CPGEO_SAMPLING_OPTIONS_INIT, 1, 0.1}

typedef struct cpgeo_fit_options {
    double tolerance;       /* maximum sampled distance in model units */
    size_t max_spans;       /* per patch axis, in [1,128] */
    size_t target_nodes;
} cpgeo_fit_options;
#define CPGEO_FIT_OPTIONS_INIT {0.01, 64, 64}

enum { CPGEO_PLANE_XY = 0, CPGEO_PLANE_XZ = 1, CPGEO_PLANE_YZ = 2 };
typedef struct cpgeo_symmetry_mirror_options {
    int32_t plane;
    double plane_offset;
    int32_t keep_positive; /* 1 retains the positive side, 0 the negative */
} cpgeo_symmetry_mirror_options;
#define CPGEO_SYMMETRY_MIRROR_OPTIONS_INIT {CPGEO_PLANE_YZ, 0.0, 1}

typedef struct cpgeo_symmetry_rotational_options {
    size_t periods; /* rotation about the physical Z axis */
} cpgeo_symmetry_rotational_options;
#define CPGEO_SYMMETRY_ROTATIONAL_OPTIONS_INIT {2}

typedef struct cpgeo_mesh {
    size_t vertex_count;
    const double* vertices;     /* [vertex_count,3] */
    size_t triangle_count;
    const int32_t* triangles;   /* [triangle_count,3] vertex indices */
} cpgeo_mesh;

typedef struct cpgeo_symmetry_map {
    size_t row_count;
    size_t column_count;        /* 2 for mirror, periods for rotation, 0 if absent */
    const int32_t* control_point_indices; /* [group,member], indexes vertices of the associated control mesh */
} cpgeo_symmetry_map;

typedef struct cpgeo_snapshot {
    cpgeo_mesh control_mesh;
    const double* reference_nodes; /* [control_mesh.vertex_count,3] */
    const double* thresholds;      /* [control_mesh.vertex_count] */
    cpgeo_symmetry_map symmetry;
    cpgeo_surface_options options;
} cpgeo_snapshot;

/* All returned objects and their nested pointers remain valid until their
 * matching destroy call, including after surface destruction. Destroy only
 * top-level objects returned by the library. All destroy calls accept NULL.
 */
CPGEO_API cpgeo_status cpgeo_surface_create(const cpgeo_mesh* control_mesh,
    const cpgeo_surface_options* options, cpgeo_surface** out_surface);
CPGEO_API void cpgeo_surface_destroy(cpgeo_surface* surface);
CPGEO_API cpgeo_status cpgeo_snapshot_create(const cpgeo_surface* surface,
    const cpgeo_snapshot** out_snapshot);
CPGEO_API void cpgeo_snapshot_destroy(const cpgeo_snapshot* snapshot);

/* Same control-point count and ordering. Preserves the reference domain. */
CPGEO_API cpgeo_status cpgeo_surface_set_control_points(cpgeo_surface* surface,
    const double* control_points, size_t point_count);
/* Rebuilds the reference domain and clears previous symmetry groups. */
CPGEO_API cpgeo_status cpgeo_surface_replace_control_mesh(cpgeo_surface* surface,
    const cpgeo_mesh* control_mesh);

/* Caller supplies disjoint buffers of exactly these shapes. positions is
 * required for nonempty input. Either derivative buffer may be NULL.
 * All derivatives refer to the fixed UV chart.
 */
typedef struct cpgeo_evaluation_output {
    double* positions; /* [point_count,3] */
    double* first;     /* [point_count,3,2] */
    double* second;    /* [point_count,3,2,2] */
} cpgeo_evaluation_output;

/* Unit reference sphere [N,3]. Stereographic UV [N,2], with
 * u=2x/(1-z), v=2y/(1-z). Projection and UV derivatives are undefined at
 * the north pole (invalid argument); reference value queries support it. */
CPGEO_API cpgeo_status cpgeo_reference_to_uv(const double* reference_points, size_t point_count,
    double* out_uv_points);
CPGEO_API cpgeo_status cpgeo_uv_to_reference(const double* uv_points, size_t point_count,
    cpgeo_evaluation_output reference_output);
/* Reference queries take unit vectors [N,3]. Supply one output buffer per
 * call. Position queries include the north pole; both UV derivative queries
 * return CPGEO_INVALID_ARGUMENT if the batch contains the north pole. */
CPGEO_API cpgeo_status cpgeo_surface_evaluate_reference_position(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, double* out_positions); /* [N,3] */
CPGEO_API cpgeo_status cpgeo_surface_evaluate_reference_first_derivative(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, double* out_first); /* [N,3,2]: xyz, u/v */
CPGEO_API cpgeo_status cpgeo_surface_evaluate_reference_second_derivative(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, double* out_second); /* [N,3,2,2]: xyz, uu/uv/vu/vv */
/* UV queries take [N,2] in the fixed stereographic chart. The outputs are
 * physical positions and their partial derivatives with respect to u and v. */
CPGEO_API cpgeo_status cpgeo_surface_evaluate_uv_position(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, double* out_positions); /* [N,3] */
CPGEO_API cpgeo_status cpgeo_surface_evaluate_uv_first_derivative(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, double* out_first); /* [N,3,2]: xyz, u/v */
CPGEO_API cpgeo_status cpgeo_surface_evaluate_uv_second_derivative(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, double* out_second); /* [N,3,2,2]: xyz, uu/uv/vu/vv */

/* Each result owns its CSR layout and numeric array. Entries for query point i
 * span [query_point_offsets[i], query_point_offsets[i+1]). The first offset
 * is zero and the last is nonzero_count. For either input space the derivative
 * axes are the fixed chart coordinates (u,v), stored in row-major order. */
typedef struct cpgeo_basis_value {
    size_t query_count;
    size_t nonzero_count;
    const size_t* query_point_offsets; /* [query_count+1] */
    const int32_t* control_indices;    /* [nonzero_count] */
    const double* value;               /* K = nonzero_count: [K], [K,2] or [K,2,2] */
} cpgeo_basis_value;
CPGEO_API cpgeo_status cpgeo_surface_basis_reference_value(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, const cpgeo_basis_value** out_basis);
CPGEO_API cpgeo_status cpgeo_surface_basis_reference_first_derivative(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, const cpgeo_basis_value** out_basis);
CPGEO_API cpgeo_status cpgeo_surface_basis_reference_second_derivative(const cpgeo_surface* surface,
    const double* reference_points, size_t point_count, const cpgeo_basis_value** out_basis);
CPGEO_API cpgeo_status cpgeo_surface_basis_uv_value(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, const cpgeo_basis_value** out_basis);
CPGEO_API cpgeo_status cpgeo_surface_basis_uv_first_derivative(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, const cpgeo_basis_value** out_basis);
CPGEO_API cpgeo_status cpgeo_surface_basis_uv_second_derivative(const cpgeo_surface* surface,
    const double* uv_points, size_t point_count, const cpgeo_basis_value** out_basis);
CPGEO_API void cpgeo_basis_value_destroy(const cpgeo_basis_value* basis);

/* initial_nodes is [node_count,3] on the unit sphere; an empty input selects
 * the model's reference nodes. The first fixed_count seeds retain their
 * reference positions and indices. Both calls use the same connectivity.
 * sample_mesh returns physical vertices; sample_reference_mesh returns sphere vertices. */
CPGEO_API cpgeo_status cpgeo_surface_sample_reference_mesh(const cpgeo_surface* surface,
    const cpgeo_sampling_options* options, const double* initial_nodes, size_t node_count,
    size_t fixed_count, const cpgeo_mesh** out_mesh);
CPGEO_API cpgeo_status cpgeo_surface_sample_mesh(const cpgeo_surface* surface,
    const cpgeo_sampling_options* options, const double* initial_nodes, size_t node_count,
    size_t fixed_count, const cpgeo_mesh** out_mesh);
CPGEO_API void cpgeo_mesh_destroy(const cpgeo_mesh* mesh);

/* fixed_control_indices and out_new_indices have fixed_count entries each.
 * Result indices follow input order. Fixed physical coordinates are preserved. */
CPGEO_API cpgeo_status cpgeo_surface_reconstruct(cpgeo_surface* surface,
    const cpgeo_reconstruction_options* options, const int32_t* fixed_control_indices,
    size_t fixed_count, int32_t* out_new_indices);

typedef struct cpgeo_symmetric_mesh {
    cpgeo_mesh mesh;
    cpgeo_symmetry_map correspondence;
} cpgeo_symmetric_mesh;
CPGEO_API cpgeo_status cpgeo_surface_symmetry_mirror_preview(const cpgeo_surface* surface,
    const cpgeo_symmetry_mirror_options* options, const cpgeo_symmetric_mesh** out_mesh);
CPGEO_API cpgeo_status cpgeo_surface_symmetry_mirror_apply(cpgeo_surface* surface,
    const cpgeo_symmetry_mirror_options* options);
CPGEO_API cpgeo_status cpgeo_surface_symmetry_rotational_preview(const cpgeo_surface* surface,
    const cpgeo_symmetry_rotational_options* options, const cpgeo_symmetric_mesh** out_mesh);
CPGEO_API cpgeo_status cpgeo_surface_symmetry_rotational_apply(cpgeo_surface* surface,
    const cpgeo_symmetry_rotational_options* options);
CPGEO_API void cpgeo_symmetric_mesh_destroy(const cpgeo_symmetric_mesh* mesh);

/* Bicubic patches use strictly increasing break values on [0,1]. Ends have
 * multiplicity four, internal knots one. Poles are in physical model units. */
typedef struct cpgeo_spline_patch {
    size_t u_break_count;
    const double* u_breaks;
    size_t v_break_count;
    const double* v_breaks;
    const double* poles;  /* [u_break_count+2,v_break_count+2,3] */
    int32_t root_face;    /* +X,-X,+Y,-Y,+Z,-Z in chart coordinates */
    double bounds[4];     /* u_min,u_max,v_min,v_max within root face */
    size_t source_node_count;
} cpgeo_spline_patch;

typedef struct cpgeo_axial_chart {
    double north[3];
    double tangent[3];
    double bitangent[3];
    double inverse_pole;
    double north_radius;
    double south_radius;
} cpgeo_axial_chart;

typedef struct cpgeo_spline_fit {
    size_t patch_count;
    const cpgeo_spline_patch* patches;
    const cpgeo_axial_chart* chart; /* NULL for standard cube-sphere */
    double max_error;
    double rms_error;
    double max_seam_angle_deg;
} cpgeo_spline_fit;
CPGEO_API cpgeo_status cpgeo_surface_fit_spline_patches(const cpgeo_surface* surface,
    const cpgeo_fit_options* options, const cpgeo_spline_fit** out_fit);
CPGEO_API void cpgeo_spline_fit_destroy(const cpgeo_spline_fit* fit);
/* Optional CAD backend; coordinates in mm, path is nul-terminated UTF-8.
 * Returns CPGEO_BACKEND_UNAVAILABLE when built without STEP support. */
CPGEO_API cpgeo_status cpgeo_write_step(const cpgeo_spline_fit* fit, const char* path);

#ifdef __cplusplus
}
#endif
#endif
