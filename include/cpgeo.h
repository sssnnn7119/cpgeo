#ifndef CPGEO_H
#define CPGEO_H

#if defined(CPGEO_STATIC)
#define CPGEO_API
#elif defined(_WIN32)
#if defined(CPGEO_BUILDING_LIBRARY)
#define CPGEO_API __declspec(dllexport)
#else
#define CPGEO_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define CPGEO_API __attribute__((visibility("default")))
#else
#define CPGEO_API
#endif

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

/* C99 surface ABI, revision 1. All counts are element counts. Arrays are
 * contiguous, row-major, zero-based, and borrowed only during a call unless
 * identified as library-owned results. A null array is valid at count zero.
 * No C++ exceptions escape. On failure, the surface retains its entry state,
 * output handles/results are null, and caller-owned output arrays are unspecified.
 * Operations report success (CPGEO_OK) or failure through the return value.
 *
 * A NULL options pointer selects the documented default initializer. Surface
 * handles and output-object slots are required for operations that use them.
 * Library-owned objects and their nested arrays remain valid until their
 * matching destroy call, including after surface destruction. Only top-level
 * objects may be destroyed. Every destroy function accepts NULL.
 *
 * Reads on the same surface may overlap. Mutations serialize with reads and
 * other mutations. Distinct surfaces and result objects are independent.
 * The caller must finish all uses of an object before destroying it.
 */
#define CPGEO_ABI_VERSION 1
    /// Reports the ABI revision of the loaded library.
    ///
    /// @return ABI revision, for comparison with CPGEO_ABI_VERSION.
    CPGEO_API uint32_t cpgeo_abi_version(void);

    typedef struct cpgeo_surface cpgeo_surface;
    /* ABI revision 1 uses 32-bit enum storage for status returns. */
    typedef enum cpgeo_status
    {
        CPGEO_OK = 0,
        CPGEO_INVALID_ARGUMENT = 1,
        CPGEO_NUMERICAL_FAILURE = 2,
        CPGEO_OUT_OF_MEMORY = 3,
        CPGEO_BACKEND_UNAVAILABLE = 4,
        CPGEO_IO_ERROR = 5,
        CPGEO_INTERNAL_ERROR = 6
    } cpgeo_status;

    /* Passing NULL for an options pointer selects its default initializer. */
    typedef struct cpgeo_surface_options
    {
        size_t influence_count; /* 1 <= count < number of control points */
        size_t max_threads;     /* 0 runtime default, 1 serial, else per-call cap */
    } cpgeo_surface_options;
#define CPGEO_SURFACE_OPTIONS_INIT {20, 0}

    typedef struct cpgeo_sampling_options
    {
        double seed_size; /* target physical edge length in model units */
        size_t smoothing_sweeps;
    } cpgeo_sampling_options;
#define CPGEO_SAMPLING_OPTIONS_INIT {1.0, 10}

    typedef struct cpgeo_reconstruction_options
    {
        cpgeo_sampling_options sampling;
        int32_t fit_controls;  /* 0 skips matching, 1 enables it */
        double matching_alpha; /* >= 0 when matching */
    } cpgeo_reconstruction_options;
#define CPGEO_RECONSTRUCTION_OPTIONS_INIT {CPGEO_SAMPLING_OPTIONS_INIT, 1, 0.1}

    typedef struct cpgeo_fit_options
    {
        double tolerance; /* maximum sampled distance in model units */
        size_t max_spans; /* per patch axis, in [1,128] */
        size_t target_nodes;
    } cpgeo_fit_options;
#define CPGEO_FIT_OPTIONS_INIT {0.01, 64, 64}

    enum
    {
        CPGEO_PLANE_XY = 0,
        CPGEO_PLANE_XZ = 1,
        CPGEO_PLANE_YZ = 2
    };
    typedef struct cpgeo_symmetry_mirror_options
    {
        int32_t plane;
        double plane_offset;
        int32_t keep_positive; /* 1 retains the positive side, 0 the negative */
    } cpgeo_symmetry_mirror_options;
#define CPGEO_SYMMETRY_MIRROR_OPTIONS_INIT {CPGEO_PLANE_YZ, 0.0, 1}

    typedef struct cpgeo_symmetry_rotational_options
    {
        size_t periods; /* rotation about the physical Z axis */
    } cpgeo_symmetry_rotational_options;
#define CPGEO_SYMMETRY_ROTATIONAL_OPTIONS_INIT {2}

    typedef struct cpgeo_mesh
    {
        size_t vertex_count;
        const double *vertices; /* [vertex_count,3] */
        size_t triangle_count;
        const int32_t *triangles; /* [triangle_count,3] vertex indices */
    } cpgeo_mesh;

    typedef struct cpgeo_symmetry_map
    {
        size_t row_count;
        size_t column_count;                  /* 2 for mirror, periods for rotation, 0 if absent */
        const int32_t *control_point_indices; /* [group,member], indexes vertices of the associated control mesh */
    } cpgeo_symmetry_map;

    typedef struct cpgeo_snapshot
    {
        cpgeo_mesh control_mesh;
        const double *reference_nodes; /* [control_mesh.vertex_count,3] */
        const double *thresholds;      /* [control_mesh.vertex_count] */
        cpgeo_symmetry_map symmetry;
        cpgeo_surface_options options;
    } cpgeo_snapshot;

    /// Builds a surface and its reference parameterization from a closed genus-zero control
    /// mesh.
    ///
    /// @param[in] control_mesh Required physical control mesh. Its vertex and triangle arrays
    ///     are borrowed for this call.
    /// @param[in] options Control influence count and per-call thread limit. NULL selects
    ///     CPGEO_SURFACE_OPTIONS_INIT.
    /// @param[out] out_surface Receives a new handle. Release it with cpgeo_surface_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_create(const cpgeo_mesh *control_mesh,
                                                const cpgeo_surface_options *options, cpgeo_surface **out_surface);

    /// Releases a surface after its last operation. Independent result objects remain valid.
    ///
    /// @param[in] surface Surface returned by cpgeo_surface_create or NULL.
    CPGEO_API void cpgeo_surface_destroy(cpgeo_surface *surface);

    /// Captures the geometry, options, and symmetry map from one surface state.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[out] out_snapshot Receives an independent snapshot that survives surface updates
    ///     and destruction. Release it with cpgeo_snapshot_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_snapshot_create(const cpgeo_surface *surface,
                                                 const cpgeo_snapshot **out_snapshot);

    /// Releases a snapshot and its nested arrays.
    ///
    /// @param[in] snapshot Snapshot returned by cpgeo_snapshot_create or NULL.
    CPGEO_API void cpgeo_snapshot_destroy(const cpgeo_snapshot *snapshot);

    /// Updates the physical control positions while preserving the reference
    /// parameterization.
    ///
    /// @param[in,out] surface Required surface to update.
    /// @param[in] control_points Physical coordinates [point_count,3] in the current control-
    ///     point order.
    /// @param[in] point_count Number of supplied control points. Must match the current
    ///     control mesh.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_set_control_points(cpgeo_surface *surface,
                                                            const double *control_points, size_t point_count);

    /// Rebuilds the reference parameterization and clears previous symmetry groups.
    ///
    /// @param[in,out] surface Required surface to update.
    /// @param[in] control_mesh Required physical control mesh. Its vertex and triangle arrays
    ///     are borrowed for this call.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_replace_control_mesh(cpgeo_surface *surface,
                                                              const cpgeo_mesh *control_mesh);

    /* Caller supplies disjoint buffers of exactly these shapes. positions is
     * required for nonempty input. Either derivative buffer may be NULL.
     * All derivatives refer to the fixed UV chart.
     */
    typedef struct cpgeo_evaluation_output
    {
        double *positions; /* [point_count,3] */
        double *first;     /* [point_count,3,2] */
        double *second;    /* [point_count,3,2,2] */
    } cpgeo_evaluation_output;

    /// Projects each unit vector (x,y,z) to (2x,2y)/(1-z) in the fixed UV chart.
    ///
    /// @param[in] reference_points Unit vectors [point_count,3] in query order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_uv_points Caller-owned UV buffer [point_count,2] in input order.
    /// @return CPGEO_OK on success. A north-pole query returns CPGEO_INVALID_ARGUMENT.
    CPGEO_API cpgeo_status cpgeo_reference_to_uv(const double *reference_points, size_t point_count,
                                                 double *out_uv_points);

    /// Lifts points from the fixed UV chart to the unit reference sphere.
    ///
    /// @param[in] uv_points Fixed-chart coordinates [point_count,2] in (u,v) order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] reference_output Caller-owned, disjoint buffers. positions [point_count,3]
    ///     is required for a nonempty batch. first [point_count,3,2] and second
    ///     [point_count,3,2,2] may each be NULL.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_uv_to_reference(const double *uv_points, size_t point_count,
                                                 cpgeo_evaluation_output reference_output);

    /// Evaluates physical positions at unit-sphere query points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] reference_points Unit vectors [point_count,3] in query order. Includes the
    ///     north pole.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_positions Caller-owned buffer [point_count,3] for physical coordinates
    ///     in input order.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_evaluate_reference_position(const cpgeo_surface *surface,
                                                                     const double *reference_points, size_t point_count, double *out_positions);

    /// Evaluates first UV derivatives of physical position at unit-sphere query points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] reference_points Unit vectors [point_count,3] in query order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_first Caller-owned buffer [point_count,3,2] indexed by query, Cartesian
    ///     component, then u or v.
    /// @return CPGEO_OK on success. A north-pole query returns CPGEO_INVALID_ARGUMENT.
    CPGEO_API cpgeo_status cpgeo_surface_evaluate_reference_first_derivative(const cpgeo_surface *surface,
                                                                             const double *reference_points, size_t point_count, double *out_first);

    /// Evaluates second UV derivatives of physical position at unit-sphere query points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] reference_points Unit vectors [point_count,3] in query order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_second Caller-owned buffer [point_count,3,2,2] with entries
    ///     (uu,uv,vu,vv) for each Cartesian component.
    /// @return CPGEO_OK on success. A north-pole query returns CPGEO_INVALID_ARGUMENT.
    CPGEO_API cpgeo_status cpgeo_surface_evaluate_reference_second_derivative(const cpgeo_surface *surface,
                                                                              const double *reference_points, size_t point_count, double *out_second);

    /// Evaluates physical positions at fixed-chart UV query points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] uv_points Fixed-chart coordinates [point_count,2] in (u,v) order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_positions Caller-owned buffer [point_count,3] for physical coordinates
    ///     in input order.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_evaluate_uv_position(const cpgeo_surface *surface,
                                                              const double *uv_points, size_t point_count, double *out_positions);

    /// Evaluates first UV derivatives of physical position at fixed-chart UV query points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] uv_points Fixed-chart coordinates [point_count,2] in (u,v) order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_first Caller-owned buffer [point_count,3,2] indexed by query, Cartesian
    ///     component, then u or v.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_evaluate_uv_first_derivative(const cpgeo_surface *surface,
                                                                      const double *uv_points, size_t point_count, double *out_first);

    /// Evaluates second UV derivatives of physical position at fixed-chart UV query points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] uv_points Fixed-chart coordinates [point_count,2] in (u,v) order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_second Caller-owned buffer [point_count,3,2,2] with entries
    ///     (uu,uv,vu,vv) for each Cartesian component.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_evaluate_uv_second_derivative(const cpgeo_surface *surface,
                                                                       const double *uv_points, size_t point_count, double *out_second);

    /* Each result owns its CSR layout and numeric array. Entries for query point i
     * span [query_point_offsets[i], query_point_offsets[i+1]). The first offset
     * is zero and the last is nonzero_count. For either input space the derivative
     * axes are the fixed chart coordinates (u,v), stored in row-major order. */
    typedef struct cpgeo_basis_value
    {
        size_t query_count;
        size_t nonzero_count;
        const size_t *query_point_offsets; /* [query_count+1] */
        const int32_t *control_indices;    /* [nonzero_count] */
        const double *value;               /* K = nonzero_count: [K], [K,2] or [K,2,2] */
    } cpgeo_basis_value;

    /// Computes normalized control-point weights at unit-sphere query points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] reference_points Unit vectors [point_count,3] in query order. Includes the
    ///     north pole.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_basis Receives a CSR result with one row per query and values [K],
    ///     where K is nonzero_count. Release it with cpgeo_basis_value_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_basis_reference_value(const cpgeo_surface *surface,
                                                               const double *reference_points, size_t point_count, const cpgeo_basis_value **out_basis);

    /// Computes first UV derivatives of the control-point weights at unit-sphere query
    /// points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] reference_points Unit vectors [point_count,3] in query order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_basis Receives a CSR result with one row per query and values [K,2],
    ///     where K is nonzero_count. Release it with cpgeo_basis_value_destroy.
    /// @return CPGEO_OK on success. A north-pole query returns CPGEO_INVALID_ARGUMENT.
    CPGEO_API cpgeo_status cpgeo_surface_basis_reference_first_derivative(const cpgeo_surface *surface,
                                                                          const double *reference_points, size_t point_count, const cpgeo_basis_value **out_basis);

    /// Computes second UV derivatives of the control-point weights at unit-sphere query
    /// points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] reference_points Unit vectors [point_count,3] in query order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_basis Receives a CSR result with one row per query and values [K,2,2],
    ///     where K is nonzero_count. Release it with cpgeo_basis_value_destroy.
    /// @return CPGEO_OK on success. A north-pole query returns CPGEO_INVALID_ARGUMENT.
    CPGEO_API cpgeo_status cpgeo_surface_basis_reference_second_derivative(const cpgeo_surface *surface,
                                                                           const double *reference_points, size_t point_count, const cpgeo_basis_value **out_basis);

    /// Computes normalized control-point weights at fixed-chart UV query points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] uv_points Fixed-chart coordinates [point_count,2] in (u,v) order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_basis Receives a CSR result with one row per query and values [K],
    ///     where K is nonzero_count. Release it with cpgeo_basis_value_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_basis_uv_value(const cpgeo_surface *surface,
                                                        const double *uv_points, size_t point_count, const cpgeo_basis_value **out_basis);

    /// Computes first UV derivatives of the control-point weights at fixed-chart UV query
    /// points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] uv_points Fixed-chart coordinates [point_count,2] in (u,v) order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_basis Receives a CSR result with one row per query and values [K,2],
    ///     where K is nonzero_count. Release it with cpgeo_basis_value_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_basis_uv_first_derivative(const cpgeo_surface *surface,
                                                                   const double *uv_points, size_t point_count, const cpgeo_basis_value **out_basis);

    /// Computes second UV derivatives of the control-point weights at fixed-chart UV query
    /// points.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] uv_points Fixed-chart coordinates [point_count,2] in (u,v) order.
    /// @param[in] point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] out_basis Receives a CSR result with one row per query and values [K,2,2],
    ///     where K is nonzero_count. Release it with cpgeo_basis_value_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_basis_uv_second_derivative(const cpgeo_surface *surface,
                                                                    const double *uv_points, size_t point_count, const cpgeo_basis_value **out_basis);

    /// Releases a sparse basis result, including its indices and values.
    ///
    /// @param[in] basis Result returned by a surface basis query or NULL.
    CPGEO_API void cpgeo_basis_value_destroy(const cpgeo_basis_value *basis);

    /// Samples the surface in its unit-sphere reference domain.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] options Target physical edge length and smoothing sweep count. NULL selects
    ///     CPGEO_SAMPLING_OPTIONS_INIT.
    /// @param[in] initial_nodes Unit-sphere seeds [node_count,3]. Pass NULL and node_count = 0
    ///     to use the current reference nodes.
    /// @param[in] node_count Number of explicitly supplied seeds.
    /// @param[in] fixed_count Number of leading seeds that retain their reference positions
    ///     and indices.
    /// @param[out] out_mesh Receives a mesh with reference-sphere vertices. Release it with
    ///     cpgeo_mesh_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_sample_reference_mesh(const cpgeo_surface *surface,
                                                               const cpgeo_sampling_options *options, const double *initial_nodes, size_t node_count,
                                                               size_t fixed_count, const cpgeo_mesh **out_mesh);

    /// Samples the physical surface with the vertex order and connectivity of the
    /// corresponding reference mesh.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] options Target physical edge length and smoothing sweep count. NULL selects
    ///     CPGEO_SAMPLING_OPTIONS_INIT.
    /// @param[in] initial_nodes Unit-sphere seeds [node_count,3]. Pass NULL and node_count = 0
    ///     to use the current reference nodes.
    /// @param[in] node_count Number of explicitly supplied seeds.
    /// @param[in] fixed_count Number of leading seeds that retain their reference positions
    ///     and indices.
    /// @param[out] out_mesh Receives a mesh with physical vertices. Release it with
    ///     cpgeo_mesh_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_sample_mesh(const cpgeo_surface *surface,
                                                     const cpgeo_sampling_options *options, const double *initial_nodes, size_t node_count,
                                                     size_t fixed_count, const cpgeo_mesh **out_mesh);

    /// Releases a sample mesh and its vertex and triangle arrays.
    ///
    /// @param[in] mesh Top-level mesh returned by either sampling function or NULL.
    CPGEO_API void cpgeo_mesh_destroy(const cpgeo_mesh *mesh);

    /// Rebuilds the control mesh, preserves the selected physical positions, and clears
    /// previous symmetry groups.
    ///
    /// @param[in,out] surface Required surface to update.
    /// @param[in] options Sampling settings, control matching flag, and regularization weight.
    ///     NULL selects CPGEO_RECONSTRUCTION_OPTIONS_INIT.
    /// @param[in] fixed_control_indices Old control indices [fixed_count] in the desired
    ///     correspondence order. May be NULL when fixed_count is zero.
    /// @param[in] fixed_count Length of both index arrays. Zero selects reconstruction with
    ///     all controls free.
    /// @param[out] out_new_indices Caller-owned buffer [fixed_count] for new indices in
    ///     fixed_control_indices order. May be NULL when fixed_count is zero.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_reconstruct(cpgeo_surface *surface,
                                                     const cpgeo_reconstruction_options *options, const int32_t *fixed_control_indices,
                                                     size_t fixed_count, int32_t *out_new_indices);

    typedef struct cpgeo_symmetric_mesh
    {
        cpgeo_mesh mesh;
        cpgeo_symmetry_map correspondence;
    } cpgeo_symmetric_mesh;

    /// Creates an independent preview of the mirrored mesh and its control-point pairs.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] options Mirror plane, plane offset, and retained side. NULL selects
    ///     CPGEO_SYMMETRY_MIRROR_OPTIONS_INIT.
    /// @param[out] out_mesh Receives the preview mesh and its correspondence. Release it with
    ///     cpgeo_symmetric_mesh_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_symmetry_mirror_preview(const cpgeo_surface *surface,
                                                                 const cpgeo_symmetry_mirror_options *options, const cpgeo_symmetric_mesh **out_mesh);

    /// Commits the mirrored control mesh, its reference domain, and its control-point pairs.
    ///
    /// @param[in,out] surface Required surface to update.
    /// @param[in] options Mirror plane, plane offset, and retained side. NULL selects
    ///     CPGEO_SYMMETRY_MIRROR_OPTIONS_INIT.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_symmetry_mirror_apply(cpgeo_surface *surface,
                                                               const cpgeo_symmetry_mirror_options *options);

    /// Creates an independent preview of sectors repeated about the physical Z axis.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] options Number of rotation periods about the physical Z axis. NULL selects
    ///     CPGEO_SYMMETRY_ROTATIONAL_OPTIONS_INIT.
    /// @param[out] out_mesh Receives the preview mesh and its correspondence. Release it with
    ///     cpgeo_symmetric_mesh_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_symmetry_rotational_preview(const cpgeo_surface *surface,
                                                                     const cpgeo_symmetry_rotational_options *options, const cpgeo_symmetric_mesh **out_mesh);

    /// Commits the rotationally symmetric mesh, its reference domain, and its periodic
    /// control groups.
    ///
    /// @param[in,out] surface Required surface to update.
    /// @param[in] options Number of rotation periods about the physical Z axis. NULL selects
    ///     CPGEO_SYMMETRY_ROTATIONAL_OPTIONS_INIT.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_symmetry_rotational_apply(cpgeo_surface *surface,
                                                                   const cpgeo_symmetry_rotational_options *options);

    /// Releases a symmetry preview, including its mesh and correspondence.
    ///
    /// @param[in] mesh Preview returned by a mirror or rotational preview function or NULL.
    CPGEO_API void cpgeo_symmetric_mesh_destroy(const cpgeo_symmetric_mesh *mesh);

    /* Bicubic patches use strictly increasing break values on [0,1]. Ends have
     * multiplicity four, internal knots one. Poles are in physical model units. */
    typedef struct cpgeo_spline_patch
    {
        size_t u_break_count;
        const double *u_breaks;
        size_t v_break_count;
        const double *v_breaks;
        const double *poles; /* [u_break_count+2,v_break_count+2,3] */
        int32_t root_face;   /* +X,-X,+Y,-Y,+Z,-Z in chart coordinates */
        double bounds[4];    /* u_min,u_max,v_min,v_max within root face */
        size_t source_node_count;
    } cpgeo_spline_patch;

    typedef struct cpgeo_axial_chart
    {
        double north[3];
        double tangent[3];
        double bitangent[3];
        double inverse_pole;
        double north_radius;
        double south_radius;
    } cpgeo_axial_chart;

    typedef struct cpgeo_spline_fit
    {
        size_t patch_count;
        const cpgeo_spline_patch *patches;
        const cpgeo_axial_chart *chart; /* NULL for standard cube-sphere */
        double max_error;
        double rms_error;
        double max_seam_angle_deg;
    } cpgeo_spline_fit;

    /// Fits bicubic patches within the requested sampled position tolerance.
    ///
    /// @param[in] surface Required surface to query.
    /// @param[in] options Position tolerance, span limit, and target control-node count per
    ///     patch. NULL selects CPGEO_FIT_OPTIONS_INIT.
    /// @param[out] out_fit Receives the patches and measured fit errors. Release it with
    ///     cpgeo_spline_fit_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_fit_spline_patches(const cpgeo_surface *surface,
                                                            const cpgeo_fit_options *options, const cpgeo_spline_fit **out_fit);

    /// Releases the patches, chart, and other storage owned by a fit.
    ///
    /// @param[in] fit Fit returned by cpgeo_surface_fit_spline_patches or NULL.
    CPGEO_API void cpgeo_spline_fit_destroy(const cpgeo_spline_fit *fit);

    /// Writes a closed STEP solid using millimeters as the length unit.
    ///
    /// @param[in] fit Required fitted patches, borrowed for this call.
    /// @param[in] path Required NUL-terminated UTF-8 destination path.
    /// @return CPGEO_OK on success. A build without STEP support returns
    ///     CPGEO_BACKEND_UNAVAILABLE.
    CPGEO_API cpgeo_status cpgeo_write_step(const cpgeo_spline_fit *fit, const char *path);

#ifdef __cplusplus
}
#endif
#endif
