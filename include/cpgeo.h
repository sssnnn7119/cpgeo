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

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

/* C99 surface ABI. All counts are element counts. Arrays are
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
#define CPGEO_ABI_VERSION 2
    /// Reports the ABI revision of the loaded library.
    ///
    /// @return ABI revision, for comparison with CPGEO_ABI_VERSION.
    CPGEO_API uint32_t cpgeo_abi_version(void);

    typedef struct cpgeo_surface cpgeo_surface;
    /* The ABI uses 32-bit enum storage for status returns. */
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

    /// Sets the process-wide thread limit for subsequent operations on all surfaces.
    ///
    /// @param[in] p_max_threads Zero selects the runtime default, one selects serial execution,
    ///     and larger values cap workers per operation, including the caller.
    /// @return CPGEO_OK.
    CPGEO_API cpgeo_status cpgeo_set_max_threads(size_t p_max_threads);

    /// Reads the configured process-wide thread limit.
    ///
    /// @param[out] p_out_max_threads Required result slot. Zero denotes the runtime default.
    /// @return CPGEO_OK on success, or CPGEO_INVALID_ARGUMENT for a null result slot.
    CPGEO_API cpgeo_status cpgeo_get_max_threads(size_t *p_out_max_threads);

    /* Passing NULL for an options pointer selects its default initializer. */
    typedef struct cpgeo_surface_options
    {
        size_t m_influence_count; /* 1 <= m_influence_count < number of control points */
        const struct cpgeo_symmetry_group *m_constraints;
        const struct cpgeo_symmetry_map *m_restored_map; ///< Optional archived orbits for this exact mesh.
    } cpgeo_surface_options;
#define CPGEO_SURFACE_OPTIONS_INIT {20, NULL, NULL}

    typedef struct cpgeo_sampling_options
    {
        double m_seed_size; /* target physical edge length in model units */
        size_t m_smoothing_sweeps;
    } cpgeo_sampling_options;
#define CPGEO_SAMPLING_OPTIONS_INIT {1.0, 10}

    typedef struct cpgeo_reconstruction_options
    {
        cpgeo_sampling_options m_sampling;
        int32_t m_fit_controls;  /* 0 skips matching, 1 enables it */
        double m_matching_alpha; /* >= 0 when matching */
    } cpgeo_reconstruction_options;
#define CPGEO_RECONSTRUCTION_OPTIONS_INIT {CPGEO_SAMPLING_OPTIONS_INIT, 1, 0.1}

    typedef struct cpgeo_fit_options
    {
        double m_tolerance; /* maximum sampled distance in model units */
        size_t m_max_spans; /* per patch axis, in [1,128] */
        size_t m_target_nodes;
    } cpgeo_fit_options;
#define CPGEO_FIT_OPTIONS_INIT {0.01, 64, 64}

    /// Coordinate directions for mirror-plane normals and rotation axes.
    typedef enum cpgeo_axis
    {
        CPGEO_AXIS_X = 0,
        CPGEO_AXIS_Y = 1,
        CPGEO_AXIS_Z = 2
    } cpgeo_axis;

    /// Finite physical symmetry group and its primary chamber. Cutting seams contain no output controls.
    typedef struct cpgeo_symmetry_group
    {
        const double *m_generators; ///< Row-major affine isometries [m_generator_count,3,4].
        size_t m_generator_count;
        double m_spacing; ///< Control spacing in model units.
        const int32_t *m_fixed_control_indices; ///< Input indices [m_fixed_count]. Retained primary labels propagate to every image.
        size_t m_fixed_count;
        double m_primary_direction[3]; ///< Interior direction selecting the retained mirror chamber.
        double m_min_triangle_angle_degrees; ///< Soft new-triangle minimum-angle target in [0,60), in degrees.
        double m_max_normal_angle_degrees; ///< Soft adjacent-normal angle target in [0,180], in degrees.
    } cpgeo_symmetry_group;
#define CPGEO_SYMMETRY_GROUP_INIT {NULL, 0, 1.0, NULL, 0, {1.0, 0.3535533905932738, 0.24743582965269675}, 0.1, 150.0}

    typedef struct cpgeo_mesh
    {
        size_t m_vertex_count;
        const double *m_vertices; /* [m_vertex_count,3] */
        size_t m_triangle_count;
        const int32_t *m_triangles; /* [m_triangle_count,3] vertex indices */
    } cpgeo_mesh;

    typedef struct cpgeo_symmetry_map
    {
        size_t m_relation_count;
        const int32_t *m_relations; ///< [m_relation_count,3]: primary, image, transform. Rows group by primary, then transform index.
        size_t m_transform_count;
        const double *m_transforms; ///< [m_transform_count,3,4], row-major, identity first.
        size_t m_fixed_count; ///< Leading fixed vertices in the associated mesh.
    } cpgeo_symmetry_map;

    typedef struct cpgeo_snapshot
    {
        cpgeo_mesh m_control_mesh;
        const double *m_reference_nodes; /* [m_control_mesh.m_vertex_count,3] */
        const double *m_thresholds;      /* [m_control_mesh.m_vertex_count] */
        cpgeo_symmetry_map m_symmetry;
        cpgeo_surface_options m_options;
    } cpgeo_snapshot;

    /// Builds a surface and its reference parameterization from a closed genus-zero control
    /// mesh.
    ///
    /// @param[in] p_control_mesh Required physical control mesh. Its vertex and triangle arrays
    ///     are borrowed for this call.
    /// @param[in] p_options Control influence count. NULL selects
    ///     CPGEO_SURFACE_OPTIONS_INIT.
    /// @param[out] p_out_surface Receives a new handle. Release it with cpgeo_surface_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_create(const cpgeo_mesh *p_control_mesh,
                                                const cpgeo_surface_options *p_options, cpgeo_surface **p_out_surface);

    /// Create using explicit oriented unit sphere knots [vertex_count,3] in control order.
    CPGEO_API cpgeo_status cpgeo_surface_create_with_reference(const cpgeo_mesh *p_control_mesh,
        const cpgeo_surface_options *p_options, const double *p_reference_nodes, cpgeo_surface **p_out_surface);

    /// Saves the current model with the .cpgeo suffix, replacing the destination atomically.
    /// @param[in] p_surface Required surface to save.
    /// @param[in] p_path Nonempty, null-terminated UTF-8 file path.
    /// @return CPGEO_OK on success, CPGEO_IO_ERROR for file errors, or another cpgeo_status.
    CPGEO_API cpgeo_status cpgeo_surface_save(const cpgeo_surface *p_surface, const char *p_path);

    /// Loads a binary .cpgeo model.
    /// @param[in] p_path Nonempty, null-terminated UTF-8 file path.
    /// @param[out] p_out_surface Receives an independent surface. Release it with cpgeo_surface_destroy.
    /// @return CPGEO_OK on success, CPGEO_IO_ERROR for file errors, or another cpgeo_status.
    CPGEO_API cpgeo_status cpgeo_surface_load(const char *p_path, cpgeo_surface **p_out_surface);

    typedef struct cpgeo_buffer
    {
        size_t m_size;      ///< Serialized model size in bytes.
        const void *m_data; ///< Library-owned model bytes.
    } cpgeo_buffer;

    /// Serializes one consistent surface state in the same format as cpgeo_surface_save.
    /// @param[in] p_surface Required surface to serialize.
    /// @param[out] p_out_buffer Receives an independent buffer. Release it with cpgeo_buffer_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_serialize(const cpgeo_surface *p_surface, const cpgeo_buffer **p_out_buffer);

    /// Restores a surface from a complete model in memory.
    /// @param[in] p_data Model bytes borrowed for the duration of this call.
    /// @param[in] p_size Size of the model in bytes.
    /// @param[out] p_out_surface Receives an independent surface. Release it with cpgeo_surface_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_deserialize(const void *p_data, size_t p_size, cpgeo_surface **p_out_surface);

    /// Releases a serialized model and its byte storage.
    /// @param[in] p_buffer Buffer returned by cpgeo_surface_serialize or NULL.
    CPGEO_API void cpgeo_buffer_destroy(const cpgeo_buffer *p_buffer);

    /// Releases a surface after its last operation. Independent result objects remain valid.
    ///
    /// @param[in] p_surface Created, loaded or deserialized surface, or NULL.
    CPGEO_API void cpgeo_surface_destroy(cpgeo_surface *p_surface);

    /// Captures the geometry, options, and symmetry map from one surface state.
    ///
    /// @param[in] p_surface Required surface to query.
    /// @param[out] p_out_snapshot Receives an independent snapshot that survives surface updates
    ///     and destruction. Release it with cpgeo_snapshot_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_snapshot_create(const cpgeo_surface *p_surface,
                                                 const cpgeo_snapshot **p_out_snapshot);

    /// Releases a snapshot and its nested arrays.
    ///
    /// @param[in] p_snapshot Snapshot returned by cpgeo_snapshot_create or NULL.
    CPGEO_API void cpgeo_snapshot_destroy(const cpgeo_snapshot *p_snapshot);

    typedef struct cpgeo_html
    {
        size_t m_size;      ///< UTF-8 document size in bytes.
        const void *m_data; ///< Library-owned bytes of the standalone HTML document.
    } cpgeo_html;

    /// Captures the reference knots, controls and mapped surface in an interactive HTML document.
    /// @param[in] p_surface Required surface to inspect.
    /// @param[out] p_out_html Receives an independent document. Release it with cpgeo_html_destroy.
    CPGEO_API cpgeo_status cpgeo_surface_export_html(const cpgeo_surface *p_surface, const cpgeo_html **p_out_html);

    /// Releases an exported document and its byte storage.
    CPGEO_API void cpgeo_html_destroy(const cpgeo_html *p_html);

    /// Reads the current fixed indices. A NULL buffer queries the required count.
    /// With insufficient capacity, reports the required count and returns INVALID_ARGUMENT.
    CPGEO_API cpgeo_status cpgeo_surface_fixed_control_indices(const cpgeo_surface *p_surface,
        int32_t *p_indices, size_t p_capacity, size_t *p_count);

    /// Updates the physical control positions while preserving the reference
    /// parameterization.
    ///
    /// @param[in,out] p_surface Required surface to update.
    /// @param[in] p_control_points Physical coordinates [p_point_count,3] in the current control-
    ///     point order.
    /// @param[in] p_force Permit edits to fixed coordinates. Image coordinates follow their primary.
    /// @param[in] p_point_count Number of supplied control points. Must match the current
    ///     control mesh.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_set_control_points(cpgeo_surface *p_surface,
                                                            const double *p_control_points, size_t p_point_count, bool p_force);

    /* Caller supplies disjoint buffers of exactly these shapes. m_positions is
     * required for nonempty input. Supply buffers through the highest requested
     * order and set higher orders to NULL. A nonempty batch with m_second but no
     * m_first buffer returns CPGEO_INVALID_ARGUMENT. At count zero all may be NULL.
     * All derivatives refer to the fixed UV chart.
     */
    typedef struct cpgeo_evaluation_result
    {
        double *m_positions; /* [p_point_count,3] */
        double *m_first;     /* [p_point_count,3,2] */
        double *m_second;    /* [p_point_count,3,2,2] */
    } cpgeo_evaluation_result;

    /// Projects each unit vector (x,y,z) to (2x,2y)/(1-z) in the fixed UV chart.
    ///
    /// @param[in] p_reference_points Unit vectors [p_point_count,3] in query order.
    /// @param[in] p_point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] p_out_uv_points Caller-owned UV buffer [p_point_count,2] in input order.
    /// @return CPGEO_OK on success. A north-pole query returns CPGEO_INVALID_ARGUMENT.
    CPGEO_API cpgeo_status cpgeo_reference_to_uv(const double *p_reference_points, size_t p_point_count,
                                                 double *p_out_uv_points);

    /// Lifts points from the fixed UV chart to the unit reference sphere.
    ///
    /// @param[in] p_uv_points Fixed-chart coordinates [p_point_count,2] in (u,v) order.
    /// @param[in] p_point_count Number of query points and output rows. At zero, the point
    ///     arrays may be NULL.
    /// @param[out] p_reference_output Caller-owned, disjoint buffers. m_positions [p_point_count,3]
    ///     is required for a nonempty batch. Supply m_first [p_point_count,3,2] through order one
    ///     or both m_first and m_second [p_point_count,3,2,2] through order two.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_uv_to_reference(const double *p_uv_points, size_t p_point_count,
                                                 cpgeo_evaluation_result p_reference_output);

    /// Evaluates physical positions and their UV derivatives at unit-sphere query points.
    ///
    /// @param[in] p_surface Required surface to query.
    /// @param[in] p_reference_points Query coordinates [p_point_count,3] in input order.
    /// @param[in] p_point_count Number of queries. At zero the point buffers may be NULL.
    /// @param[out] p_result Caller-owned, disjoint buffers through the highest requested order.
    ///     m_positions [N,3] is required for nonempty input; m_second [N,3,2,2] requires m_first [N,3,2].
    /// @return CPGEO_OK on success, or a cpgeo_status error code. A derivative query at the north pole returns CPGEO_INVALID_ARGUMENT.
    CPGEO_API cpgeo_status cpgeo_surface_evaluate_reference(const cpgeo_surface *p_surface,
                                                            const double *p_reference_points, size_t p_point_count, cpgeo_evaluation_result p_result);

    /// Evaluates physical positions and their UV derivatives at fixed-chart UV query points.
    ///
    /// @param[in] p_surface Required surface to query.
    /// @param[in] p_uv_points Query coordinates [p_point_count,2] in input order.
    /// @param[in] p_point_count Number of queries. At zero the point buffers may be NULL.
    /// @param[out] p_result Caller-owned, disjoint buffers through the highest requested order.
    ///     m_positions [N,3] is required for nonempty input; m_second [N,3,2,2] requires m_first [N,3,2].
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_evaluate_uv(const cpgeo_surface *p_surface,
                                                     const double *p_uv_points, size_t p_point_count, cpgeo_evaluation_result p_result);

    typedef enum cpgeo_basis_order
#ifdef __cplusplus
        : uint32_t /* Keep every 32-bit C argument representable for order validation. */
#endif
    {
        CPGEO_BASIS_VALUE = 0,
        CPGEO_BASIS_FIRST = 1,
        CPGEO_BASIS_SECOND = 2
    } cpgeo_basis_order;

    /* One CSR row per query; offsets start at zero and end at K = m_nonzero_count.
     * All fields use the same control indices. UV axes use fixed-chart row-major order.
     * Unrequested derivative pointers are NULL. Empty batches have m_query_point_offsets[0] = 0. */
    typedef struct cpgeo_basis_value
    {
        size_t m_query_count;
        size_t m_nonzero_count;
        const size_t *m_query_point_offsets; /* [m_query_count+1] */
        const int32_t *m_control_indices;    /* [m_nonzero_count] */
        const double *m_value;               /* [K] */
        const double *m_first;               /* [K,2] from order one */
        const double *m_second;              /* [K,2,2] at order two */
    } cpgeo_basis_value;

    /// Computes sparse weights and their fixed-chart UV derivatives through order.
    ///
    /// @param[in] p_surface Required surface to query.
    /// @param[in] p_reference_points Unit-sphere coordinates [p_point_count,3]. May be NULL at zero count.
    /// @param[in] p_point_count Number of queries and CSR rows.
    /// @param[in] p_order Highest derivative order, including all lower orders.
    /// @param[out] p_out_basis Required result slot. Release the result with cpgeo_basis_value_destroy.
    /// @return CPGEO_OK on success. Invalid arguments, including unknown orders, return
    ///     CPGEO_INVALID_ARGUMENT. A derivative query at the north pole also returns CPGEO_INVALID_ARGUMENT.
    CPGEO_API cpgeo_status cpgeo_surface_basis_reference(const cpgeo_surface *p_surface,
                                                         const double *p_reference_points, size_t p_point_count, cpgeo_basis_order p_order,
                                                         const cpgeo_basis_value **p_out_basis);

    /// Computes sparse weights and their fixed-chart UV derivatives through order.
    ///
    /// @param[in] p_surface Required surface to query.
    /// @param[in] p_uv_points Fixed-chart UV coordinates [p_point_count,2]. May be NULL at zero count.
    /// @param[in] p_point_count Number of queries and CSR rows.
    /// @param[in] p_order Highest derivative order, including all lower orders.
    /// @param[out] p_out_basis Required result slot. Release the result with cpgeo_basis_value_destroy.
    /// @return CPGEO_OK on success. Invalid arguments, including unknown orders, return
    ///     CPGEO_INVALID_ARGUMENT.
    CPGEO_API cpgeo_status cpgeo_surface_basis_uv(const cpgeo_surface *p_surface,
                                                  const double *p_uv_points, size_t p_point_count, cpgeo_basis_order p_order,
                                                  const cpgeo_basis_value **p_out_basis);

    /// Releases a sparse basis result, including its shared indices, weights and derivatives.
    ///
    /// @param[in] p_basis Result returned by a surface basis query or NULL.
    CPGEO_API void cpgeo_basis_value_destroy(const cpgeo_basis_value *p_basis);

    /// Builds an outward triangulation for unit reference sites in input order.
    /// @param[in] p_nodes Distinct unit directions [p_node_count,3] enclosing the origin.
    /// @param[in] p_node_count Number of reference sites.
    /// @param[out] p_out_mesh Owned result. Release with cpgeo_mesh_destroy.
    /// @return CPGEO_OK on success or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_triangulate_reference(const double *p_nodes, size_t p_node_count,
                                                       const cpgeo_mesh **p_out_mesh);

    /// Reduces the largest local triangle angle by flipping interior edges.
    /// @param[in] p_mesh Oriented physical triangle mesh.
    /// @param[in] p_max_iterations Maximum number of sweeps over the edges.
    /// @param[out] p_out_mesh Owned result with input vertex ordering. Release with cpgeo_mesh_destroy.
    /// @return CPGEO_OK on success or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_optimize_mesh_edges(const cpgeo_mesh *p_mesh, size_t p_max_iterations,
                                                     const cpgeo_mesh **p_out_mesh);

    /// Samples the surface in its unit-sphere reference domain.
    ///
    /// @param[in] p_surface Required surface to query.
    /// @param[in] p_options Target physical edge length and smoothing sweep count. NULL selects
    ///     CPGEO_SAMPLING_OPTIONS_INIT.
    /// @param[in] p_initial_nodes Unit-sphere seeds [p_node_count,3]. Pass NULL and p_node_count = 0
    ///     to use the current reference nodes.
    /// @param[in] p_node_count Number of explicitly supplied seeds.
    /// @param[in] p_fixed_count Number of leading seeds that retain their reference positions
    ///     and indices.
    /// @param[out] p_out_mesh Receives a mesh with reference-sphere vertices. Release it with
    ///     cpgeo_mesh_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_sample_reference_mesh(const cpgeo_surface *p_surface,
                                                               const cpgeo_sampling_options *p_options, const double *p_initial_nodes, size_t p_node_count,
                                                               size_t p_fixed_count, const cpgeo_mesh **p_out_mesh);

    /// Samples the physical surface with the vertex order and connectivity of the
    /// corresponding reference mesh.
    ///
    /// @param[in] p_surface Required surface to query.
    /// @param[in] p_options Target physical edge length and smoothing sweep count. NULL selects
    ///     CPGEO_SAMPLING_OPTIONS_INIT.
    /// @param[in] p_initial_nodes Unit-sphere seeds [p_node_count,3]. Pass NULL and p_node_count = 0
    ///     to use the current reference nodes.
    /// @param[in] p_node_count Number of explicitly supplied seeds.
    /// @param[in] p_fixed_count Number of leading seeds that retain their reference positions
    ///     and indices.
    /// @param[out] p_out_mesh Receives a mesh with physical vertices. Release it with
    ///     cpgeo_mesh_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_sample_mesh(const cpgeo_surface *p_surface,
                                                     const cpgeo_sampling_options *p_options, const double *p_initial_nodes, size_t p_node_count,
                                                     size_t p_fixed_count, const cpgeo_mesh **p_out_mesh);

    /// Releases a sample mesh and its vertex and triangle arrays.
    ///
    /// @param[in] p_mesh Top-level mesh returned by either sampling function or NULL.
    CPGEO_API void cpgeo_mesh_destroy(const cpgeo_mesh *p_mesh);

    /// Reconstructs using the fixed labels and generators owned by the surface.
    CPGEO_API cpgeo_status cpgeo_surface_reconstruct(cpgeo_surface *p_surface,
                                                     const cpgeo_reconstruction_options *p_options);

    typedef struct cpgeo_symmetric_mesh
    {
        cpgeo_mesh m_mesh;
        cpgeo_symmetry_map m_correspondence;
    } cpgeo_symmetric_mesh;

    /// Builds a mirror generator for a coordinate plane.
    /// @param[in] p_axis Plane normal axis. X selects YZ, Y selects XZ and Z selects XY.
    /// @param[in] p_offset Plane coordinate in model units.
    /// @param[out] p_out_generator Required caller-owned row-major affine matrix [3,4].
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_symmetry_mirror_axis(cpgeo_axis p_axis, double p_offset,
                                                     double *p_out_generator);

    /// Builds a mirror generator for dot(unit(normal), point) = offset.
    /// @param[in] p_normal Required finite nonzero plane normal [3], normalized internally.
    /// @param[in] p_offset Signed physical distance from the origin along the unit normal.
    /// @param[out] p_out_generator Required caller-owned row-major affine matrix [3,4].
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_symmetry_mirror_plane(const double *p_normal, double p_offset,
                                                      double *p_out_generator);

    /// Builds one right-hand rotation step around a coordinate-axis direction.
    /// @param[in] p_axis Positive coordinate-axis direction.
    /// @param[in] p_point Finite physical point [3] on the axis. NULL selects the origin.
    /// @param[in] p_periods Sector count, at least two. The angle is 2*pi/p_periods radians.
    /// @param[out] p_out_generator Required caller-owned row-major affine matrix [3,4].
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_symmetry_rotation_axis(cpgeo_axis p_axis, const double *p_point,
                                                        size_t p_periods, double *p_out_generator);

    /// Builds one right-hand rotation step around an arbitrary physical axis.
    /// @param[in] p_direction Required finite nonzero axis direction [3], normalized internally.
    /// @param[in] p_point Finite physical point [3] on the axis. NULL selects the origin.
    /// @param[in] p_periods Sector count, at least two. The angle is 2*pi/p_periods radians.
    /// @param[out] p_out_generator Required caller-owned row-major affine matrix [3,4].
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_symmetry_rotation(const double *p_direction, const double *p_point,
                                                  size_t p_periods, double *p_out_generator);

    /// Computes a stitched mesh for the specified mirror and rotation generators.
    /// Dynamic programming enforces edge incidence, winding and normal compatibility.
    /// Infeasible seams report CPGEO_NUMERICAL_FAILURE.
    /// @param[in] p_surface Source surface.
    /// @param[in] p_group Finite group generators, spacing, primary direction and fixed controls.
    /// @param[out] p_out_mesh Owned mesh and map. Release with cpgeo_symmetric_mesh_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_symmetry_preview(const cpgeo_surface *p_surface,
        const cpgeo_symmetry_group *p_group, const cpgeo_symmetric_mesh **p_out_mesh);

    /// Commits the stitched mesh and map in one surface update.
    /// @param[in,out] p_surface Surface receiving the mesh and correspondence.
    /// @param[in] p_group Finite group generators, spacing, primary direction and fixed controls.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_symmetry_apply(cpgeo_surface *p_surface, const cpgeo_symmetry_group *p_group);

    /// Releases a symmetry preview, including its mesh and correspondence.
    ///
    /// @param[in] p_mesh Result of cpgeo_surface_symmetry_preview or NULL.
    CPGEO_API void cpgeo_symmetric_mesh_destroy(const cpgeo_symmetric_mesh *p_mesh);

    /* Bicubic patches use strictly increasing break values on [0,1]. Ends have
     * multiplicity four, internal knots one. Poles are in physical model units. */
    typedef struct cpgeo_spline_patch
    {
        size_t m_u_break_count;
        const double *m_u_breaks;
        size_t m_v_break_count;
        const double *m_v_breaks;
        const double *m_poles; /* [m_u_break_count+2,m_v_break_count+2,3] */
        int32_t m_root_face;   /* +X,-X,+Y,-Y,+Z,-Z in chart coordinates */
        double m_bounds[4];    /* u_min,u_max,v_min,v_max within root face */
        size_t m_source_node_count;
    } cpgeo_spline_patch;

    typedef struct cpgeo_axial_chart
    {
        double m_north[3];
        double m_tangent[3];
        double m_bitangent[3];
        double m_inverse_pole;
        double m_north_radius;
        double m_south_radius;
    } cpgeo_axial_chart;

    typedef struct cpgeo_spline_fit
    {
        size_t m_patch_count;
        const cpgeo_spline_patch *m_patches;
        const cpgeo_axial_chart *m_chart; /* NULL for standard cube-sphere */
        double m_max_error;
        double m_rms_error;
        double m_max_seam_angle_deg;
    } cpgeo_spline_fit;

    /// Fits bicubic patches within the requested sampled position tolerance.
    ///
    /// @param[in] p_surface Required surface to query.
    /// @param[in] p_options Position tolerance, span limit, and target control-node count per
    ///     patch. NULL selects CPGEO_FIT_OPTIONS_INIT.
    /// @param[out] p_out_fit Receives the patches and measured fit errors. Release it with
    ///     cpgeo_spline_fit_destroy.
    /// @return CPGEO_OK on success, or a cpgeo_status error code.
    CPGEO_API cpgeo_status cpgeo_surface_fit_spline_patches(const cpgeo_surface *p_surface,
                                                            const cpgeo_fit_options *p_options, const cpgeo_spline_fit **p_out_fit);

    /// Fits bicubic patches and writes one STEP solid in millimetres in a single kernel call.
    /// @param[in] p_surface Required surface to export.
    /// @param[in] p_path Nonempty, null-terminated UTF-8 destination path.
    /// @param[in] p_options Fitting settings. NULL selects CPGEO_FIT_OPTIONS_INIT.
    /// @return CPGEO_OK on success, CPGEO_BACKEND_UNAVAILABLE for builds without Gmsh,
    ///     CPGEO_IO_ERROR for file errors, or another cpgeo_status.
    CPGEO_API cpgeo_status cpgeo_surface_export_step(const cpgeo_surface *p_surface, const char *p_path,
                                                     const cpgeo_fit_options *p_options);

    /// Writes a STEP solid from the bicubic patches using the Gmsh shared library.
    /// @param[in] p_fit Library-owned or caller-provided fit. Its patch arrays are borrowed
    ///     for this call. Each direction requires 2 to 129 break values.
    /// @param[in] p_path Nonempty, null-terminated UTF-8 destination path.
    /// @return CPGEO_OK on success, CPGEO_BACKEND_UNAVAILABLE for builds without Gmsh,
    ///     CPGEO_IO_ERROR for file errors, or another cpgeo_status.
    CPGEO_API cpgeo_status cpgeo_spline_fit_write_step(const cpgeo_spline_fit *p_fit, const char *p_path);

    /// Releases the patches, chart, and other storage owned by a fit.
    ///
    /// @param[in] p_fit Fit returned by cpgeo_surface_fit_spline_patches or NULL.
    CPGEO_API void cpgeo_spline_fit_destroy(const cpgeo_spline_fit *p_fit);

#ifdef __cplusplus
}
#endif
#endif
