"""Typed bindings to the public CPGEO C99 interface."""

import ctypes
import operator
import os
import sys
from typing import NamedTuple
from pathlib import Path

import numpy

Pointer = ctypes.POINTER
Size, Int, Double = ctypes.c_size_t, ctypes.c_int32, ctypes.c_double
Doubles, Indices, Handle = Pointer(Double), Pointer(Int), ctypes.c_void_p


class SurfaceOptions(ctypes.Structure):
    _fields_ = [("m_influence_count", Size)]


class Sampling(ctypes.Structure):
    _fields_ = [("m_seed_size", Double), ("m_sweeps", Size)]


class Reconstruction(ctypes.Structure):
    _fields_ = [("m_sampling", Sampling), ("m_fit_controls", Int), ("m_alpha", Double)]


class FitOptions(ctypes.Structure):
    _fields_ = [("m_tolerance", Double), ("m_max_spans", Size), ("m_target_nodes", Size)]


class Mirror(ctypes.Structure):
    _fields_ = [("m_plane", Int), ("m_offset", Double), ("m_keep_positive", Int)]


class Rotation(ctypes.Structure):
    _fields_ = [("m_periods", Size)]


class Mesh(ctypes.Structure):
    _fields_ = [
        ("m_vertex_count", Size),
        ("m_vertices", Doubles),
        ("m_triangle_count", Size),
        ("m_triangles", Indices),
    ]


class SymmetryMap(ctypes.Structure):
    _fields_ = [("m_rows", Size), ("m_columns", Size), ("m_indices", Indices)]


class Snapshot(ctypes.Structure):
    _fields_ = [
        ("m_mesh", Mesh),
        ("m_nodes", Doubles),
        ("m_thresholds", Doubles),
        ("m_symmetry", SymmetryMap),
        ("m_options", SurfaceOptions),
    ]


class SymmetricMesh(ctypes.Structure):
    _fields_ = [("m_mesh", Mesh), ("m_symmetry", SymmetryMap)]


class Evaluation(ctypes.Structure):
    _fields_ = [("m_positions", Doubles), ("m_first", Doubles), ("m_second", Doubles)]


class Basis(ctypes.Structure):
    _fields_ = [
        ("m_rows", Size),
        ("m_entries", Size),
        ("m_offsets", Pointer(Size)),
        ("m_indices", Indices),
        ("m_value", Doubles),
        ("m_first", Doubles),
        ("m_second", Doubles),
    ]


class Patch(ctypes.Structure):
    _fields_ = [
        ("m_u_break_count", Size),
        ("m_u_breaks", Doubles),
        ("m_v_break_count", Size),
        ("m_v_breaks", Doubles),
        ("m_poles", Doubles),
        ("m_face", Int),
        ("m_bounds", Double * 4),
        ("m_nodes", Size),
    ]


class Chart(ctypes.Structure):
    _fields_ = [
        ("m_north", Double * 3),
        ("m_tangent", Double * 3),
        ("m_bitangent", Double * 3),
        ("m_inverse_pole", Double),
        ("m_north_radius", Double),
        ("m_south_radius", Double),
    ]


class Fit(ctypes.Structure):
    _fields_ = [
        ("m_count", Size),
        ("m_patches", Pointer(Patch)),
        ("m_chart", Pointer(Chart)),
        ("m_max_error", Double),
        ("m_rms_error", Double),
        ("m_max_seam_angle_deg", Double),
    ]


def _load():
    """Find the packaged library or the local out-of-source development build."""
    name = {"win32": "cpgeo.dll", "darwin": "libcpgeo.dylib"}.get(
        sys.platform, "libcpgeo.so"
    )
    package = Path(__file__).resolve().parent
    explicit = os.environ.get("CPGEO_LIBRARY")
    folders = (
        package / "bin",
        package.parents[2] / "build/native/lib",
        package.parents[2] / "build/native/bin",
    )
    candidates = [Path(explicit)] if explicit else [folder / name for folder in folders]
    for path in candidates:
        if path.is_file():
            library = ctypes.CDLL(str(path.resolve()))
            library.cpgeo_abi_version.argtypes = []
            library.cpgeo_abi_version.restype = ctypes.c_uint32
            if library.cpgeo_abi_version() != 1:
                raise ImportError(f"Unsupported CPGEO ABI in {path}")
            return library
    raise ImportError("Build the CPGEO native library or set CPGEO_LIBRARY to its path")


_native_library = _load()
FitHandle = Pointer(Fit)
EvaluationArrays = numpy.ndarray | tuple[numpy.ndarray, ...]


class BasisValue(NamedTuple):
    m_query_point_offsets: numpy.ndarray
    m_control_indices: numpy.ndarray
    m_value: numpy.ndarray
    m_first: numpy.ndarray | None
    m_second: numpy.ndarray | None


class SurfaceSnapshot(NamedTuple):
    m_control_points: numpy.ndarray
    m_triangles: numpy.ndarray
    m_reference_nodes: numpy.ndarray
    m_thresholds: numpy.ndarray
    m_correspondence: numpy.ndarray
    m_influence_count: int


def _check_status(p_status, p_function, p_arguments):
    """Translate a cpgeo_status returned by a declared C function."""
    if p_status:
        error, reason = {
            1: (ValueError, "invalid argument"),
            2: (ValueError, "numerical failure"),
            3: (MemoryError, "out of memory"),
            4: (NotImplementedError, "backend unavailable"),
            5: (OSError, "I/O error"),
        }.get(p_status, (RuntimeError, "internal error"))
        raise error(f"{p_function.__name__.removeprefix('cpgeo_')}: {reason}")
    return p_status


_native_library.cpgeo_set_max_threads.argtypes = [Size]
_native_library.cpgeo_set_max_threads.restype = ctypes.c_int
_native_library.cpgeo_set_max_threads.errcheck = _check_status

_native_library.cpgeo_get_max_threads.argtypes = [Pointer(Size)]
_native_library.cpgeo_get_max_threads.restype = ctypes.c_int
_native_library.cpgeo_get_max_threads.errcheck = _check_status

_native_library.cpgeo_surface_create.argtypes = [Pointer(Mesh), Pointer(SurfaceOptions), Pointer(Handle)]
_native_library.cpgeo_surface_create.restype = ctypes.c_int
_native_library.cpgeo_surface_create.errcheck = _check_status

_native_library.cpgeo_surface_destroy.argtypes = [Handle]
_native_library.cpgeo_surface_destroy.restype = None

_native_library.cpgeo_snapshot_create.argtypes = [Handle, Pointer(Pointer(Snapshot))]
_native_library.cpgeo_snapshot_create.restype = ctypes.c_int
_native_library.cpgeo_snapshot_create.errcheck = _check_status

_native_library.cpgeo_snapshot_destroy.argtypes = [Pointer(Snapshot)]
_native_library.cpgeo_snapshot_destroy.restype = None

_native_library.cpgeo_surface_set_control_points.argtypes = [Handle, Doubles, Size]
_native_library.cpgeo_surface_set_control_points.restype = ctypes.c_int
_native_library.cpgeo_surface_set_control_points.errcheck = _check_status

_native_library.cpgeo_surface_replace_control_mesh.argtypes = [Handle, Pointer(Mesh)]
_native_library.cpgeo_surface_replace_control_mesh.restype = ctypes.c_int
_native_library.cpgeo_surface_replace_control_mesh.errcheck = _check_status

_native_library.cpgeo_reference_to_uv.argtypes = [Doubles, Size, Doubles]
_native_library.cpgeo_reference_to_uv.restype = ctypes.c_int
_native_library.cpgeo_reference_to_uv.errcheck = _check_status

_native_library.cpgeo_uv_to_reference.argtypes = [Doubles, Size, Evaluation]
_native_library.cpgeo_uv_to_reference.restype = ctypes.c_int
_native_library.cpgeo_uv_to_reference.errcheck = _check_status

_native_library.cpgeo_surface_evaluate_reference.argtypes = [Handle, Doubles, Size, Evaluation]
_native_library.cpgeo_surface_evaluate_reference.restype = ctypes.c_int
_native_library.cpgeo_surface_evaluate_reference.errcheck = _check_status

_native_library.cpgeo_surface_evaluate_uv.argtypes = [Handle, Doubles, Size, Evaluation]
_native_library.cpgeo_surface_evaluate_uv.restype = ctypes.c_int
_native_library.cpgeo_surface_evaluate_uv.errcheck = _check_status

_native_library.cpgeo_surface_basis_reference.argtypes = [
    Handle,
    Doubles,
    Size,
    ctypes.c_int,
    Pointer(Pointer(Basis)),
]
_native_library.cpgeo_surface_basis_reference.restype = ctypes.c_int
_native_library.cpgeo_surface_basis_reference.errcheck = _check_status

_native_library.cpgeo_surface_basis_uv.argtypes = [Handle, Doubles, Size, ctypes.c_int, Pointer(Pointer(Basis))]
_native_library.cpgeo_surface_basis_uv.restype = ctypes.c_int
_native_library.cpgeo_surface_basis_uv.errcheck = _check_status

_native_library.cpgeo_basis_value_destroy.argtypes = [Pointer(Basis)]
_native_library.cpgeo_basis_value_destroy.restype = None

_native_library.cpgeo_triangulate_reference.argtypes = [Doubles, Size, Pointer(Pointer(Mesh))]
_native_library.cpgeo_triangulate_reference.restype = ctypes.c_int
_native_library.cpgeo_triangulate_reference.errcheck = _check_status

_native_library.cpgeo_optimize_mesh_edges.argtypes = [Pointer(Mesh), Size, Pointer(Pointer(Mesh))]
_native_library.cpgeo_optimize_mesh_edges.restype = ctypes.c_int
_native_library.cpgeo_optimize_mesh_edges.errcheck = _check_status

_native_library.cpgeo_surface_sample_reference_mesh.argtypes = [
    Handle,
    Pointer(Sampling),
    Doubles,
    Size,
    Size,
    Pointer(Pointer(Mesh)),
]
_native_library.cpgeo_surface_sample_reference_mesh.restype = ctypes.c_int
_native_library.cpgeo_surface_sample_reference_mesh.errcheck = _check_status

_native_library.cpgeo_surface_sample_mesh.argtypes = [
    Handle,
    Pointer(Sampling),
    Doubles,
    Size,
    Size,
    Pointer(Pointer(Mesh)),
]
_native_library.cpgeo_surface_sample_mesh.restype = ctypes.c_int
_native_library.cpgeo_surface_sample_mesh.errcheck = _check_status

_native_library.cpgeo_mesh_destroy.argtypes = [Pointer(Mesh)]
_native_library.cpgeo_mesh_destroy.restype = None

_native_library.cpgeo_surface_reconstruct.argtypes = [
    Handle,
    Pointer(Reconstruction),
    Indices,
    Size,
    Indices,
]
_native_library.cpgeo_surface_reconstruct.restype = ctypes.c_int
_native_library.cpgeo_surface_reconstruct.errcheck = _check_status

_native_library.cpgeo_surface_symmetry_mirror_preview.argtypes = [
    Handle,
    Pointer(Mirror),
    Pointer(Pointer(SymmetricMesh)),
]
_native_library.cpgeo_surface_symmetry_mirror_preview.restype = ctypes.c_int
_native_library.cpgeo_surface_symmetry_mirror_preview.errcheck = _check_status

_native_library.cpgeo_surface_symmetry_mirror_apply.argtypes = [Handle, Pointer(Mirror)]
_native_library.cpgeo_surface_symmetry_mirror_apply.restype = ctypes.c_int
_native_library.cpgeo_surface_symmetry_mirror_apply.errcheck = _check_status

_native_library.cpgeo_surface_symmetry_rotational_preview.argtypes = [
    Handle,
    Pointer(Rotation),
    Pointer(Pointer(SymmetricMesh)),
]
_native_library.cpgeo_surface_symmetry_rotational_preview.restype = ctypes.c_int
_native_library.cpgeo_surface_symmetry_rotational_preview.errcheck = _check_status

_native_library.cpgeo_surface_symmetry_rotational_apply.argtypes = [Handle, Pointer(Rotation)]
_native_library.cpgeo_surface_symmetry_rotational_apply.restype = ctypes.c_int
_native_library.cpgeo_surface_symmetry_rotational_apply.errcheck = _check_status

_native_library.cpgeo_symmetric_mesh_destroy.argtypes = [Pointer(SymmetricMesh)]
_native_library.cpgeo_symmetric_mesh_destroy.restype = None

_native_library.cpgeo_surface_fit_spline_patches.argtypes = [Handle, Pointer(FitOptions), Pointer(FitHandle)]
_native_library.cpgeo_surface_fit_spline_patches.restype = ctypes.c_int
_native_library.cpgeo_surface_fit_spline_patches.errcheck = _check_status

_native_library.cpgeo_spline_fit_destroy.argtypes = [FitHandle]
_native_library.cpgeo_spline_fit_destroy.restype = None


def size(p_value):
    p_value = operator.index(p_value)
    if not 0 <= p_value <= Size(-1).value:
        raise ValueError("Expected a nonnegative size_t")
    return p_value


def array(p_value, p_width=None, p_integer=False):
    values = numpy.asarray(p_value)
    if (
        p_integer
        and values.size
        and (
            values.dtype.kind not in "iu"
            or values.min() < 0
            or values.max() > 2**31 - 1
        )
    ):
        raise ValueError("Indices must fit nonnegative int32")
    if p_width is not None and (values.ndim != 2 or values.shape[1] != p_width):
        raise ValueError(f"Expected an (N,{p_width}) array")
    return numpy.ascontiguousarray(values, dtype=numpy.int32 if p_integer else numpy.float64)


def array_data_pointer(p_array_buffer):
    return p_array_buffer.ctypes.data_as(Indices if p_array_buffer.dtype == numpy.int32 else Doubles)


def copy(p_pointer, p_shape):
    """Copy a result before releasing its native owner, including empty arrays."""
    if 0 in p_shape:
        return numpy.empty(p_shape, dtype=numpy.dtype(p_pointer._type_))
    return numpy.ctypeslib.as_array(p_pointer, shape=p_shape).copy()


def unpack_mesh(p_mesh):
    return copy(p_mesh.m_vertices, (p_mesh.m_vertex_count, 3)), copy(
        p_mesh.m_triangles, (p_mesh.m_triangle_count, 3)
    )


def unpack_map(p_mapping):
    return copy(p_mapping.m_indices, (p_mapping.m_rows, p_mapping.m_columns))


def _order(p_order):
    if p_order not in (0, 1, 2):
        raise ValueError("Derivative order must be 0, 1 or 2")
    return int(p_order)


def set_max_threads(p_count: int) -> None:
    """Set the process-wide native worker budget. Zero selects the runtime default."""
    _native_library.cpgeo_set_max_threads(size(p_count))


def get_max_threads() -> int:
    """Return the configured process-wide native worker budget."""
    count = Size()
    _native_library.cpgeo_get_max_threads(ctypes.byref(count))
    return count.value


def surface_create(
    p_control_points: numpy.ndarray, p_triangles: numpy.ndarray, p_influence_count: int = 20
) -> Handle:
    """Create a surface from physical control points and their oriented triangles."""
    points = array(p_control_points, 3)
    faces = array(p_triangles, 3, p_integer=True)
    mesh = Mesh(len(points), array_data_pointer(points), len(faces), array_data_pointer(faces))
    options = SurfaceOptions(size(p_influence_count))
    handle = Handle()
    _native_library.cpgeo_surface_create(ctypes.byref(mesh), ctypes.byref(options), ctypes.byref(handle))
    return handle


def surface_destroy(p_handle: Handle) -> None:
    """Release an owned surface handle."""
    _native_library.cpgeo_surface_destroy(p_handle)


def snapshot_create(p_handle: Handle) -> SurfaceSnapshot:
    """Copy the control mesh, reference data and symmetry groups in a single read."""
    result = Pointer(Snapshot)()
    _native_library.cpgeo_snapshot_create(p_handle, ctypes.byref(result))
    try:
        snapshot = result.contents
        points, faces = unpack_mesh(snapshot.m_mesh)
        vertex_count = len(points)
        return SurfaceSnapshot(
            points,
            faces,
            copy(snapshot.m_nodes, (vertex_count, 3)),
            copy(snapshot.m_thresholds, (vertex_count,)),
            unpack_map(snapshot.m_symmetry),
            snapshot.m_options.m_influence_count,
        )
    finally:
        _native_library.cpgeo_snapshot_destroy(result)


def surface_set_control_points(p_handle: Handle, p_control_points: numpy.ndarray) -> None:
    """Update the physical positions of the current controls."""
    points = array(p_control_points, 3)
    _native_library.cpgeo_surface_set_control_points(p_handle, array_data_pointer(points), len(points))


def surface_replace_control_mesh(
    p_handle: Handle, p_control_points: numpy.ndarray, p_triangles: numpy.ndarray
) -> None:
    """Replace the control mesh and rebuild its reference parameterization."""
    points = array(p_control_points, 3)
    faces = array(p_triangles, 3, p_integer=True)
    mesh = Mesh(len(points), array_data_pointer(points), len(faces), array_data_pointer(faces))
    _native_library.cpgeo_surface_replace_control_mesh(p_handle, ctypes.byref(mesh))


def _evaluation_buffers(p_count, p_derivative):
    """Allocate the position and derivative arrays requested by the evaluation order."""
    order = _order(p_derivative)
    arrays = tuple(numpy.empty((p_count, 3) + (2,) * derivative_order) for derivative_order in range(order + 1))
    buffers = Evaluation(*(array_data_pointer(derivative_buffer) for derivative_buffer in arrays))
    return buffers, arrays[0] if order == 0 else arrays


def reference_to_uv(p_points: numpy.ndarray) -> numpy.ndarray:
    """Project unit-sphere sites to the fixed UV chart."""
    sites = array(p_points, 3)
    uv_points = numpy.empty((len(sites), 2))
    _native_library.cpgeo_reference_to_uv(array_data_pointer(sites), len(sites), array_data_pointer(uv_points))
    return uv_points


def uv_to_reference(p_points: numpy.ndarray, p_derivative: int = 0) -> EvaluationArrays:
    """Lift UV sites to the reference sphere through the requested derivative order."""
    uv_points = array(p_points, 2)
    output, arrays = _evaluation_buffers(len(uv_points), p_derivative)
    _native_library.cpgeo_uv_to_reference(array_data_pointer(uv_points), len(uv_points), output)
    return arrays


def surface_evaluate_reference(
    p_handle: Handle, p_points: numpy.ndarray, p_derivative: int = 0
) -> EvaluationArrays:
    """Evaluate the physical surface at reference-sphere sites."""
    sites = array(p_points, 3)
    output, arrays = _evaluation_buffers(len(sites), p_derivative)
    _native_library.cpgeo_surface_evaluate_reference(p_handle, array_data_pointer(sites), len(sites), output)
    return arrays


def surface_evaluate_uv(
    p_handle: Handle, p_points: numpy.ndarray, p_derivative: int = 0
) -> EvaluationArrays:
    """Evaluate the physical surface at fixed-chart UV sites."""
    uv_points = array(p_points, 2)
    output, arrays = _evaluation_buffers(len(uv_points), p_derivative)
    _native_library.cpgeo_surface_evaluate_uv(p_handle, array_data_pointer(uv_points), len(uv_points), output)
    return arrays


def _take_basis(p_result, p_order):
    """Copy a sparse basis result into NumPy arrays and release its native storage."""
    try:
        basis = p_result.contents
        entry_count = basis.m_entries
        return BasisValue(
            copy(basis.m_offsets, (basis.m_rows + 1,)),
            copy(basis.m_indices, (entry_count,)),
            copy(basis.m_value, (entry_count,)),
            copy(basis.m_first, (entry_count, 2)) if p_order >= 1 else None,
            copy(basis.m_second, (entry_count, 2, 2)) if p_order >= 2 else None,
        )
    finally:
        _native_library.cpgeo_basis_value_destroy(p_result)


def surface_basis_reference(
    p_handle: Handle, p_points: numpy.ndarray, p_derivative: int = 0
) -> BasisValue:
    """Evaluate sparse weights and UV derivatives at reference-sphere sites."""
    sites = array(p_points, 3)
    order = _order(p_derivative)
    result = Pointer(Basis)()
    _native_library.cpgeo_surface_basis_reference(
        p_handle, array_data_pointer(sites), len(sites), order, ctypes.byref(result)
    )
    return _take_basis(result, order)


def surface_basis_uv(
    p_handle: Handle, p_points: numpy.ndarray, p_derivative: int = 0
) -> BasisValue:
    """Evaluate sparse weights and their derivatives at UV sites."""
    uv_points = array(p_points, 2)
    order = _order(p_derivative)
    result = Pointer(Basis)()
    _native_library.cpgeo_surface_basis_uv(p_handle, array_data_pointer(uv_points), len(uv_points), order, ctypes.byref(result))
    return _take_basis(result, order)


def _take_mesh(p_result):
    """Copy the vertices and faces of an owned mesh, then release it."""
    try:
        return unpack_mesh(p_result.contents)
    finally:
        _native_library.cpgeo_mesh_destroy(p_result)


def triangulate_reference(p_sphere_points: numpy.ndarray) -> numpy.ndarray:
    """Triangulate distinct unit-sphere sites, preserving their original indices."""
    points = array(p_sphere_points).reshape(-1, 3)
    result = Pointer(Mesh)()
    _native_library.cpgeo_triangulate_reference(array_data_pointer(points), len(points), ctypes.byref(result))
    try:
        mesh = result.contents
        return copy(mesh.m_triangles, (mesh.m_triangle_count, 3))
    finally:
        _native_library.cpgeo_mesh_destroy(result)


def optimize_mesh_edges(
    p_vertices: numpy.ndarray, p_faces: numpy.ndarray, p_max_iterations: int = 100
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Improve physical triangle angles while preserving vertex order."""
    points = array(p_vertices, 3)
    triangles = array(p_faces, 3, p_integer=True)
    source = Mesh(len(points), array_data_pointer(points), len(triangles), array_data_pointer(triangles))
    result = Pointer(Mesh)()
    _native_library.cpgeo_optimize_mesh_edges(
        ctypes.byref(source), size(p_max_iterations), ctypes.byref(result)
    )
    return _take_mesh(result)


def surface_sample_mesh(
    p_handle: Handle,
    p_seed_size: float = 1.0,
    p_smoothing_sweeps: int = 10,
    p_initial_nodes: numpy.ndarray | None = None,
    p_fixed_count: int = 0,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Sample the physical surface, optionally preserving a prefix of the seeds."""
    seeds = numpy.empty((0, 3)) if p_initial_nodes is None else array(p_initial_nodes, 3)
    options = Sampling(p_seed_size, size(p_smoothing_sweeps))
    result = Pointer(Mesh)()
    _native_library.cpgeo_surface_sample_mesh(
        p_handle,
        ctypes.byref(options),
        array_data_pointer(seeds),
        len(seeds),
        size(p_fixed_count),
        ctypes.byref(result),
    )
    return _take_mesh(result)


def surface_sample_reference_mesh(
    p_handle: Handle,
    p_seed_size: float = 1.0,
    p_smoothing_sweeps: int = 10,
    p_initial_nodes: numpy.ndarray | None = None,
    p_fixed_count: int = 0,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Sample the reference sphere, optionally preserving a prefix of the seeds."""
    seeds = numpy.empty((0, 3)) if p_initial_nodes is None else array(p_initial_nodes, 3)
    options = Sampling(p_seed_size, size(p_smoothing_sweeps))
    result = Pointer(Mesh)()
    _native_library.cpgeo_surface_sample_reference_mesh(
        p_handle,
        ctypes.byref(options),
        array_data_pointer(seeds),
        len(seeds),
        size(p_fixed_count),
        ctypes.byref(result),
    )
    return _take_mesh(result)


def surface_reconstruct(
    p_handle: Handle,
    p_seed_size: float = 1.0,
    p_smoothing_sweeps: int = 10,
    *,
    p_matching_alpha: float | None = 0.1,
    p_fixed_control_indices: numpy.ndarray | None = None,
) -> numpy.ndarray:
    """Rebuild the surface and return the new indices of the prescribed fixed controls."""
    fixed = array(
        [] if p_fixed_control_indices is None else p_fixed_control_indices, p_integer=True
    )
    if fixed.ndim != 1:
        raise ValueError("Expected one-dimensional fixed control indices")
    indices = numpy.empty_like(fixed)
    options = Reconstruction(
        Sampling(p_seed_size, size(p_smoothing_sweeps)),
        p_matching_alpha is not None,
        0.0 if p_matching_alpha is None else p_matching_alpha,
    )
    _native_library.cpgeo_surface_reconstruct(
        p_handle, ctypes.byref(options), array_data_pointer(fixed), len(fixed), array_data_pointer(indices)
    )
    return indices


def _take_preview(p_result):
    """Copy the preview mesh and correspondence before releasing their shared owner."""
    try:
        preview = p_result.contents
        return (*unpack_mesh(preview.m_mesh), unpack_map(preview.m_symmetry))
    finally:
        _native_library.cpgeo_symmetric_mesh_destroy(p_result)


def _mirror_options(p_plane, p_plane_offset, p_keep_positive):
    return Mirror(("xy", "xz", "yz").index(p_plane), p_plane_offset, bool(p_keep_positive))


def surface_symmetry_mirror_preview(
    p_handle: Handle,
    p_plane: str = "yz",
    p_plane_offset: float = 0.0,
    p_keep_positive: bool = True,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Preview the mirrored mesh and its point pairs."""
    options = _mirror_options(p_plane, p_plane_offset, p_keep_positive)
    result = Pointer(SymmetricMesh)()
    _native_library.cpgeo_surface_symmetry_mirror_preview(
        p_handle, ctypes.byref(options), ctypes.byref(result)
    )
    return _take_preview(result)


def surface_symmetry_mirror_apply(
    p_handle: Handle,
    p_plane: str = "yz",
    p_plane_offset: float = 0.0,
    p_keep_positive: bool = True,
) -> None:
    """Commit mirror symmetry to the surface."""
    options = _mirror_options(p_plane, p_plane_offset, p_keep_positive)
    _native_library.cpgeo_surface_symmetry_mirror_apply(p_handle, ctypes.byref(options))


def surface_symmetry_rotational_preview(
    p_handle: Handle, p_periods: int = 2
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Preview the rotated mesh and its periodic point groups."""
    options = Rotation(size(p_periods))
    result = Pointer(SymmetricMesh)()
    _native_library.cpgeo_surface_symmetry_rotational_preview(
        p_handle, ctypes.byref(options), ctypes.byref(result)
    )
    return _take_preview(result)


def surface_symmetry_rotational_apply(p_handle: Handle, p_periods: int = 2) -> None:
    """Commit rotational symmetry to the surface."""
    options = Rotation(size(p_periods))
    _native_library.cpgeo_surface_symmetry_rotational_apply(p_handle, ctypes.byref(options))


def surface_fit_spline_patches(
    p_handle: Handle,
    p_tolerance: float = 0.01,
    *,
    p_max_spans: int = 64,
    p_target_nodes: int = 64,
) -> FitHandle:
    """Fit spline patches and return a handle owned by the caller."""
    options = FitOptions(p_tolerance, size(p_max_spans), size(p_target_nodes))
    result = FitHandle()
    _native_library.cpgeo_surface_fit_spline_patches(p_handle, ctypes.byref(options), ctypes.byref(result))
    return result


def spline_fit_destroy(p_handle: FitHandle) -> None:
    """Release a native patch fit."""
    _native_library.cpgeo_spline_fit_destroy(p_handle)
