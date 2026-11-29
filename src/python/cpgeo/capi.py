"""Typed bindings to the public CPGEO C99 interface."""

import ctypes as C
import operator
import os
import sys
from typing import NamedTuple
from pathlib import Path

import numpy as np

P = C.POINTER
Size, Int, Double = C.c_size_t, C.c_int32, C.c_double
Doubles, Indices, Handle = P(Double), P(Int), C.c_void_p


class SurfaceOptions(C.Structure):
    _fields_ = [("influence_count", Size)]


class Sampling(C.Structure):
    _fields_ = [("seed_size", Double), ("sweeps", Size)]


class Reconstruction(C.Structure):
    _fields_ = [("sampling", Sampling), ("fit_controls", Int), ("alpha", Double)]


class FitOptions(C.Structure):
    _fields_ = [("tolerance", Double), ("max_spans", Size), ("target_nodes", Size)]


class Mirror(C.Structure):
    _fields_ = [("plane", Int), ("offset", Double), ("keep_positive", Int)]


class Rotation(C.Structure):
    _fields_ = [("periods", Size)]


class Mesh(C.Structure):
    _fields_ = [
        ("vertex_count", Size),
        ("vertices", Doubles),
        ("triangle_count", Size),
        ("triangles", Indices),
    ]


class SymmetryMap(C.Structure):
    _fields_ = [("rows", Size), ("columns", Size), ("indices", Indices)]


class Snapshot(C.Structure):
    _fields_ = [
        ("mesh", Mesh),
        ("nodes", Doubles),
        ("thresholds", Doubles),
        ("symmetry", SymmetryMap),
        ("options", SurfaceOptions),
    ]


class SymmetricMesh(C.Structure):
    _fields_ = [("mesh", Mesh), ("symmetry", SymmetryMap)]


class Evaluation(C.Structure):
    _fields_ = [("positions", Doubles), ("first", Doubles), ("second", Doubles)]


class Basis(C.Structure):
    _fields_ = [
        ("rows", Size),
        ("entries", Size),
        ("offsets", P(Size)),
        ("indices", Indices),
        ("value", Doubles),
        ("first", Doubles),
        ("second", Doubles),
    ]


class Patch(C.Structure):
    _fields_ = [
        ("nu", Size),
        ("u", Doubles),
        ("nv", Size),
        ("v", Doubles),
        ("poles", Doubles),
        ("face", Int),
        ("bounds", Double * 4),
        ("nodes", Size),
    ]


class Chart(C.Structure):
    _fields_ = [
        ("north", Double * 3),
        ("tangent", Double * 3),
        ("bitangent", Double * 3),
        ("inverse_pole", Double),
        ("north_radius", Double),
        ("south_radius", Double),
    ]


class Fit(C.Structure):
    _fields_ = [
        ("count", Size),
        ("patches", P(Patch)),
        ("chart", P(Chart)),
        ("max_error", Double),
        ("rms_error", Double),
        ("max_seam_angle_deg", Double),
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
            library = C.CDLL(str(path.resolve()))
            library.cpgeo_abi_version.argtypes = []
            library.cpgeo_abi_version.restype = C.c_uint32
            if library.cpgeo_abi_version() != 1:
                raise ImportError(f"Unsupported CPGEO ABI in {path}")
            return library
    raise ImportError("Build the CPGEO native library or set CPGEO_LIBRARY to its path")


_lib = _load()
FitHandle = P(Fit)
EvaluationArrays = np.ndarray | tuple[np.ndarray, ...]


class BasisValue(NamedTuple):
    query_point_offsets: np.ndarray
    control_indices: np.ndarray
    value: np.ndarray
    first: np.ndarray | None
    second: np.ndarray | None


class SurfaceSnapshot(NamedTuple):
    control_points: np.ndarray
    triangles: np.ndarray
    reference_nodes: np.ndarray
    thresholds: np.ndarray
    correspondence: np.ndarray
    influence_count: int


def _check_status(status, function, arguments):
    """Translate a cpgeo_status returned by a declared C function."""
    if status:
        error, reason = {
            1: (ValueError, "invalid argument"),
            2: (ValueError, "numerical failure"),
            3: (MemoryError, "out of memory"),
            4: (NotImplementedError, "STEP backend unavailable"),
            5: (OSError, "I/O error"),
        }.get(status, (RuntimeError, "internal error"))
        raise error(f"{function.__name__.removeprefix('cpgeo_')}: {reason}")
    return status


_lib.cpgeo_set_max_threads.argtypes = [Size]
_lib.cpgeo_set_max_threads.restype = C.c_int
_lib.cpgeo_set_max_threads.errcheck = _check_status

_lib.cpgeo_get_max_threads.argtypes = [P(Size)]
_lib.cpgeo_get_max_threads.restype = C.c_int
_lib.cpgeo_get_max_threads.errcheck = _check_status

_lib.cpgeo_surface_create.argtypes = [P(Mesh), P(SurfaceOptions), P(Handle)]
_lib.cpgeo_surface_create.restype = C.c_int
_lib.cpgeo_surface_create.errcheck = _check_status

_lib.cpgeo_surface_destroy.argtypes = [Handle]
_lib.cpgeo_surface_destroy.restype = None

_lib.cpgeo_snapshot_create.argtypes = [Handle, P(P(Snapshot))]
_lib.cpgeo_snapshot_create.restype = C.c_int
_lib.cpgeo_snapshot_create.errcheck = _check_status

_lib.cpgeo_snapshot_destroy.argtypes = [P(Snapshot)]
_lib.cpgeo_snapshot_destroy.restype = None

_lib.cpgeo_surface_set_control_points.argtypes = [Handle, Doubles, Size]
_lib.cpgeo_surface_set_control_points.restype = C.c_int
_lib.cpgeo_surface_set_control_points.errcheck = _check_status

_lib.cpgeo_surface_replace_control_mesh.argtypes = [Handle, P(Mesh)]
_lib.cpgeo_surface_replace_control_mesh.restype = C.c_int
_lib.cpgeo_surface_replace_control_mesh.errcheck = _check_status

_lib.cpgeo_reference_to_uv.argtypes = [Doubles, Size, Doubles]
_lib.cpgeo_reference_to_uv.restype = C.c_int
_lib.cpgeo_reference_to_uv.errcheck = _check_status

_lib.cpgeo_uv_to_reference.argtypes = [Doubles, Size, Evaluation]
_lib.cpgeo_uv_to_reference.restype = C.c_int
_lib.cpgeo_uv_to_reference.errcheck = _check_status

_lib.cpgeo_surface_evaluate_reference.argtypes = [Handle, Doubles, Size, Evaluation]
_lib.cpgeo_surface_evaluate_reference.restype = C.c_int
_lib.cpgeo_surface_evaluate_reference.errcheck = _check_status

_lib.cpgeo_surface_evaluate_uv.argtypes = [Handle, Doubles, Size, Evaluation]
_lib.cpgeo_surface_evaluate_uv.restype = C.c_int
_lib.cpgeo_surface_evaluate_uv.errcheck = _check_status

_lib.cpgeo_surface_basis_reference.argtypes = [
    Handle,
    Doubles,
    Size,
    C.c_int,
    P(P(Basis)),
]
_lib.cpgeo_surface_basis_reference.restype = C.c_int
_lib.cpgeo_surface_basis_reference.errcheck = _check_status

_lib.cpgeo_surface_basis_uv.argtypes = [Handle, Doubles, Size, C.c_int, P(P(Basis))]
_lib.cpgeo_surface_basis_uv.restype = C.c_int
_lib.cpgeo_surface_basis_uv.errcheck = _check_status

_lib.cpgeo_basis_value_destroy.argtypes = [P(Basis)]
_lib.cpgeo_basis_value_destroy.restype = None

_lib.cpgeo_triangulate_reference.argtypes = [Doubles, Size, P(P(Mesh))]
_lib.cpgeo_triangulate_reference.restype = C.c_int
_lib.cpgeo_triangulate_reference.errcheck = _check_status

_lib.cpgeo_optimize_mesh_edges.argtypes = [P(Mesh), Size, P(P(Mesh))]
_lib.cpgeo_optimize_mesh_edges.restype = C.c_int
_lib.cpgeo_optimize_mesh_edges.errcheck = _check_status

_lib.cpgeo_surface_sample_reference_mesh.argtypes = [
    Handle,
    P(Sampling),
    Doubles,
    Size,
    Size,
    P(P(Mesh)),
]
_lib.cpgeo_surface_sample_reference_mesh.restype = C.c_int
_lib.cpgeo_surface_sample_reference_mesh.errcheck = _check_status

_lib.cpgeo_surface_sample_mesh.argtypes = [
    Handle,
    P(Sampling),
    Doubles,
    Size,
    Size,
    P(P(Mesh)),
]
_lib.cpgeo_surface_sample_mesh.restype = C.c_int
_lib.cpgeo_surface_sample_mesh.errcheck = _check_status

_lib.cpgeo_mesh_destroy.argtypes = [P(Mesh)]
_lib.cpgeo_mesh_destroy.restype = None

_lib.cpgeo_surface_reconstruct.argtypes = [
    Handle,
    P(Reconstruction),
    Indices,
    Size,
    Indices,
]
_lib.cpgeo_surface_reconstruct.restype = C.c_int
_lib.cpgeo_surface_reconstruct.errcheck = _check_status

_lib.cpgeo_surface_symmetry_mirror_preview.argtypes = [
    Handle,
    P(Mirror),
    P(P(SymmetricMesh)),
]
_lib.cpgeo_surface_symmetry_mirror_preview.restype = C.c_int
_lib.cpgeo_surface_symmetry_mirror_preview.errcheck = _check_status

_lib.cpgeo_surface_symmetry_mirror_apply.argtypes = [Handle, P(Mirror)]
_lib.cpgeo_surface_symmetry_mirror_apply.restype = C.c_int
_lib.cpgeo_surface_symmetry_mirror_apply.errcheck = _check_status

_lib.cpgeo_surface_symmetry_rotational_preview.argtypes = [
    Handle,
    P(Rotation),
    P(P(SymmetricMesh)),
]
_lib.cpgeo_surface_symmetry_rotational_preview.restype = C.c_int
_lib.cpgeo_surface_symmetry_rotational_preview.errcheck = _check_status

_lib.cpgeo_surface_symmetry_rotational_apply.argtypes = [Handle, P(Rotation)]
_lib.cpgeo_surface_symmetry_rotational_apply.restype = C.c_int
_lib.cpgeo_surface_symmetry_rotational_apply.errcheck = _check_status

_lib.cpgeo_symmetric_mesh_destroy.argtypes = [P(SymmetricMesh)]
_lib.cpgeo_symmetric_mesh_destroy.restype = None

_lib.cpgeo_surface_fit_spline_patches.argtypes = [Handle, P(FitOptions), P(FitHandle)]
_lib.cpgeo_surface_fit_spline_patches.restype = C.c_int
_lib.cpgeo_surface_fit_spline_patches.errcheck = _check_status

_lib.cpgeo_spline_fit_destroy.argtypes = [FitHandle]
_lib.cpgeo_spline_fit_destroy.restype = None

_lib.cpgeo_write_step.argtypes = [FitHandle, C.c_char_p]
_lib.cpgeo_write_step.restype = C.c_int
_lib.cpgeo_write_step.errcheck = _check_status


def size(value):
    value = operator.index(value)
    if not 0 <= value <= Size(-1).value:
        raise ValueError("Expected a nonnegative size_t")
    return value


def array(value, width=None, integer=False):
    values = np.asarray(value)
    if (
        integer
        and values.size
        and (
            values.dtype.kind not in "iu"
            or values.min() < 0
            or values.max() > 2**31 - 1
        )
    ):
        raise ValueError("Indices must fit nonnegative int32")
    if width is not None and (values.ndim != 2 or values.shape[1] != width):
        raise ValueError(f"Expected an (N,{width}) array")
    return np.ascontiguousarray(values, dtype=np.int32 if integer else np.float64)


def ptr(a):
    return a.ctypes.data_as(Indices if a.dtype == np.int32 else Doubles)


def copy(pointer, shape):
    """Copy a result before releasing its native owner, including empty arrays."""
    if 0 in shape:
        return np.empty(shape, dtype=np.dtype(pointer._type_))
    return np.ctypeslib.as_array(pointer, shape=shape).copy()


def unpack_mesh(mesh):
    return copy(mesh.vertices, (mesh.vertex_count, 3)), copy(
        mesh.triangles, (mesh.triangle_count, 3)
    )


def unpack_map(mapping):
    return copy(mapping.indices, (mapping.rows, mapping.columns))


def _order(order):
    if order not in (0, 1, 2):
        raise ValueError("Derivative order must be 0, 1 or 2")
    return int(order)


def set_max_threads(count: int) -> None:
    """Set the process-wide native worker budget. Zero selects the runtime default."""
    _lib.cpgeo_set_max_threads(size(count))


def get_max_threads() -> int:
    """Return the configured process-wide native worker budget."""
    count = Size()
    _lib.cpgeo_get_max_threads(C.byref(count))
    return count.value


def surface_create(
    control_points: np.ndarray, triangles: np.ndarray, influence_count: int = 20
) -> Handle:
    """Create a surface from physical control points and their oriented triangles."""
    points = array(control_points, 3)
    faces = array(triangles, 3, integer=True)
    mesh = Mesh(len(points), ptr(points), len(faces), ptr(faces))
    options = SurfaceOptions(size(influence_count))
    handle = Handle()
    _lib.cpgeo_surface_create(C.byref(mesh), C.byref(options), C.byref(handle))
    return handle


def surface_destroy(handle: Handle) -> None:
    """Release an owned surface handle."""
    _lib.cpgeo_surface_destroy(handle)


def snapshot_create(handle: Handle) -> SurfaceSnapshot:
    """Copy the control mesh, reference data and symmetry groups in a single read."""
    result = P(Snapshot)()
    _lib.cpgeo_snapshot_create(handle, C.byref(result))
    try:
        s = result.contents
        points, faces = unpack_mesh(s.mesh)
        n = len(points)
        return SurfaceSnapshot(
            points,
            faces,
            copy(s.nodes, (n, 3)),
            copy(s.thresholds, (n,)),
            unpack_map(s.symmetry),
            s.options.influence_count,
        )
    finally:
        _lib.cpgeo_snapshot_destroy(result)


def surface_set_control_points(handle: Handle, control_points: np.ndarray) -> None:
    """Update the physical positions of the current controls."""
    points = array(control_points, 3)
    _lib.cpgeo_surface_set_control_points(handle, ptr(points), len(points))


def surface_replace_control_mesh(
    handle: Handle, control_points: np.ndarray, triangles: np.ndarray
) -> None:
    """Replace the control mesh and rebuild its reference parameterization."""
    points = array(control_points, 3)
    faces = array(triangles, 3, integer=True)
    mesh = Mesh(len(points), ptr(points), len(faces), ptr(faces))
    _lib.cpgeo_surface_replace_control_mesh(handle, C.byref(mesh))


def _evaluation_buffers(count, derivative):
    """Allocate the position and derivative arrays requested by the evaluation order."""
    order = _order(derivative)
    arrays = tuple(np.empty((count, 3) + (2,) * i) for i in range(order + 1))
    return Evaluation(*(ptr(a) for a in arrays)), arrays[0] if order == 0 else arrays


def reference_to_uv(points: np.ndarray) -> np.ndarray:
    """Project unit-sphere sites to the fixed UV chart."""
    sites = array(points, 3)
    uv = np.empty((len(sites), 2))
    _lib.cpgeo_reference_to_uv(ptr(sites), len(sites), ptr(uv))
    return uv


def uv_to_reference(points: np.ndarray, derivative: int = 0) -> EvaluationArrays:
    """Lift UV sites to the reference sphere through the requested derivative order."""
    uv = array(points, 2)
    output, arrays = _evaluation_buffers(len(uv), derivative)
    _lib.cpgeo_uv_to_reference(ptr(uv), len(uv), output)
    return arrays


def surface_evaluate_reference(
    handle: Handle, points: np.ndarray, derivative: int = 0
) -> EvaluationArrays:
    """Evaluate the physical surface at reference-sphere sites."""
    sites = array(points, 3)
    output, arrays = _evaluation_buffers(len(sites), derivative)
    _lib.cpgeo_surface_evaluate_reference(handle, ptr(sites), len(sites), output)
    return arrays


def surface_evaluate_uv(
    handle: Handle, points: np.ndarray, derivative: int = 0
) -> EvaluationArrays:
    """Evaluate the physical surface at fixed-chart UV sites."""
    uv = array(points, 2)
    output, arrays = _evaluation_buffers(len(uv), derivative)
    _lib.cpgeo_surface_evaluate_uv(handle, ptr(uv), len(uv), output)
    return arrays


def _take_basis(result, order):
    """Copy a sparse basis result into NumPy arrays and release its native storage."""
    try:
        b = result.contents
        n = b.entries
        return BasisValue(
            copy(b.offsets, (b.rows + 1,)),
            copy(b.indices, (n,)),
            copy(b.value, (n,)),
            copy(b.first, (n, 2)) if order >= 1 else None,
            copy(b.second, (n, 2, 2)) if order >= 2 else None,
        )
    finally:
        _lib.cpgeo_basis_value_destroy(result)


def surface_basis_reference(
    handle: Handle, points: np.ndarray, derivative: int = 0
) -> BasisValue:
    """Evaluate sparse weights and UV derivatives at reference-sphere sites."""
    sites = array(points, 3)
    order = _order(derivative)
    result = P(Basis)()
    _lib.cpgeo_surface_basis_reference(
        handle, ptr(sites), len(sites), order, C.byref(result)
    )
    return _take_basis(result, order)


def surface_basis_uv(
    handle: Handle, points: np.ndarray, derivative: int = 0
) -> BasisValue:
    """Evaluate sparse weights and their derivatives at UV sites."""
    uv = array(points, 2)
    order = _order(derivative)
    result = P(Basis)()
    _lib.cpgeo_surface_basis_uv(handle, ptr(uv), len(uv), order, C.byref(result))
    return _take_basis(result, order)


def _take_mesh(result):
    """Copy the vertices and faces of an owned mesh, then release it."""
    try:
        return unpack_mesh(result.contents)
    finally:
        _lib.cpgeo_mesh_destroy(result)


def triangulate_reference(sphere_points: np.ndarray) -> np.ndarray:
    """Triangulate distinct unit-sphere sites, preserving their original indices."""
    points = array(sphere_points).reshape(-1, 3)
    result = P(Mesh)()
    _lib.cpgeo_triangulate_reference(ptr(points), len(points), C.byref(result))
    try:
        mesh = result.contents
        return copy(mesh.triangles, (mesh.triangle_count, 3))
    finally:
        _lib.cpgeo_mesh_destroy(result)


def optimize_mesh_edges(
    vertices: np.ndarray, faces: np.ndarray, max_iterations: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Improve physical triangle angles while preserving vertex order."""
    points = array(vertices, 3)
    triangles = array(faces, 3, integer=True)
    source = Mesh(len(points), ptr(points), len(triangles), ptr(triangles))
    result = P(Mesh)()
    _lib.cpgeo_optimize_mesh_edges(
        C.byref(source), size(max_iterations), C.byref(result)
    )
    return _take_mesh(result)


def surface_sample_mesh(
    handle: Handle,
    seed_size: float = 1.0,
    smoothing_sweeps: int = 10,
    initial_nodes: np.ndarray | None = None,
    fixed_count: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the physical surface, optionally preserving a prefix of the seeds."""
    seeds = np.empty((0, 3)) if initial_nodes is None else array(initial_nodes, 3)
    options = Sampling(seed_size, size(smoothing_sweeps))
    result = P(Mesh)()
    _lib.cpgeo_surface_sample_mesh(
        handle,
        C.byref(options),
        ptr(seeds),
        len(seeds),
        size(fixed_count),
        C.byref(result),
    )
    return _take_mesh(result)


def surface_sample_reference_mesh(
    handle: Handle,
    seed_size: float = 1.0,
    smoothing_sweeps: int = 10,
    initial_nodes: np.ndarray | None = None,
    fixed_count: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the reference sphere, optionally preserving a prefix of the seeds."""
    seeds = np.empty((0, 3)) if initial_nodes is None else array(initial_nodes, 3)
    options = Sampling(seed_size, size(smoothing_sweeps))
    result = P(Mesh)()
    _lib.cpgeo_surface_sample_reference_mesh(
        handle,
        C.byref(options),
        ptr(seeds),
        len(seeds),
        size(fixed_count),
        C.byref(result),
    )
    return _take_mesh(result)


def surface_reconstruct(
    handle: Handle,
    seed_size: float = 1.0,
    smoothing_sweeps: int = 10,
    *,
    matching_alpha: float | None = 0.1,
    fixed_control_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Rebuild the surface and return the new indices of the prescribed fixed controls."""
    fixed = array(
        [] if fixed_control_indices is None else fixed_control_indices, integer=True
    )
    if fixed.ndim != 1:
        raise ValueError("Expected one-dimensional fixed control indices")
    indices = np.empty_like(fixed)
    options = Reconstruction(
        Sampling(seed_size, size(smoothing_sweeps)),
        matching_alpha is not None,
        0.0 if matching_alpha is None else matching_alpha,
    )
    _lib.cpgeo_surface_reconstruct(
        handle, C.byref(options), ptr(fixed), len(fixed), ptr(indices)
    )
    return indices


def _take_preview(result):
    """Copy the preview mesh and correspondence before releasing their shared owner."""
    try:
        preview = result.contents
        return (*unpack_mesh(preview.mesh), unpack_map(preview.symmetry))
    finally:
        _lib.cpgeo_symmetric_mesh_destroy(result)


def _mirror_options(plane, plane_offset, keep_positive):
    return Mirror(("xy", "xz", "yz").index(plane), plane_offset, bool(keep_positive))


def surface_symmetry_mirror_preview(
    handle: Handle,
    plane: str = "yz",
    plane_offset: float = 0.0,
    keep_positive: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preview the mirrored mesh and its point pairs."""
    options = _mirror_options(plane, plane_offset, keep_positive)
    result = P(SymmetricMesh)()
    _lib.cpgeo_surface_symmetry_mirror_preview(
        handle, C.byref(options), C.byref(result)
    )
    return _take_preview(result)


def surface_symmetry_mirror_apply(
    handle: Handle,
    plane: str = "yz",
    plane_offset: float = 0.0,
    keep_positive: bool = True,
) -> None:
    """Commit mirror symmetry to the surface."""
    options = _mirror_options(plane, plane_offset, keep_positive)
    _lib.cpgeo_surface_symmetry_mirror_apply(handle, C.byref(options))


def surface_symmetry_rotational_preview(
    handle: Handle, periods: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preview the rotated mesh and its periodic point groups."""
    options = Rotation(size(periods))
    result = P(SymmetricMesh)()
    _lib.cpgeo_surface_symmetry_rotational_preview(
        handle, C.byref(options), C.byref(result)
    )
    return _take_preview(result)


def surface_symmetry_rotational_apply(handle: Handle, periods: int = 2) -> None:
    """Commit rotational symmetry to the surface."""
    options = Rotation(size(periods))
    _lib.cpgeo_surface_symmetry_rotational_apply(handle, C.byref(options))


def surface_fit_spline_patches(
    handle: Handle,
    tolerance: float = 0.01,
    *,
    max_spans: int = 64,
    target_nodes: int = 64,
) -> FitHandle:
    """Fit spline patches and return a handle owned by the caller."""
    options = FitOptions(tolerance, size(max_spans), size(target_nodes))
    result = FitHandle()
    _lib.cpgeo_surface_fit_spline_patches(handle, C.byref(options), C.byref(result))
    return result


def spline_fit_destroy(handle: FitHandle) -> None:
    """Release a native patch fit."""
    _lib.cpgeo_spline_fit_destroy(handle)


def write_step(handle: FitHandle, path: str | Path) -> None:
    """Write the fitted patches to a UTF-8 destination path."""
    destination = str(Path(path)).encode("utf-8")
    if b"\x00" in destination:
        raise ValueError("STEP destination contains a NUL byte")
    _lib.cpgeo_write_step(handle, destination)
