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


class Sampling(ctypes.Structure):
    _fields_ = [("seed_size", Double), ("sweeps", Size)]


class Reconstruction(ctypes.Structure):
    _fields_ = [("sampling", Sampling), ("fit_controls", Int), ("alpha", Double)]


class FitOptions(ctypes.Structure):
    _fields_ = [("tolerance", Double), ("max_spans", Size), ("target_nodes", Size)]


class SymmetryGroup(ctypes.Structure):
    _fields_ = [("generators", Doubles), ("generator_count", Size), ("spacing", Double),
                ("fixed_control_indices", Indices), ("fixed_count", Size),
                ("primary_direction", Double * 3), ("min_triangle_angle_degrees", Double),
                ("max_normal_angle_degrees", Double)]


class Mesh(ctypes.Structure):
    _fields_ = [
        ("vertex_count", Size),
        ("vertices", Doubles),
        ("triangle_count", Size),
        ("triangles", Indices),
    ]

    @classmethod
    def from_arrays(cls, vertices, triangles):
        """Build a borrowed mesh and keep its contiguous input arrays alive for the native call."""
        points = array(vertices, 3)
        faces = array(triangles, 3, integer=True)
        mesh = cls(len(points), array_data_pointer(points), len(faces), array_data_pointer(faces))
        mesh._buffers = (points, faces)
        return mesh


class SymmetryMap(ctypes.Structure):
    _fields_ = [("relation_count", Size), ("relations", Indices), ("transform_count", Size),
                ("transforms", Doubles), ("fixed_count", Size)]


class SurfaceOptions(ctypes.Structure):
    _fields_ = [("influence_count", Size), ("constraints", Pointer(SymmetryGroup)),
                ("restored_map", Pointer(SymmetryMap))]


class Snapshot(ctypes.Structure):
    _fields_ = [
        ("mesh", Mesh),
        ("nodes", Doubles),
        ("thresholds", Doubles),
        ("symmetry", SymmetryMap),
        ("options", SurfaceOptions),
    ]


class SymmetricMesh(ctypes.Structure):
    _fields_ = [("mesh", Mesh), ("symmetry", SymmetryMap)]


class SymmetryProjection(NamedTuple):
    """Stitched mesh, (primary, image, transform) rows, shared matrices and fixed prefix length."""

    control_points: numpy.ndarray
    triangles: numpy.ndarray
    relations: numpy.ndarray
    transforms: numpy.ndarray
    fixed_count: int


class Evaluation(ctypes.Structure):
    _fields_ = [("positions", Doubles), ("first", Doubles), ("second", Doubles)]


class Basis(ctypes.Structure):
    _fields_ = [
        ("rows", Size),
        ("entries", Size),
        ("offsets", Pointer(Size)),
        ("indices", Indices),
        ("value", Doubles),
        ("first", Doubles),
        ("second", Doubles),
    ]


class Patch(ctypes.Structure):
    _fields_ = [
        ("u_break_count", Size),
        ("u_breaks", Doubles),
        ("v_break_count", Size),
        ("v_breaks", Doubles),
        ("poles", Doubles),
        ("face", Int),
        ("bounds", Double * 4),
        ("nodes", Size),
    ]


class Chart(ctypes.Structure):
    _fields_ = [
        ("north", Double * 3),
        ("tangent", Double * 3),
        ("bitangent", Double * 3),
        ("inverse_pole", Double),
        ("north_radius", Double),
        ("south_radius", Double),
    ]


class Fit(ctypes.Structure):
    _fields_ = [
        ("count", Size),
        ("patches", Pointer(Patch)),
        ("chart", Pointer(Chart)),
        ("max_error", Double),
        ("rms_error", Double),
        ("max_seam_angle_deg", Double),
    ]


def _load():
    """Load the packaged C ABI library or the explicit development override."""
    name = {"win32": "cpgeo.dll", "darwin": "libcpgeo.dylib"}.get(
        sys.platform, "libcpgeo.so"
    )
    package = Path(__file__).resolve().parent
    explicit = os.environ.get("CPGEO_LIBRARY")
    path = Path(explicit).expanduser().resolve() if explicit else package / "bin" / name
    if not path.is_file():
        raise ImportError(
            f"CPGEO library is missing: {path}. Install cpgeo with pip, "
            "run 'python -m pip install -e .' for development, or set CPGEO_LIBRARY."
        )
    try:
        library = ctypes.CDLL(str(path))
    except OSError as error:
        raise ImportError(f"Cannot load the CPGEO library {path}: {error}") from error
    library.cpgeo_abi_version.argtypes = []
    library.cpgeo_abi_version.restype = ctypes.c_uint32
    if library.cpgeo_abi_version() != 1:
        raise ImportError(f"Unsupported CPGEO ABI in {path}")
    return library


_native_library = _load()
FitHandle = Pointer(Fit)
EvaluationArrays = numpy.ndarray | tuple[numpy.ndarray, ...]


class BasisValue(NamedTuple):
    query_point_offsets: numpy.ndarray
    control_indices: numpy.ndarray
    value: numpy.ndarray
    first: numpy.ndarray | None
    second: numpy.ndarray | None


class SurfaceSnapshot(NamedTuple):
    control_points: numpy.ndarray
    triangles: numpy.ndarray
    reference_nodes: numpy.ndarray
    thresholds: numpy.ndarray
    correspondence: numpy.ndarray
    transforms: numpy.ndarray
    fixed_count: int
    influence_count: int
    fixed_control_indices: numpy.ndarray
    generators: numpy.ndarray
    symmetry_spacing: float
    primary_direction: numpy.ndarray
    min_triangle_angle_degrees: float
    max_normal_angle_degrees: float


def _check_status(status, function, arguments):
    """Translate a cpgeo_status returned by a declared C function."""
    if status:
        error, reason = {
            1: (ValueError, "invalid argument"),
            2: (ValueError, "numerical failure"),
            3: (MemoryError, "out of memory"),
            4: (NotImplementedError, "backend unavailable"),
            5: (OSError, "I/O error"),
        }.get(status, (RuntimeError, "internal error"))
        raise error(f"{function.__name__.removeprefix('cpgeo_')}: {reason}")
    return status


_native_library.cpgeo_set_max_threads.argtypes = [Size]
_native_library.cpgeo_set_max_threads.restype = ctypes.c_int
_native_library.cpgeo_set_max_threads.errcheck = _check_status

_native_library.cpgeo_get_max_threads.argtypes = [Pointer(Size)]
_native_library.cpgeo_get_max_threads.restype = ctypes.c_int
_native_library.cpgeo_get_max_threads.errcheck = _check_status

_native_library.cpgeo_surface_create.argtypes = [Pointer(Mesh), Pointer(SurfaceOptions), Pointer(Handle)]
_native_library.cpgeo_surface_create.restype = ctypes.c_int
_native_library.cpgeo_surface_create.errcheck = _check_status
_native_library.cpgeo_surface_create_with_reference.argtypes = [Pointer(Mesh), Pointer(SurfaceOptions), Doubles, Pointer(Handle)]
_native_library.cpgeo_surface_create_with_reference.restype = ctypes.c_int
_native_library.cpgeo_surface_create_with_reference.errcheck = _check_status

_native_library.cpgeo_surface_destroy.argtypes = [Handle]
_native_library.cpgeo_surface_destroy.restype = None

_native_library.cpgeo_snapshot_create.argtypes = [Handle, Pointer(Pointer(Snapshot))]
_native_library.cpgeo_snapshot_create.restype = ctypes.c_int
_native_library.cpgeo_snapshot_create.errcheck = _check_status

_native_library.cpgeo_snapshot_destroy.argtypes = [Pointer(Snapshot)]
_native_library.cpgeo_snapshot_destroy.restype = None

_native_library.cpgeo_surface_fixed_control_indices.argtypes = [Handle, Indices, Size, Pointer(Size)]
_native_library.cpgeo_surface_fixed_control_indices.restype = ctypes.c_int
_native_library.cpgeo_surface_fixed_control_indices.errcheck = _check_status

_native_library.cpgeo_surface_set_control_points.argtypes = [Handle, Doubles, Size, ctypes.c_bool]
_native_library.cpgeo_surface_set_control_points.restype = ctypes.c_int
_native_library.cpgeo_surface_set_control_points.errcheck = _check_status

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

_native_library.cpgeo_surface_reconstruct.argtypes = [Handle, Pointer(Reconstruction)]
_native_library.cpgeo_surface_reconstruct.restype = ctypes.c_int
_native_library.cpgeo_surface_reconstruct.errcheck = _check_status

_native_library.cpgeo_symmetry_mirror_axis.argtypes = [Int, Double, Doubles]
_native_library.cpgeo_symmetry_mirror_axis.restype = ctypes.c_int
_native_library.cpgeo_symmetry_mirror_axis.errcheck = _check_status

_native_library.cpgeo_symmetry_mirror_plane.argtypes = [Doubles, Double, Doubles]
_native_library.cpgeo_symmetry_mirror_plane.restype = ctypes.c_int
_native_library.cpgeo_symmetry_mirror_plane.errcheck = _check_status

_native_library.cpgeo_symmetry_rotation_axis.argtypes = [Int, Doubles, Size, Doubles]
_native_library.cpgeo_symmetry_rotation_axis.restype = ctypes.c_int
_native_library.cpgeo_symmetry_rotation_axis.errcheck = _check_status

_native_library.cpgeo_symmetry_rotation.argtypes = [Doubles, Doubles, Size, Doubles]
_native_library.cpgeo_symmetry_rotation.restype = ctypes.c_int
_native_library.cpgeo_symmetry_rotation.errcheck = _check_status

_native_library.cpgeo_surface_symmetry_preview.argtypes = [Handle, Pointer(SymmetryGroup), Pointer(Pointer(SymmetricMesh))]
_native_library.cpgeo_surface_symmetry_preview.restype = ctypes.c_int
_native_library.cpgeo_surface_symmetry_preview.errcheck = _check_status

_native_library.cpgeo_surface_symmetry_apply.argtypes = [Handle, Pointer(SymmetryGroup)]
_native_library.cpgeo_surface_symmetry_apply.restype = ctypes.c_int
_native_library.cpgeo_surface_symmetry_apply.errcheck = _check_status

_native_library.cpgeo_symmetric_mesh_destroy.argtypes = [Pointer(SymmetricMesh)]
_native_library.cpgeo_symmetric_mesh_destroy.restype = None

_native_library.cpgeo_surface_fit_spline_patches.argtypes = [Handle, Pointer(FitOptions), Pointer(FitHandle)]
_native_library.cpgeo_surface_fit_spline_patches.restype = ctypes.c_int
_native_library.cpgeo_surface_fit_spline_patches.errcheck = _check_status

_native_library.cpgeo_spline_fit_destroy.argtypes = [FitHandle]
_native_library.cpgeo_spline_fit_destroy.restype = None


def size(value):
    value = operator.index(value)
    if not 0 <= value <= Size(-1).value:
        raise ValueError("Expected a nonnegative size_t")
    return value


def array(value, width=None, integer=False):
    values = numpy.asarray(value)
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
    return numpy.ascontiguousarray(values, dtype=numpy.int32 if integer else numpy.float64)


def array_data_pointer(array_buffer):
    return array_buffer.ctypes.data_as(Indices if array_buffer.dtype == numpy.int32 else Doubles)


def copy(pointer, shape):
    """Copy a result before releasing its native owner, including empty arrays."""
    if 0 in shape:
        return numpy.empty(shape, dtype=numpy.dtype(pointer._type_))
    return numpy.ctypeslib.as_array(pointer, shape=shape).copy()


def unpack_mesh(mesh):
    return copy(mesh.vertices, (mesh.vertex_count, 3)), copy(
        mesh.triangles, (mesh.triangle_count, 3)
    )


def unpack_map(mapping):
    return (copy(mapping.relations, (mapping.relation_count, 3)),
            copy(mapping.transforms, (mapping.transform_count, 4, 4)), mapping.fixed_count)


def _order(order):
    if order not in (0, 1, 2):
        raise ValueError("Derivative order must be 0, 1 or 2")
    return int(order)


def set_max_threads(count: int) -> None:
    """Set the process-wide native worker budget. Zero selects the runtime default."""
    _native_library.cpgeo_set_max_threads(size(count))


def get_max_threads() -> int:
    """Return the configured process-wide native worker budget."""
    count = Size()
    _native_library.cpgeo_get_max_threads(ctypes.byref(count))
    return count.value


def surface_create(
    control_points, triangles, influence_count, generators, spacing, fixed_indices, primary_direction,
    min_angle, max_angle, restored=None, reference_nodes=None,
) -> Handle:
    """Create a surface from physical control points and their oriented triangles."""
    mesh = Mesh.from_arrays(control_points, triangles)
    group = group_options(generators, spacing, fixed_indices, primary_direction, min_angle, max_angle)
    options = SurfaceOptions(size(influence_count), ctypes.pointer(group))
    if restored is not None:
        relations, transforms = restored
        relations = array(relations, 3, integer=True)
        transforms = array(transforms)
        if transforms.ndim != 3 or transforms.shape[1:] != (4, 4):
            raise ValueError("Expected homogeneous checkpoint transforms")
        mapping = SymmetryMap(len(relations), array_data_pointer(relations), len(transforms),
                              array_data_pointer(transforms), group.fixed_count)
        options.restored_map = ctypes.pointer(mapping)
    handle = Handle()
    if reference_nodes is None:
        _native_library.cpgeo_surface_create(ctypes.byref(mesh), ctypes.byref(options), ctypes.byref(handle))
    else:
        nodes = array(reference_nodes, 3)
        if len(nodes) != len(control_points):
            raise ValueError("Expected one reference node per control point")
        _native_library.cpgeo_surface_create_with_reference(
            ctypes.byref(mesh), ctypes.byref(options), array_data_pointer(nodes), ctypes.byref(handle))
    return handle


def surface_destroy(handle: Handle) -> None:
    """Release an owned surface handle."""
    _native_library.cpgeo_surface_destroy(handle)


def snapshot_create(handle: Handle) -> SurfaceSnapshot:
    """Copy the control mesh, reference data and symmetry groups in a single read."""
    result = Pointer(Snapshot)()
    _native_library.cpgeo_snapshot_create(handle, ctypes.byref(result))
    try:
        snapshot = result.contents
        points, faces = unpack_mesh(snapshot.mesh)
        vertex_count = len(points)
        constraints = snapshot.options.constraints.contents
        return SurfaceSnapshot(
            points,
            faces,
            copy(snapshot.nodes, (vertex_count, 3)),
            copy(snapshot.thresholds, (vertex_count,)),
            *unpack_map(snapshot.symmetry),
            snapshot.options.influence_count,
            copy(constraints.fixed_control_indices, (constraints.fixed_count,)),
            copy(constraints.generators, (constraints.generator_count, 4, 4)),
            constraints.spacing, numpy.array(constraints.primary_direction),
            constraints.min_triangle_angle_degrees, constraints.max_normal_angle_degrees,
        )
    finally:
        _native_library.cpgeo_snapshot_destroy(result)


def surface_fixed_control_indices(handle: Handle) -> numpy.ndarray:
    count = Size()
    query = _native_library.cpgeo_surface_fixed_control_indices
    query(handle, None, 0, ctypes.byref(count))
    indices = numpy.empty(count.value, dtype=numpy.int32)
    if len(indices):
        query(handle, array_data_pointer(indices), len(indices), ctypes.byref(count))
    return indices


def surface_set_control_points(handle: Handle, control_points: numpy.ndarray, force=False) -> None:
    """Update the physical positions of the current controls."""
    points = array(control_points, 3)
    _native_library.cpgeo_surface_set_control_points(handle, array_data_pointer(points), len(points), force)


def _evaluation_buffers(count, derivative):
    """Allocate the position and derivative arrays requested by the evaluation order."""
    order = _order(derivative)
    arrays = tuple(numpy.empty((count, 3) + (2,) * derivative_order) for derivative_order in range(order + 1))
    buffers = Evaluation(*(array_data_pointer(derivative_buffer) for derivative_buffer in arrays))
    return buffers, arrays[0] if order == 0 else arrays


def reference_to_uv(points: numpy.ndarray) -> numpy.ndarray:
    """Project unit-sphere sites to the fixed UV chart."""
    sites = array(points, 3)
    uv_points = numpy.empty((len(sites), 2))
    _native_library.cpgeo_reference_to_uv(array_data_pointer(sites), len(sites), array_data_pointer(uv_points))
    return uv_points


def uv_to_reference(points: numpy.ndarray, derivative: int = 0) -> EvaluationArrays:
    """Lift UV sites to the reference sphere through the requested derivative order."""
    uv_points = array(points, 2)
    output, arrays = _evaluation_buffers(len(uv_points), derivative)
    _native_library.cpgeo_uv_to_reference(array_data_pointer(uv_points), len(uv_points), output)
    return arrays


def surface_evaluate_reference(
    handle: Handle, points: numpy.ndarray, derivative: int = 0
) -> EvaluationArrays:
    """Evaluate the physical surface at reference-sphere sites."""
    sites = array(points, 3)
    output, arrays = _evaluation_buffers(len(sites), derivative)
    _native_library.cpgeo_surface_evaluate_reference(handle, array_data_pointer(sites), len(sites), output)
    return arrays


def surface_evaluate_uv(
    handle: Handle, points: numpy.ndarray, derivative: int = 0
) -> EvaluationArrays:
    """Evaluate the physical surface at fixed-chart UV sites."""
    uv_points = array(points, 2)
    output, arrays = _evaluation_buffers(len(uv_points), derivative)
    _native_library.cpgeo_surface_evaluate_uv(handle, array_data_pointer(uv_points), len(uv_points), output)
    return arrays


def _take_basis(result, order):
    """Copy a sparse basis result into NumPy arrays and release its native storage."""
    try:
        basis = result.contents
        entry_count = basis.entries
        return BasisValue(
            copy(basis.offsets, (basis.rows + 1,)),
            copy(basis.indices, (entry_count,)),
            copy(basis.value, (entry_count,)),
            copy(basis.first, (entry_count, 2)) if order >= 1 else None,
            copy(basis.second, (entry_count, 2, 2)) if order >= 2 else None,
        )
    finally:
        _native_library.cpgeo_basis_value_destroy(result)


def surface_basis_reference(
    handle: Handle, points: numpy.ndarray, derivative: int = 0
) -> BasisValue:
    """Evaluate sparse weights and UV derivatives at reference-sphere sites."""
    sites = array(points, 3)
    order = _order(derivative)
    result = Pointer(Basis)()
    _native_library.cpgeo_surface_basis_reference(
        handle, array_data_pointer(sites), len(sites), order, ctypes.byref(result)
    )
    return _take_basis(result, order)


def surface_basis_uv(
    handle: Handle, points: numpy.ndarray, derivative: int = 0
) -> BasisValue:
    """Evaluate sparse weights and their derivatives at UV sites."""
    uv_points = array(points, 2)
    order = _order(derivative)
    result = Pointer(Basis)()
    _native_library.cpgeo_surface_basis_uv(handle, array_data_pointer(uv_points), len(uv_points), order, ctypes.byref(result))
    return _take_basis(result, order)


def _take_mesh(result):
    """Copy the vertices and faces of an owned mesh, then release it."""
    try:
        return unpack_mesh(result.contents)
    finally:
        _native_library.cpgeo_mesh_destroy(result)


def triangulate_reference(sphere_points: numpy.ndarray) -> numpy.ndarray:
    """Triangulate distinct unit-sphere sites, preserving their original indices."""
    points = array(sphere_points).reshape(-1, 3)
    result = Pointer(Mesh)()
    _native_library.cpgeo_triangulate_reference(array_data_pointer(points), len(points), ctypes.byref(result))
    try:
        mesh = result.contents
        return copy(mesh.triangles, (mesh.triangle_count, 3))
    finally:
        _native_library.cpgeo_mesh_destroy(result)


def optimize_mesh_edges(
    vertices: numpy.ndarray, faces: numpy.ndarray, max_iterations: int = 100
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Improve physical triangle angles while preserving vertex order."""
    source = Mesh.from_arrays(vertices, faces)
    result = Pointer(Mesh)()
    _native_library.cpgeo_optimize_mesh_edges(
        ctypes.byref(source), size(max_iterations), ctypes.byref(result)
    )
    return _take_mesh(result)


def surface_sample_mesh(
    handle: Handle,
    seed_size: float = 1.0,
    smoothing_sweeps: int = 10,
    initial_nodes: numpy.ndarray | None = None,
    fixed_count: int = 0,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Sample the physical surface, optionally preserving a prefix of the seeds."""
    seeds = numpy.empty((0, 3)) if initial_nodes is None else array(initial_nodes, 3)
    options = Sampling(seed_size, size(smoothing_sweeps))
    result = Pointer(Mesh)()
    _native_library.cpgeo_surface_sample_mesh(
        handle,
        ctypes.byref(options),
        array_data_pointer(seeds),
        len(seeds),
        size(fixed_count),
        ctypes.byref(result),
    )
    return _take_mesh(result)


def surface_sample_reference_mesh(
    handle: Handle,
    seed_size: float = 1.0,
    smoothing_sweeps: int = 10,
    initial_nodes: numpy.ndarray | None = None,
    fixed_count: int = 0,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Sample the reference sphere, optionally preserving a prefix of the seeds."""
    seeds = numpy.empty((0, 3)) if initial_nodes is None else array(initial_nodes, 3)
    options = Sampling(seed_size, size(smoothing_sweeps))
    result = Pointer(Mesh)()
    _native_library.cpgeo_surface_sample_reference_mesh(
        handle,
        ctypes.byref(options),
        array_data_pointer(seeds),
        len(seeds),
        size(fixed_count),
        ctypes.byref(result),
    )
    return _take_mesh(result)


def surface_reconstruct(
    handle: Handle,
    seed_size: float = 1.0,
    smoothing_sweeps: int = 10,
    *,
    matching_alpha: float | None = 0.1,
) -> None:
    """Rebuild the mesh under the instance constraints."""
    options = Reconstruction(
        Sampling(seed_size, size(smoothing_sweeps)),
        matching_alpha is not None,
        0.0 if matching_alpha is None else matching_alpha,
    )
    _native_library.cpgeo_surface_reconstruct(handle, ctypes.byref(options))


def symmetry_mirror(plane="yz", offset=0.) -> numpy.ndarray:
    """Build a homogeneous mirror generator through the native C API.

    Args:
        plane: Coordinate plane "xy", "xz" or "yz", or a nonzero normal vector.
        offset: Signed distance along the unit normal, in model units.

    Returns:
        An independently owned row-major matrix with shape (4, 4).
    """
    result = numpy.empty((4, 4), dtype=numpy.float64)
    if isinstance(plane, str):
        axes = {"yz": 0, "xz": 1, "xy": 2}
        if plane.lower() not in axes:
            raise ValueError("Expected plane 'xy', 'xz' or 'yz'")
        _native_library.cpgeo_symmetry_mirror_axis(axes[plane.lower()], offset, array_data_pointer(result))
    else:
        normal = array(plane)
        if normal.shape != (3,):
            raise ValueError("Expected a three-component plane normal")
        _native_library.cpgeo_symmetry_mirror_plane(array_data_pointer(normal), offset, array_data_pointer(result))
    return result


def symmetry_rotation(axis="z", periods=2, point=None) -> numpy.ndarray:
    """Build a homogeneous cyclic rotation generator through the native C API.

    Args:
        axis: Positive coordinate direction "x", "y" or "z", or a nonzero direction vector.
        periods: Number of equal sectors per revolution, at least two.
        point: Physical point on the axis. None selects the origin.

    Returns:
        An independently owned (4, 4) matrix for one positive right-hand rotation step.
    """
    origin = None if point is None else array(point)
    if origin is not None and origin.shape != (3,):
        raise ValueError("Expected a three-component point on the rotation axis")
    point_pointer = None if origin is None else array_data_pointer(origin)
    result = numpy.empty((4, 4), dtype=numpy.float64)
    if isinstance(axis, str):
        axes = {"x": 0, "y": 1, "z": 2}
        if axis.lower() not in axes:
            raise ValueError("Expected axis 'x', 'y' or 'z'")
        _native_library.cpgeo_symmetry_rotation_axis(axes[axis.lower()], point_pointer, size(periods),
                                                    array_data_pointer(result))
    else:
        direction = array(axis)
        if direction.shape != (3,):
            raise ValueError("Expected a three-component rotation direction")
        _native_library.cpgeo_symmetry_rotation(array_data_pointer(direction), point_pointer, size(periods),
                                               array_data_pointer(result))
    return result


def group_options(generators, spacing, fixed_indices, primary_direction, min_triangle_angle_degrees, max_normal_angle_degrees):
    generators = numpy.empty((0, 4, 4)) if generators is None else array(generators)
    if generators.ndim != 3 or generators.shape[1:] != (4, 4):
        raise ValueError("Expected (N,4,4) homogeneous symmetry generators")
    fixed = array([] if fixed_indices is None else fixed_indices, integer=True)
    if fixed.ndim != 1:
        raise ValueError("Expected one-dimensional fixed control indices")
    direction = array(primary_direction)
    if direction.shape != (3,):
        raise ValueError("Expected a three-component primary direction")
    group = SymmetryGroup(array_data_pointer(generators), len(generators), spacing,
                          array_data_pointer(fixed), len(fixed), (Double * 3)(*direction),
                          min_triangle_angle_degrees, max_normal_angle_degrees)
    group._buffers = (generators, fixed)
    return group


def surface_symmetry(handle, generators, spacing, fixed_indices, primary_direction, apply,
                     min_triangle_angle_degrees, max_normal_angle_degrees):
    group = group_options(generators, spacing, fixed_indices, primary_direction,
                          min_triangle_angle_degrees, max_normal_angle_degrees)
    if apply:
        _native_library.cpgeo_surface_symmetry_apply(handle, ctypes.byref(group))
        state = snapshot_create(handle)
        return SymmetryProjection(state.control_points, state.triangles, state.correspondence,
                                  state.transforms, state.fixed_count)
    result = Pointer(SymmetricMesh)()
    _native_library.cpgeo_surface_symmetry_preview(handle, ctypes.byref(group), ctypes.byref(result))
    try:
        data = result.contents
        return SymmetryProjection(*unpack_mesh(data.mesh), *unpack_map(data.symmetry))
    finally:
        _native_library.cpgeo_symmetric_mesh_destroy(result)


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
    _native_library.cpgeo_surface_fit_spline_patches(handle, ctypes.byref(options), ctypes.byref(result))
    return result


def spline_fit_destroy(handle: FitHandle) -> None:
    """Release a native patch fit."""
    _native_library.cpgeo_spline_fit_destroy(handle)
