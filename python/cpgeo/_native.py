"""Adapt NumPy arrays, result ownership and Python exceptions to the CPGEO C ABI."""

import ctypes
import operator
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy
from numpy.typing import ArrayLike

from . import _bindings as abi

Pointer = ctypes.POINTER
Size, Int, Double = ctypes.c_size_t, ctypes.c_int32, ctypes.c_double
Doubles, Indices = Pointer(Double), Pointer(Int)
# POINTER() creates the runtime class. The type checker uses its generic pointer type.
if TYPE_CHECKING:
    Handle = ctypes._Pointer[abi.struct_cpgeo_surface]
    FitHandle = ctypes._Pointer[abi.struct_cpgeo_spline_fit]
else:
    Handle = Pointer(abi.cpgeo_surface)
    FitHandle = Pointer(abi.cpgeo_spline_fit)
EvaluationArrays = numpy.ndarray | tuple[numpy.ndarray, ...]


class SymmetryProjection(NamedTuple):
    """Stitched mesh, (primary, image, transform) rows, shared affine matrices and fixed prefix length."""

    control_points: numpy.ndarray
    triangles: numpy.ndarray
    relations: numpy.ndarray
    transforms: numpy.ndarray
    fixed_count: int


def _gmsh_runtime() -> Path | None:
    """Locate the SDK or pip runtime outside the Python package directory."""
    from importlib.metadata import PackageNotFoundError, files

    name = {"win32": "gmsh-4.15.dll", "darwin": "libgmsh.4.15.dylib"}.get(
        sys.platform, "libgmsh.so.4.15"
    )
    if root := os.environ.get("GMSH_ROOT"):
        for directory in ("lib", "lib64", "bin"):
            runtime = Path(root) / directory / name
            if runtime.is_file():
                return runtime.resolve()
    try:
        for entry in files("gmsh") or ():
            if entry.name == name:
                return Path(entry.locate()).resolve()
    except PackageNotFoundError:
        pass
    return None


def _load():
    """Load the packaged C ABI library or the explicit development override."""
    name = {"win32": "cpgeo.dll", "darwin": "libcpgeo.dylib"}.get(
        sys.platform, "libcpgeo.so"
    )
    package = Path(__file__).resolve().parent
    explicit = os.environ.get("CPGEO_LIBRARY")
    path = Path(explicit).expanduser().resolve() if explicit else package / "lib" / name
    if not path.is_file():
        raise ImportError(
            f"CPGEO library is missing: {path}. Install cpgeo with pip, "
            "run 'python -m pip install -e .' for development, or set CPGEO_LIBRARY."
        )
    try:
        try:
            library = ctypes.CDLL(str(path))
        except OSError:
            # Windows and editable installations can place Gmsh outside the loader search path.
            runtime = _gmsh_runtime()
            if runtime is None:
                raise
            ctypes.CDLL(str(runtime))
            library = ctypes.CDLL(str(path))
    except OSError as error:
        raise ImportError(f"Cannot load the CPGEO library {path}: {error}") from error
    try:
        abi.bind(library, _check_status)
    except AttributeError as error:
        raise ImportError(f"Missing CPGEO function in {path}: {error}") from error
    if library.cpgeo_abi_version() != abi.CPGEO_ABI_VERSION:
        raise ImportError(f"Unsupported CPGEO ABI in {path}")
    return library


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


def _utf8_path(path: str | os.PathLike[str]) -> bytes:
    """Encode a file path as a zero-terminated UTF-8 C string."""
    name = os.fspath(path)
    if "\0" in name:
        raise ValueError("Embedded null character in file path")
    return name.encode("utf-8")


def surface_save(handle: Handle, path: str | os.PathLike[str]) -> None:
    """Write one model through the native file API."""
    library.cpgeo_surface_save(handle, _utf8_path(path))


def surface_load(path: str | os.PathLike[str]) -> Handle:
    """Take ownership of the model opened by the native reader."""
    handle = Handle()
    library.cpgeo_surface_load(_utf8_path(path), ctypes.byref(handle))
    return handle


def surface_serialize(handle: Handle) -> bytes:
    """Copy the encoded model into a Python-owned byte string."""
    result = Pointer(abi.cpgeo_buffer)()
    library.cpgeo_surface_serialize(handle, ctypes.byref(result))
    try:
        return ctypes.string_at(result.contents.m_data, result.contents.m_size)
    finally:
        library.cpgeo_buffer_destroy(result)


def surface_deserialize(data: bytes) -> Handle:
    """Borrow binary stream contents during native model construction."""
    if not isinstance(data, bytes):
        raise TypeError("Expected a binary model stream")
    handle = Handle()
    library.cpgeo_surface_deserialize(data, len(data), ctypes.byref(handle))
    return handle


def surface_export_html(handle: Handle) -> bytes:
    """Copy a standalone UTF-8 viewer and release its native document."""
    result = Pointer(abi.cpgeo_html)()
    library.cpgeo_surface_export_html(handle, ctypes.byref(result))
    try:
        return ctypes.string_at(result.contents.m_data, result.contents.m_size)
    finally:
        library.cpgeo_html_destroy(result)


def _check_status(status, function, arguments):
    """Translate a cpgeo_status returned by a declared C function."""
    if status:
        if status == abi.CPGEO_BACKEND_UNAVAILABLE and function.__name__ in {
            "cpgeo_surface_export_step",
            "cpgeo_spline_fit_write_step",
        }:
            raise NotImplementedError(
                "STEP export requires CPGEO built with Gmsh. Set GMSH_ROOT to the "
                "Gmsh 4.15 SDK and rebuild CPGEO from source."
            )
        error, reason = {
            abi.CPGEO_INVALID_ARGUMENT: (ValueError, "invalid argument"),
            abi.CPGEO_NUMERICAL_FAILURE: (ValueError, "numerical failure"),
            abi.CPGEO_OUT_OF_MEMORY: (MemoryError, "out of memory"),
            abi.CPGEO_BACKEND_UNAVAILABLE: (NotImplementedError, "backend unavailable"),
            abi.CPGEO_IO_ERROR: (OSError, "I/O error"),
        }.get(status, (RuntimeError, "internal error"))
        raise error(f"{function.__name__.removeprefix('cpgeo_')}: {reason}")
    return status


library = _load()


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
    return numpy.ascontiguousarray(
        values, dtype=numpy.int32 if integer else numpy.float64
    )


def array_data_pointer(array_buffer):
    return array_buffer.ctypes.data_as(
        Indices if array_buffer.dtype == numpy.int32 else Doubles
    )


def copy(pointer, shape):
    """Copy a result before releasing its native owner, including empty arrays."""
    if 0 in shape:
        return numpy.empty(shape, dtype=numpy.dtype(pointer._type_))
    return numpy.ctypeslib.as_array(pointer, shape=shape).copy()


def _borrow_mesh(vertices, triangles):
    """Keep contiguous mesh arrays alive as long as the C mesh view is borrowed."""
    points = array(vertices, 3)
    faces = array(triangles, 3, integer=True)
    mesh = abi.cpgeo_mesh(
        len(points), array_data_pointer(points), len(faces), array_data_pointer(faces)
    )
    mesh._buffers = (points, faces)
    return mesh


def unpack_mesh(mesh):
    return copy(mesh.m_vertices, (mesh.m_vertex_count, 3)), copy(
        mesh.m_triangles, (mesh.m_triangle_count, 3)
    )


def unpack_map(mapping):
    return (
        copy(mapping.m_relations, (mapping.m_relation_count, 3)),
        copy(mapping.m_transforms, (mapping.m_transform_count, 3, 4)),
        mapping.m_fixed_count,
    )


def _order(order):
    if order not in (0, 1, 2):
        raise ValueError("Derivative order must be 0, 1 or 2")
    return int(order)


def set_max_threads(count: int) -> None:
    """Set the process-wide native worker budget. Zero selects the runtime default."""
    library.cpgeo_set_max_threads(size(count))


def get_max_threads() -> int:
    """Return the configured process-wide native worker budget."""
    count = Size()
    library.cpgeo_get_max_threads(ctypes.byref(count))
    return count.value


def surface_create(
    control_points,
    triangles,
    influence_count,
    generators,
    spacing,
    fixed_indices,
    primary_direction,
    min_angle,
    max_angle,
    restored=None,
    reference_nodes=None,
) -> Handle:
    """Create a surface from physical control points and their oriented triangles."""
    mesh = _borrow_mesh(control_points, triangles)
    group = group_options(
        generators, spacing, fixed_indices, primary_direction, min_angle, max_angle
    )
    options = abi.cpgeo_surface_options(size(influence_count), ctypes.pointer(group))
    if restored is not None:
        relations, transforms = restored
        relations = array(relations, 3, integer=True)
        transforms = array(transforms)
        if transforms.ndim != 3 or transforms.shape[1:] != (3, 4):
            raise ValueError("Expected (N,3,4) affine checkpoint transforms")
        mapping = abi.cpgeo_symmetry_map(
            len(relations),
            array_data_pointer(relations),
            len(transforms),
            array_data_pointer(transforms),
            group.m_fixed_count,
        )
        options.m_restored_map = ctypes.pointer(mapping)
    handle = Handle()
    if reference_nodes is None:
        library.cpgeo_surface_create(
            ctypes.byref(mesh), ctypes.byref(options), ctypes.byref(handle)
        )
    else:
        nodes = array(reference_nodes, 3)
        if len(nodes) != len(control_points):
            raise ValueError("Expected one reference node per control point")
        library.cpgeo_surface_create_with_reference(
            ctypes.byref(mesh),
            ctypes.byref(options),
            array_data_pointer(nodes),
            ctypes.byref(handle),
        )
    return handle


def snapshot_create(handle: Handle) -> SurfaceSnapshot:
    """Copy the control mesh, reference data and symmetry groups in a single read."""
    result = Pointer(abi.cpgeo_snapshot)()
    library.cpgeo_snapshot_create(handle, ctypes.byref(result))
    try:
        snapshot = result.contents
        points, faces = unpack_mesh(snapshot.m_control_mesh)
        vertex_count = len(points)
        constraints = snapshot.m_options.m_constraints.contents
        return SurfaceSnapshot(
            points,
            faces,
            copy(snapshot.m_reference_nodes, (vertex_count, 3)),
            copy(snapshot.m_thresholds, (vertex_count,)),
            *unpack_map(snapshot.m_symmetry),
            snapshot.m_options.m_influence_count,
            copy(constraints.m_fixed_control_indices, (constraints.m_fixed_count,)),
            copy(constraints.m_generators, (constraints.m_generator_count, 3, 4)),
            constraints.m_spacing,
            numpy.array(constraints.m_primary_direction),
            constraints.m_min_triangle_angle_degrees,
            constraints.m_max_normal_angle_degrees,
        )
    finally:
        library.cpgeo_snapshot_destroy(result)


def surface_fixed_control_indices(handle: Handle) -> numpy.ndarray:
    count = Size()
    query = library.cpgeo_surface_fixed_control_indices
    query(handle, None, 0, ctypes.byref(count))
    indices = numpy.empty(count.value, dtype=numpy.int32)
    if len(indices):
        query(handle, array_data_pointer(indices), len(indices), ctypes.byref(count))
    return indices


def surface_set_control_points(
    handle: Handle, control_points: numpy.ndarray, force=False
) -> None:
    """Update the physical positions of the current controls."""
    points = array(control_points, 3)
    library.cpgeo_surface_set_control_points(
        handle, array_data_pointer(points), len(points), force
    )


def _evaluation_buffers(count, derivative):
    """Allocate the position and derivative arrays requested by the evaluation order."""
    order = _order(derivative)
    arrays = tuple(
        numpy.empty((count, 3) + (2,) * derivative_order)
        for derivative_order in range(order + 1)
    )
    buffers = abi.cpgeo_evaluation_result(
        *(array_data_pointer(derivative_buffer) for derivative_buffer in arrays)
    )
    return buffers, arrays[0] if order == 0 else arrays


def reference_to_uv(points: numpy.ndarray) -> numpy.ndarray:
    """Project unit-sphere sites to the fixed UV chart."""
    sites = array(points, 3)
    uv_points = numpy.empty((len(sites), 2))
    library.cpgeo_reference_to_uv(
        array_data_pointer(sites), len(sites), array_data_pointer(uv_points)
    )
    return uv_points


def uv_to_reference(points: numpy.ndarray, derivative: int = 0) -> EvaluationArrays:
    """Lift UV sites to the reference sphere through the requested derivative order."""
    uv_points = array(points, 2)
    output, arrays = _evaluation_buffers(len(uv_points), derivative)
    library.cpgeo_uv_to_reference(array_data_pointer(uv_points), len(uv_points), output)
    return arrays


def surface_evaluate_reference(
    handle: Handle, points: numpy.ndarray, derivative: int = 0
) -> EvaluationArrays:
    """Evaluate the physical surface at reference-sphere sites."""
    sites = array(points, 3)
    output, arrays = _evaluation_buffers(len(sites), derivative)
    library.cpgeo_surface_evaluate_reference(
        handle, array_data_pointer(sites), len(sites), output
    )
    return arrays


def surface_evaluate_uv(
    handle: Handle, points: numpy.ndarray, derivative: int = 0
) -> EvaluationArrays:
    """Evaluate the physical surface at fixed-chart UV sites."""
    uv_points = array(points, 2)
    output, arrays = _evaluation_buffers(len(uv_points), derivative)
    library.cpgeo_surface_evaluate_uv(
        handle, array_data_pointer(uv_points), len(uv_points), output
    )
    return arrays


def _take_basis(result, order):
    """Copy a sparse basis result into NumPy arrays and release its native storage."""
    try:
        basis = result.contents
        entry_count = basis.m_nonzero_count
        return BasisValue(
            copy(basis.m_query_point_offsets, (basis.m_query_count + 1,)),
            copy(basis.m_control_indices, (entry_count,)),
            copy(basis.m_value, (entry_count,)),
            copy(basis.m_first, (entry_count, 2)) if order >= 1 else None,
            copy(basis.m_second, (entry_count, 2, 2)) if order >= 2 else None,
        )
    finally:
        library.cpgeo_basis_value_destroy(result)


def surface_basis_reference(
    handle: Handle, points: numpy.ndarray, derivative: int = 0
) -> BasisValue:
    """Evaluate sparse weights and UV derivatives at reference-sphere sites."""
    sites = array(points, 3)
    order = _order(derivative)
    result = Pointer(abi.cpgeo_basis_value)()
    library.cpgeo_surface_basis_reference(
        handle, array_data_pointer(sites), len(sites), order, ctypes.byref(result)
    )
    return _take_basis(result, order)


def surface_basis_uv(
    handle: Handle, points: numpy.ndarray, derivative: int = 0
) -> BasisValue:
    """Evaluate sparse weights and their derivatives at UV sites."""
    uv_points = array(points, 2)
    order = _order(derivative)
    result = Pointer(abi.cpgeo_basis_value)()
    library.cpgeo_surface_basis_uv(
        handle,
        array_data_pointer(uv_points),
        len(uv_points),
        order,
        ctypes.byref(result),
    )
    return _take_basis(result, order)


def _take_mesh(result):
    """Copy the vertices and faces of an owned mesh, then release it."""
    try:
        return unpack_mesh(result.contents)
    finally:
        library.cpgeo_mesh_destroy(result)


def triangulate_reference(sphere_points: numpy.ndarray) -> numpy.ndarray:
    """Triangulate distinct unit-sphere sites, preserving their original indices."""
    points = array(sphere_points).reshape(-1, 3)
    result = Pointer(abi.cpgeo_mesh)()
    library.cpgeo_triangulate_reference(
        array_data_pointer(points), len(points), ctypes.byref(result)
    )
    try:
        mesh = result.contents
        return copy(mesh.m_triangles, (mesh.m_triangle_count, 3))
    finally:
        library.cpgeo_mesh_destroy(result)


def optimize_mesh_edges(
    vertices: numpy.ndarray, faces: numpy.ndarray, max_iterations: int = 100
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Improve physical triangle angles while preserving vertex order."""
    source = _borrow_mesh(vertices, faces)
    result = Pointer(abi.cpgeo_mesh)()
    library.cpgeo_optimize_mesh_edges(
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
    options = abi.cpgeo_sampling_options(seed_size, size(smoothing_sweeps))
    result = Pointer(abi.cpgeo_mesh)()
    library.cpgeo_surface_sample_mesh(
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
    options = abi.cpgeo_sampling_options(seed_size, size(smoothing_sweeps))
    result = Pointer(abi.cpgeo_mesh)()
    library.cpgeo_surface_sample_reference_mesh(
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
    options = abi.cpgeo_reconstruction_options(
        abi.cpgeo_sampling_options(seed_size, size(smoothing_sweeps)),
        matching_alpha is not None,
        0.0 if matching_alpha is None else matching_alpha,
    )
    library.cpgeo_surface_reconstruct(handle, ctypes.byref(options))


def symmetry_mirror(plane: str | ArrayLike = "yz", offset=0.0) -> numpy.ndarray:
    """Build an affine mirror generator through the native C API.

    Args:
        plane: Coordinate plane "xy", "xz" or "yz", or a nonzero normal vector.
        offset: Signed distance along the unit normal, in model units.

    Returns:
        An independently owned row-major matrix with shape (3, 4).
    """
    result = numpy.empty((3, 4), dtype=numpy.float64)
    if isinstance(plane, str):
        axes = {"yz": 0, "xz": 1, "xy": 2}
        if plane.lower() not in axes:
            raise ValueError("Expected plane 'xy', 'xz' or 'yz'")
        library.cpgeo_symmetry_mirror_axis(
            axes[plane.lower()], offset, array_data_pointer(result)
        )
    else:
        normal = array(plane)
        if normal.shape != (3,):
            raise ValueError("Expected a three-component plane normal")
        library.cpgeo_symmetry_mirror_plane(
            array_data_pointer(normal), offset, array_data_pointer(result)
        )
    return result


def symmetry_rotation(
    axis: str | ArrayLike = "z", periods=2, point=None
) -> numpy.ndarray:
    """Build an affine cyclic rotation generator through the native C API.

    Args:
        axis: Positive coordinate direction "x", "y" or "z", or a nonzero direction vector.
        periods: Number of equal sectors per revolution, at least two.
        point: Physical point on the axis. None selects the origin.

    Returns:
        An independently owned (3, 4) matrix for one positive right-hand rotation step.
    """
    origin = None if point is None else array(point)
    if origin is not None and origin.shape != (3,):
        raise ValueError("Expected a three-component point on the rotation axis")
    point_pointer = None if origin is None else array_data_pointer(origin)
    result = numpy.empty((3, 4), dtype=numpy.float64)
    if isinstance(axis, str):
        axes = {"x": 0, "y": 1, "z": 2}
        if axis.lower() not in axes:
            raise ValueError("Expected axis 'x', 'y' or 'z'")
        library.cpgeo_symmetry_rotation_axis(
            axes[axis.lower()], point_pointer, size(periods), array_data_pointer(result)
        )
    else:
        direction = array(axis)
        if direction.shape != (3,):
            raise ValueError("Expected a three-component rotation direction")
        library.cpgeo_symmetry_rotation(
            array_data_pointer(direction),
            point_pointer,
            size(periods),
            array_data_pointer(result),
        )
    return result


def group_options(
    generators,
    spacing,
    fixed_indices,
    primary_direction,
    min_triangle_angle_degrees,
    max_normal_angle_degrees,
):
    generators = numpy.empty((0, 3, 4)) if generators is None else array(generators)
    if generators.ndim != 3 or generators.shape[1:] != (3, 4):
        raise ValueError("Expected (N,3,4) affine symmetry generators")
    fixed = array([] if fixed_indices is None else fixed_indices, integer=True)
    if fixed.ndim != 1:
        raise ValueError("Expected one-dimensional fixed control indices")
    direction = array(primary_direction)
    if direction.shape != (3,):
        raise ValueError("Expected a three-component primary direction")
    group = abi.cpgeo_symmetry_group(
        array_data_pointer(generators),
        len(generators),
        spacing,
        array_data_pointer(fixed),
        len(fixed),
        (Double * 3)(*direction),
        min_triangle_angle_degrees,
        max_normal_angle_degrees,
    )
    group._buffers = (generators, fixed)
    return group


def surface_symmetry(
    handle,
    generators,
    spacing,
    fixed_indices,
    primary_direction,
    apply,
    min_triangle_angle_degrees,
    max_normal_angle_degrees,
):
    group = group_options(
        generators,
        spacing,
        fixed_indices,
        primary_direction,
        min_triangle_angle_degrees,
        max_normal_angle_degrees,
    )
    if apply:
        library.cpgeo_surface_symmetry_apply(handle, ctypes.byref(group))
        state = snapshot_create(handle)
        return SymmetryProjection(
            state.control_points,
            state.triangles,
            state.correspondence,
            state.transforms,
            state.fixed_count,
        )
    result = Pointer(abi.cpgeo_symmetric_mesh)()
    library.cpgeo_surface_symmetry_preview(
        handle, ctypes.byref(group), ctypes.byref(result)
    )
    try:
        data = result.contents
        return SymmetryProjection(
            *unpack_mesh(data.m_mesh), *unpack_map(data.m_correspondence)
        )
    finally:
        library.cpgeo_symmetric_mesh_destroy(result)


def _fit_options(tolerance: float, max_spans: int, target_nodes: int):
    """Encode the shared bicubic fit parameters."""
    return abi.cpgeo_fit_options(tolerance, size(max_spans), size(target_nodes))


def surface_fit_spline_patches(
    handle: Handle,
    tolerance: float = 0.01,
    *,
    max_spans: int = 64,
    target_nodes: int = 64,
) -> FitHandle:
    """Fit spline patches and return a handle owned by the caller."""
    options = _fit_options(tolerance, max_spans, target_nodes)
    result = FitHandle()
    library.cpgeo_surface_fit_spline_patches(
        handle, ctypes.byref(options), ctypes.byref(result)
    )
    return result


def surface_export_step(
    handle: Handle,
    path: str | os.PathLike[str],
    tolerance: float,
    *,
    max_spans: int,
    target_nodes: int,
) -> None:
    """Fit and export directly inside the kernel."""
    options = _fit_options(tolerance, max_spans, target_nodes)
    library.cpgeo_surface_export_step(handle, _utf8_path(path), ctypes.byref(options))


def spline_fit_write_step(handle: FitHandle, path: str | os.PathLike[str]) -> None:
    """Write a STEP solid directly from the native fit handle."""
    library.cpgeo_spline_fit_write_step(handle, _utf8_path(path))
