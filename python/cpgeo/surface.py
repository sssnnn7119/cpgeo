"""Closed control-point surfaces backed by an owning CPGEO handle."""

from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import BinaryIO

import numpy

from . import _native
from ._native import BasisValue, SurfaceSnapshot


class CPGEO:
    """Own a closed genus-zero mesh, its fixed control indices and finite symmetry group.

    Fixed indices refer to the supplied mesh. Generators select the primary chamber
    and its images. To restore an already stitched mesh in its exact numbering,
    pass its (correspondence, transforms) pair as restored_map. Each generator and
    transform is a 3×4 matrix with the translation in the last column.
    """

    def __init__(
        self,
        control_points,
        triangles,
        influence_count=20,
        *,
        generators=None,
        fixed_control_indices=None,
        seed_size=1.0,
        primary_direction=(1.0, 0.3535533905932738, 0.24743582965269675),
        min_triangle_angle_degrees=0.1,
        max_normal_angle_degrees=150.0,
        restored_map=None,
        reference_nodes=None,
    ):
        self._lock = RLock()
        self._handle = _native.surface_create(
            control_points,
            triangles,
            influence_count,
            generators,
            seed_size,
            fixed_control_indices,
            primary_direction,
            min_triangle_angle_degrees,
            max_normal_angle_degrees,
            restored_map,
            reference_nodes,
        )

    def snapshot(self) -> SurfaceSnapshot:
        """Copy a complete native snapshot into independently owned NumPy arrays."""
        with self._lock:
            return _native.snapshot_create(self._handle)

    def export_html(self, path: str | PathLike[str]) -> Path:
        """Write a standalone interactive reference-sphere and surface viewer.

        Args:
            path: Destination HTML file in an existing directory.

        Returns:
            The written path. Both views use the current zero-based control indices.
        """
        path = Path(path)
        with self._lock:
            document = _native.surface_export_html(self._handle)
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / "surface.html"
            temporary.write_bytes(document)
            temporary.replace(path)
        return path

    def save(self, file: str | PathLike[str] | BinaryIO) -> None:
        """Save the mesh, construction constraints and current symmetry orbits in an NPZ archive.

        The archive stores symmetry_generators and transforms as arrays of 3×4
        affine matrices in the same order as the snapshot.

        Args:
            file: Destination path or writable binary stream. Paths receive the
                NumPy `.npz` suffix if needed. Caller-owned streams stay open.
        """
        state = self.snapshot()
        fields = {
            "control_points": state.control_points,
            "cp_faces": state.triangles,
            "reference_nodes": state.reference_nodes,
            "knot_influence_num": state.influence_count,
        }
        if len(state.fixed_control_indices):
            fields["fixed_control_indices"] = state.fixed_control_indices
        if len(state.generators):
            fields.update(
                symmetry_generators=state.generators,
                symmetry_spacing=state.symmetry_spacing,
                primary_direction=state.primary_direction,
                min_triangle_angle_degrees=state.min_triangle_angle_degrees,
                max_normal_angle_degrees=state.max_normal_angle_degrees,
                correspondence=state.correspondence,
                transforms=state.transforms,
            )
        if isinstance(file, (str, PathLike)):
            path = Path(file)
            if not path.name.endswith(".npz"):
                path = path.with_name(path.name + ".npz")
            with TemporaryDirectory(dir=path.parent) as directory:
                archive = Path(directory) / path.name
                numpy.savez_compressed(archive, **fields)
                archive.replace(path)
        else:
            numpy.savez_compressed(file, **fields)

    @classmethod
    def load(cls, file: str | PathLike[str] | BinaryIO) -> "CPGEO":
        """Build a surface from a CPGEO or MorphOpt NPZ archive.

        Args:
            file: Archive path or readable, seekable binary stream.

        Returns:
            An independent surface with its native reference parameterization
            and support index initialized from the archived mesh.
        """
        with numpy.load(file, allow_pickle=False) as archive:
            symmetry = {}
            if "symmetry_generators" in archive:
                symmetry = {
                    "generators": archive["symmetry_generators"],
                    "seed_size": archive["symmetry_spacing"].item(),
                    "primary_direction": archive["primary_direction"],
                    "min_triangle_angle_degrees": archive[
                        "min_triangle_angle_degrees"
                    ].item(),
                    "max_normal_angle_degrees": archive[
                        "max_normal_angle_degrees"
                    ].item(),
                    "restored_map": (archive["correspondence"], archive["transforms"]),
                }
            return cls(
                archive["control_points"],
                archive["cp_faces"],
                archive["knot_influence_num"].item(),
                reference_nodes=archive.get("reference_nodes"),
                fixed_control_indices=archive.get("fixed_control_indices"),
                **symmetry,
            )

    def close(self):
        """Release the native model. Independent results keep their arrays."""
        with self._lock:
            if self._handle:
                _native.library.cpgeo_surface_destroy(self._handle)
                self._handle = _native.Handle()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exception_details):
        self.close()

    @property
    def control_points(self):
        return self.snapshot().control_points

    @control_points.setter
    def control_points(self, values):
        self.set_control_points(values)

    def set_control_points(self, values, *, force=False):
        """Set physical controls. Changing a fixed coordinate requires force=True."""
        with self._lock:
            _native.surface_set_control_points(self._handle, values, force)

    @property
    def fixed_control_indices(self):
        """Indices of fixed controls in the current mesh numbering."""
        with self._lock:
            return _native.surface_fixed_control_indices(self._handle)

    @property
    def reference_nodes(self):
        return self.snapshot().reference_nodes

    @property
    def triangles(self):
        return self.snapshot().triangles

    @property
    def correspondence(self):
        return self.snapshot().correspondence

    def evaluate_reference(self, points, derivative=0):
        with self._lock:
            return _native.surface_evaluate_reference(self._handle, points, derivative)

    def evaluate_uv(self, points, derivative=0):
        with self._lock:
            return _native.surface_evaluate_uv(self._handle, points, derivative)

    @staticmethod
    def reference_to_uv(points):
        return _native.reference_to_uv(points)

    @staticmethod
    def uv_to_reference(points, derivative=0):
        return _native.uv_to_reference(points, derivative)

    def basis_reference(self, points, derivative=0) -> BasisValue:
        with self._lock:
            return _native.surface_basis_reference(self._handle, points, derivative)

    def basis_uv(self, points, derivative=0) -> BasisValue:
        with self._lock:
            return _native.surface_basis_uv(self._handle, points, derivative)

    def sample_mesh(
        self, seed_size=1.0, smoothing_sweeps=10, initial_nodes=None, fixed_count=0
    ):
        with self._lock:
            return _native.surface_sample_mesh(
                self._handle, seed_size, smoothing_sweeps, initial_nodes, fixed_count
            )

    def sample_reference_mesh(
        self, seed_size=1.0, smoothing_sweeps=10, initial_nodes=None, fixed_count=0
    ):
        with self._lock:
            return _native.surface_sample_reference_mesh(
                self._handle, seed_size, smoothing_sweeps, initial_nodes, fixed_count
            )

    def reconstruct(
        self,
        seed_size=1.0,
        smoothing_sweeps=10,
        *,
        matching_alpha: float | None = 0.1,
    ):
        with self._lock:
            _native.surface_reconstruct(
                self._handle,
                seed_size,
                smoothing_sweeps,
                matching_alpha=matching_alpha,
            )

    def symmetry(
        self,
        generators,
        *,
        seed_size=1.0,
        fixed_control_indices=None,
        primary_direction=(1.0, 0.3535533905932738, 0.24743582965269675),
        apply=False,
        min_triangle_angle_degrees=0.1,
        max_normal_angle_degrees=150.0,
    ) -> _native.SymmetryProjection:
        """Preview or commit the stitched control mesh of a finite symmetry group.

        Args:
            generators: Physical mirror or rotation matrices with shape (N, 3, 4).
                Build them with cpgeo.symmetry_mirror and cpgeo.symmetry_rotation.
            seed_size: Target physical spacing near the cut. A wide seam can gain
                primary controls interpolated on the original control-mesh edges.
            fixed_control_indices: Source indices. Each retained primary fixed control and all its images form the output fixed prefix.
            primary_direction: Interior ray selecting the retained side of each reflecting plane.
            apply: Publish the mesh, reference parameterization and correspondence on this surface.
            min_triangle_angle_degrees: Preferred minimum new triangle angle, in [0, 60); relaxed for a valid seam.
            max_normal_angle_degrees: Preferred adjacent normal angle, in [0, 180]; relaxed for a valid seam.

        Returns:
            Control points, triangles, (primary, image, transform) rows, shared 3×4 affine
            matrices and the number of leading fixed controls. Each output control occurs
            exactly once as an image.

        Raises:
            ValueError: The cut has no feasible manifold, normal-compatible seam.
        """
        with self._lock:
            return _native.surface_symmetry(
                self._handle,
                generators,
                seed_size,
                fixed_control_indices,
                primary_direction,
                apply,
                min_triangle_angle_degrees,
                max_normal_angle_degrees,
            )

    def fit_spline_patches(self, tolerance=0.01, *, max_spans=64, target_nodes=64):
        from .bspline import BSplinePatches

        with self._lock:
            fit = _native.surface_fit_spline_patches(
                self._handle, tolerance, max_spans=max_spans, target_nodes=target_nodes
            )
        return BSplinePatches(fit)
