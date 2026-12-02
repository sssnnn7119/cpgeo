"""Closed control-point surfaces backed by an owning CPGEO handle."""

from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import BinaryIO

import numpy

from . import capi
from .capi import BasisValue, SurfaceSnapshot


class CPGEO:
    """Own a closed genus-zero control mesh and its reference parameterization."""

    def __init__(self, control_points, triangles, influence_count=20):
        self._lock = RLock()
        self._handle = capi.surface_create(control_points, triangles, influence_count)

    def snapshot(self) -> SurfaceSnapshot:
        """Copy a complete native snapshot into independently owned NumPy arrays."""
        with self._lock:
            return capi.snapshot_create(self._handle)

    def save(self, file: str | PathLike[str] | BinaryIO) -> None:
        """Save the control mesh and influence count in the legacy NPZ format.

        Args:
            file: Destination path or writable binary stream. Paths receive the
                NumPy `.npz` suffix if needed. Caller-owned streams stay open.
        """
        state = self.snapshot()
        fields = dict(
            control_points=state.control_points,
            cp_faces=state.triangles,
            knot_influence_num=state.influence_count,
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
            return cls(
                archive["control_points"],
                archive["cp_faces"],
                archive["knot_influence_num"].item(),
            )

    def close(self):
        """Release the native model. Independent results keep their arrays."""
        with self._lock:
            if self._handle:
                capi.surface_destroy(self._handle)
                self._handle = None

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
        with self._lock:
            capi.surface_set_control_points(self._handle, values)

    @property
    def reference_nodes(self):
        return self.snapshot().reference_nodes

    @property
    def triangles(self):
        return self.snapshot().triangles

    @property
    def correspondence(self):
        return self.snapshot().correspondence

    def replace_control_mesh(self, points, triangles):
        """Rebuild from physical coordinates and oriented triangles."""
        with self._lock:
            capi.surface_replace_control_mesh(self._handle, points, triangles)

    def evaluate_reference(self, points, derivative=0):
        with self._lock:
            return capi.surface_evaluate_reference(self._handle, points, derivative)

    def evaluate_uv(self, points, derivative=0):
        with self._lock:
            return capi.surface_evaluate_uv(self._handle, points, derivative)

    @staticmethod
    def reference_to_uv(points):
        return capi.reference_to_uv(points)

    @staticmethod
    def uv_to_reference(points, derivative=0):
        return capi.uv_to_reference(points, derivative)

    def basis_reference(self, points, derivative=0) -> BasisValue:
        with self._lock:
            return capi.surface_basis_reference(self._handle, points, derivative)

    def basis_uv(self, points, derivative=0) -> BasisValue:
        with self._lock:
            return capi.surface_basis_uv(self._handle, points, derivative)

    def sample_mesh(
        self, seed_size=1.0, smoothing_sweeps=10, initial_nodes=None, fixed_count=0
    ):
        with self._lock:
            return capi.surface_sample_mesh(
                self._handle, seed_size, smoothing_sweeps, initial_nodes, fixed_count
            )

    def sample_reference_mesh(
        self, seed_size=1.0, smoothing_sweeps=10, initial_nodes=None, fixed_count=0
    ):
        with self._lock:
            return capi.surface_sample_reference_mesh(
                self._handle, seed_size, smoothing_sweeps, initial_nodes, fixed_count
            )

    def reconstruct(
        self,
        seed_size=1.0,
        smoothing_sweeps=10,
        *,
        matching_alpha=0.1,
        fixed_control_indices=None,
    ):
        with self._lock:
            return capi.surface_reconstruct(
                self._handle,
                seed_size,
                smoothing_sweeps,
                matching_alpha=matching_alpha,
                fixed_control_indices=fixed_control_indices,
            )

    def symmetry(self, generators, *, seed_size=1., fixed_control_indices=None, replicate_primary=False,
                 primary_direction=(1., .3535533905932738, .24743582965269675), apply=False,
                 min_triangle_angle_degrees=.1, max_normal_angle_degrees=150.) -> capi.SymmetryProjection:
        """Preview or commit the stitched control mesh of a finite symmetry group.

        Args:
            generators: Physical mirror or rotation matrices with shape (N, 4, 4).
                Build them with cpgeo.symmetry_mirror and cpgeo.symmetry_rotation.
            seed_size: Target physical spacing near the cut. A wide seam can gain
                primary controls interpolated on the original control-mesh edges.
            fixed_control_indices: Prescribed controls in source numbering. Sites on the cutting seam are discarded.
            replicate_primary: Copy primary fixed labels. The default validates the input fixed orbits.
            primary_direction: Interior ray selecting the retained side of each reflecting plane.
            apply: Publish the mesh, reference parameterization and correspondence on this surface.
            min_triangle_angle_degrees: Preferred minimum new triangle angle, in [0, 60); relaxed for a valid seam.
            max_normal_angle_degrees: Preferred adjacent normal angle, in [0, 180]; relaxed for a valid seam.

        Returns:
            Control points, triangles, (primary, image, transform) rows, shared homogeneous
            matrices and the number of leading fixed controls. Each output control occurs
            exactly once as an image.

        Raises:
            ValueError: The cut has no feasible manifold, normal-compatible seam.
        """
        with self._lock:
            return capi.surface_symmetry(self._handle, generators, seed_size, fixed_control_indices,
                                         replicate_primary, primary_direction, apply,
                                         min_triangle_angle_degrees, max_normal_angle_degrees)

    def fit_spline_patches(self, tolerance=0.01, *, max_spans=64, target_nodes=64):
        from .bspline import BSplinePatches

        with self._lock:
            fit = capi.surface_fit_spline_patches(
                self._handle, tolerance, max_spans=max_spans, target_nodes=target_nodes
            )
        return BSplinePatches(fit)
