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

    def __init__(p_self, p_control_points, p_triangles, p_influence_count=20):
        p_self.m_lock = RLock()
        p_self.m_handle = capi.surface_create(p_control_points, p_triangles, p_influence_count)

    def snapshot(p_self) -> SurfaceSnapshot:
        """Copy a complete native snapshot into independently owned NumPy arrays."""
        with p_self.m_lock:
            return capi.snapshot_create(p_self.m_handle)

    def save(p_self, p_file: str | PathLike[str] | BinaryIO) -> None:
        """Save the control mesh and influence count in the legacy NPZ format.

        Args:
            p_file: Destination path or writable binary stream. Paths receive the
                NumPy `.npz` suffix if needed. Caller-owned streams stay open.
        """
        state = p_self.snapshot()
        fields = dict(
            control_points=state.m_control_points,
            cp_faces=state.m_triangles,
            knot_influence_num=state.m_influence_count,
        )
        if isinstance(p_file, (str, PathLike)):
            path = Path(p_file)
            if not path.name.endswith(".npz"):
                path = path.with_name(path.name + ".npz")
            with TemporaryDirectory(dir=path.parent) as directory:
                archive = Path(directory) / path.name
                numpy.savez_compressed(archive, **fields)
                archive.replace(path)
        else:
            numpy.savez_compressed(p_file, **fields)

    @classmethod
    def load(p_surface_class, p_file: str | PathLike[str] | BinaryIO) -> "CPGEO":
        """Build a surface from a CPGEO or MorphOpt NPZ archive.

        Args:
            p_file: Archive path or readable, seekable binary stream.

        Returns:
            An independent surface with its native reference parameterization
            and support index initialized from the archived mesh.
        """
        with numpy.load(p_file, allow_pickle=False) as archive:
            return p_surface_class(
                archive["control_points"],
                archive["cp_faces"],
                archive["knot_influence_num"].item(),
            )

    def close(p_self):
        """Release the native model. Independent results keep their arrays."""
        with p_self.m_lock:
            if p_self.m_handle:
                capi.surface_destroy(p_self.m_handle)
                p_self.m_handle = None

    def __del__(p_self):
        if getattr(p_self, "m_handle", None):
            p_self.close()

    def __enter__(p_self):
        return p_self

    def __exit__(p_self, *p_exception_details):
        p_self.close()

    @property
    def control_points(p_self):
        return p_self.snapshot().m_control_points

    @control_points.setter
    def control_points(p_self, p_values):
        with p_self.m_lock:
            capi.surface_set_control_points(p_self.m_handle, p_values)

    @property
    def reference_nodes(p_self):
        return p_self.snapshot().m_reference_nodes

    @property
    def triangles(p_self):
        return p_self.snapshot().m_triangles

    @property
    def correspondence(p_self):
        return p_self.snapshot().m_correspondence

    def replace_control_mesh(p_self, p_points, p_triangles):
        """Rebuild from physical coordinates and oriented triangles."""
        with p_self.m_lock:
            capi.surface_replace_control_mesh(p_self.m_handle, p_points, p_triangles)

    def evaluate_reference(p_self, p_points, p_derivative=0):
        with p_self.m_lock:
            return capi.surface_evaluate_reference(p_self.m_handle, p_points, p_derivative)

    def evaluate_uv(p_self, p_points, p_derivative=0):
        with p_self.m_lock:
            return capi.surface_evaluate_uv(p_self.m_handle, p_points, p_derivative)

    @staticmethod
    def reference_to_uv(p_points):
        return capi.reference_to_uv(p_points)

    @staticmethod
    def uv_to_reference(p_points, p_derivative=0):
        return capi.uv_to_reference(p_points, p_derivative)

    def basis_reference(p_self, p_points, p_derivative=0) -> BasisValue:
        with p_self.m_lock:
            return capi.surface_basis_reference(p_self.m_handle, p_points, p_derivative)

    def basis_uv(p_self, p_points, p_derivative=0) -> BasisValue:
        with p_self.m_lock:
            return capi.surface_basis_uv(p_self.m_handle, p_points, p_derivative)

    def sample_mesh(
        p_self, p_seed_size=1.0, p_smoothing_sweeps=10, p_initial_nodes=None, p_fixed_count=0
    ):
        with p_self.m_lock:
            return capi.surface_sample_mesh(
                p_self.m_handle, p_seed_size, p_smoothing_sweeps, p_initial_nodes, p_fixed_count
            )

    def sample_reference_mesh(
        p_self, p_seed_size=1.0, p_smoothing_sweeps=10, p_initial_nodes=None, p_fixed_count=0
    ):
        with p_self.m_lock:
            return capi.surface_sample_reference_mesh(
                p_self.m_handle, p_seed_size, p_smoothing_sweeps, p_initial_nodes, p_fixed_count
            )

    def reconstruct(
        p_self,
        p_seed_size=1.0,
        p_smoothing_sweeps=10,
        *,
        p_matching_alpha=0.1,
        p_fixed_control_indices=None,
    ):
        with p_self.m_lock:
            return capi.surface_reconstruct(
                p_self.m_handle,
                p_seed_size,
                p_smoothing_sweeps,
                p_matching_alpha=p_matching_alpha,
                p_fixed_control_indices=p_fixed_control_indices,
            )

    def symmetry_mirror(
        p_self, p_plane="yz", p_plane_offset=0.0, p_keep_positive=True, *, p_apply=False
    ):
        with p_self.m_lock:
            if not p_apply:
                return capi.surface_symmetry_mirror_preview(
                    p_self.m_handle, p_plane, p_plane_offset, p_keep_positive
                )
            capi.surface_symmetry_mirror_apply(
                p_self.m_handle, p_plane, p_plane_offset, p_keep_positive
            )
            snapshot = p_self.snapshot()
            return snapshot.m_control_points, snapshot.m_triangles, snapshot.m_correspondence

    def symmetry_rotational(p_self, p_periods=2, *, p_apply=False):
        with p_self.m_lock:
            if not p_apply:
                return capi.surface_symmetry_rotational_preview(p_self.m_handle, p_periods)
            capi.surface_symmetry_rotational_apply(p_self.m_handle, p_periods)
            snapshot = p_self.snapshot()
            return snapshot.m_control_points, snapshot.m_triangles, snapshot.m_correspondence

    def fit_spline_patches(p_self, p_tolerance=0.01, *, p_max_spans=64, p_target_nodes=64):
        from .bspline import BSplinePatches

        with p_self.m_lock:
            fit = capi.surface_fit_spline_patches(
                p_self.m_handle, p_tolerance, p_max_spans=p_max_spans, p_target_nodes=p_target_nodes
            )
        return BSplinePatches(fit)
