"""Python owner of a fitted cpgeo_spline_fit result."""

from functools import cached_property
from threading import RLock

import numpy

from . import _native


class BSplinePatches:
    """A native spline fit with independent NumPy copies of the public patch data."""

    def __init__(self, handle):
        self._lock = RLock()
        self._handle = handle
        fit = handle.contents
        self.max_error = fit.m_max_error
        self.rms_error = fit.m_rms_error
        self.max_seam_angle_deg = fit.m_max_seam_angle_deg

    @staticmethod
    def _readonly(array):
        array.flags.writeable = False
        return array

    @cached_property
    def poles(self):
        """Copy pole grids on first access, with the v index varying fastest."""
        with self._lock:
            fit = self._handle.contents
            return tuple(
                self._readonly(
                    _native.copy(
                        patch.m_poles,
                        (patch.m_u_break_count + 2, patch.m_v_break_count + 2, 3),
                    )
                )
                for patch in fit.m_patches[: fit.m_patch_count]
            )

    @cached_property
    def breaks(self):
        """Copy each patch's normalized u and v knot partitions."""
        with self._lock:
            fit = self._handle.contents
            return tuple(
                (
                    self._readonly(
                        _native.copy(patch.m_u_breaks, (patch.m_u_break_count,))
                    ),
                    self._readonly(
                        _native.copy(patch.m_v_breaks, (patch.m_v_break_count,))
                    ),
                )
                for patch in fit.m_patches[: fit.m_patch_count]
            )

    @cached_property
    def domains(self):
        """Copy root face, parameter bounds and source-node count for each patch."""
        with self._lock:
            fit = self._handle.contents
            return tuple(
                (
                    patch.m_root_face,
                    self._readonly(numpy.array(patch.m_bounds).reshape(2, 2)),
                    patch.m_source_node_count,
                )
                for patch in fit.m_patches[: fit.m_patch_count]
            )

    @cached_property
    def frame(self):
        """Copy the optional axial chart from the fitted surface."""
        with self._lock:
            chart = self._handle.contents.m_chart
            if not chart:
                return None
            axial_chart = chart.contents
            return self._readonly(
                numpy.array(
                    [
                        *axial_chart.m_north,
                        *axial_chart.m_tangent,
                        *axial_chart.m_bitangent,
                        axial_chart.m_inverse_pole,
                        axial_chart.m_north_radius,
                        axial_chart.m_south_radius,
                    ]
                )
            )

    def write_step(self, path):
        """Write one millimetre STEP solid using the OCP Python bindings."""
        with self._lock:
            if not self._handle:
                raise ValueError("Cannot export a closed spline fit")
            try:
                from ._step import write_step
            except ModuleNotFoundError as error:
                if error.name != "OCP":
                    raise
                raise ImportError(
                    "STEP export requires OCP. Install 'cpgeo[step]'."
                ) from error
            write_step(self.poles, self.breaks, path)

    def close(self):
        """Release the native fit. Previously copied arrays retain their data."""
        with self._lock:
            if self._handle:
                _native.library.cpgeo_spline_fit_destroy(self._handle)
                self._handle = _native.FitHandle()

    def __enter__(self):
        return self

    def __exit__(self, *exception_details):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()
