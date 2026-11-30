"""Python owner of a fitted cpgeo_spline_fit result."""

from functools import cached_property
from threading import RLock

import numpy

from . import capi


class BSplinePatches:
    """A native spline fit with independent NumPy copies of the public patch data."""

    def __init__(self, handle):
        self._lock = RLock()
        self._handle = handle
        fit = handle.contents
        self.max_error = fit.max_error
        self.rms_error = fit.rms_error
        self.max_seam_angle_deg = fit.max_seam_angle_deg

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
                self._readonly(capi.copy(patch.poles, (patch.u_break_count + 2, patch.v_break_count + 2, 3)))
                for patch in fit.patches[: fit.count]
            )

    @cached_property
    def breaks(self):
        """Copy each patch's normalized u and v knot partitions."""
        with self._lock:
            fit = self._handle.contents
            return tuple(
                (
                    self._readonly(capi.copy(patch.u_breaks, (patch.u_break_count,))),
                    self._readonly(capi.copy(patch.v_breaks, (patch.v_break_count,))),
                )
                for patch in fit.patches[: fit.count]
            )

    @cached_property
    def domains(self):
        """Copy root face, parameter bounds and source-node count for each patch."""
        with self._lock:
            fit = self._handle.contents
            return tuple(
                (patch.face, self._readonly(numpy.array(patch.bounds).reshape(2, 2)), patch.nodes)
                for patch in fit.patches[: fit.count]
            )

    @cached_property
    def frame(self):
        """Copy the optional axial chart from the fitted surface."""
        with self._lock:
            chart = self._handle.contents.chart
            if not chart:
                return None
            axial_chart = chart.contents
            return self._readonly(
                numpy.array(
                    [
                        *axial_chart.north,
                        *axial_chart.tangent,
                        *axial_chart.bitangent,
                        axial_chart.inverse_pole,
                        axial_chart.north_radius,
                        axial_chart.south_radius,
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
                raise ImportError("STEP export requires OCP. Install 'cpgeo[step]'.") from error
            write_step(self.poles, self.breaks, path)

    def close(self):
        """Release the native fit. Previously copied arrays retain their data."""
        with self._lock:
            if self._handle:
                capi.spline_fit_destroy(self._handle)
                self._handle = capi.FitHandle()

    def __enter__(self):
        return self

    def __exit__(self, *exception_details):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()
