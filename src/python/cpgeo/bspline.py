"""Python owner of a fitted cpgeo_spline_fit result."""

from functools import cached_property
from threading import RLock

import numpy

from . import capi


class BSplinePatches:
    """A native spline fit with independent NumPy copies of the public patch data."""

    def __init__(p_self, p_handle):
        p_self.m_lock = RLock()
        p_self.m_handle = p_handle
        fit = p_handle.contents
        p_self.m_max_error = fit.m_max_error
        p_self.m_rms_error = fit.m_rms_error
        p_self.m_max_seam_angle_deg = fit.m_max_seam_angle_deg

    @staticmethod
    def _readonly(p_array):
        p_array.flags.writeable = False
        return p_array

    @cached_property
    def m_poles(p_self):
        """Copy pole grids on first access, with the v index varying fastest."""
        with p_self.m_lock:
            fit = p_self.m_handle.contents
            return tuple(
                p_self._readonly(capi.copy(patch.m_poles, (patch.m_u_break_count + 2, patch.m_v_break_count + 2, 3)))
                for patch in fit.m_patches[: fit.m_count]
            )

    @cached_property
    def m_breaks(p_self):
        """Copy each patch's normalized u and v knot partitions."""
        with p_self.m_lock:
            fit = p_self.m_handle.contents
            return tuple(
                (
                    p_self._readonly(capi.copy(patch.m_u_breaks, (patch.m_u_break_count,))),
                    p_self._readonly(capi.copy(patch.m_v_breaks, (patch.m_v_break_count,))),
                )
                for patch in fit.m_patches[: fit.m_count]
            )

    @cached_property
    def m_domains(p_self):
        """Copy root face, parameter bounds and source-node count for each patch."""
        with p_self.m_lock:
            fit = p_self.m_handle.contents
            return tuple(
                (patch.m_face, p_self._readonly(numpy.array(patch.m_bounds).reshape(2, 2)), patch.m_nodes)
                for patch in fit.m_patches[: fit.m_count]
            )

    @cached_property
    def m_frame(p_self):
        """Copy the optional axial chart from the fitted surface."""
        with p_self.m_lock:
            chart = p_self.m_handle.contents.m_chart
            if not chart:
                return None
            axial_chart = chart.contents
            return p_self._readonly(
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

    def write_step(p_self, p_path):
        """Write one millimetre STEP solid using the OCP Python bindings."""
        with p_self.m_lock:
            if not p_self.m_handle:
                raise ValueError("Cannot export a closed spline fit")
            try:
                from ._step import write_step
            except ModuleNotFoundError as error:
                if error.name != "OCP":
                    raise
                raise ImportError("STEP export requires OCP. Install 'cpgeo[step]'.") from error
            write_step(p_self.m_poles, p_self.m_breaks, p_path)

    def close(p_self):
        """Release the native fit. Previously copied arrays retain their data."""
        with p_self.m_lock:
            if p_self.m_handle:
                capi.spline_fit_destroy(p_self.m_handle)
                p_self.m_handle = capi.FitHandle()

    def __enter__(p_self):
        return p_self

    def __exit__(p_self, *p_exception_details):
        p_self.close()

    def __del__(p_self):
        if getattr(p_self, "m_handle", None):
            p_self.close()
