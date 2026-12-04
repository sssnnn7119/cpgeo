"""Control-point geometry for closed surfaces."""

from .surface import CPGEO
from ._native import (
    BasisValue,
    SurfaceSnapshot,
    get_max_threads,
    set_max_threads,
    triangulate_reference,
    optimize_mesh_edges,
    symmetry_mirror,
    symmetry_rotation,
)
from .bspline import BSplinePatches

__all__ = [
    "CPGEO",
    "BasisValue",
    "BSplinePatches",
    "get_max_threads",
    "set_max_threads",
    "SurfaceSnapshot",
    "triangulate_reference",
    "optimize_mesh_edges",
    "symmetry_mirror",
    "symmetry_rotation",
]
