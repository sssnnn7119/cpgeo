"""Control-point geometry for closed surfaces."""

from ._native import (
    BasisValue,
    SurfaceSnapshot,
    get_max_threads,
    optimize_mesh_edges,
    set_max_threads,
    symmetry_mirror,
    symmetry_rotation,
    triangulate_reference,
)
from .bspline import BSplinePatches
from .surface import CPGEO

__all__ = [
    "CPGEO",
    "BSplinePatches",
    "BasisValue",
    "SurfaceSnapshot",
    "get_max_threads",
    "optimize_mesh_edges",
    "set_max_threads",
    "symmetry_mirror",
    "symmetry_rotation",
    "triangulate_reference",
]
