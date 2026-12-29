"""Archived symmetry inputs shared by the acceptance tests and the benchmark."""

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy
from model_data import cases_for, check_closed_sphere

from cpgeo import symmetry_mirror, symmetry_rotation


class _SymmetryOptions(TypedDict):
    generators: tuple | numpy.ndarray
    seed_size: float
    fixed_control_indices: numpy.ndarray | None
    min_triangle_angle_degrees: float
    max_normal_angle_degrees: float


@dataclass(frozen=True)
class SymmetryCase:
    path: Path
    order: int
    generators: tuple
    minimum_angle: float = 0.1
    normal_limit: float = 150.0

    apply: bool = True
    compare_preview: bool = False
    fixed_count: int | None = None
    source_count: int | None = None
    mapping_stride: int | None = None
    mirror_clearance: float | None = None
    seam_quality: bool = False
    distortion: bool = False
    discarded_face: list[int] | None = None
    cap_heights: tuple[float, ...] = ()
    zipper_quality: bool = False
    upper_rim: float | None = None
    normal_percentile: float | None = None

    def options(self, fixed_indices: numpy.ndarray) -> _SymmetryOptions:
        return _SymmetryOptions(
            generators=self.generators,
            seed_size=1.0,
            fixed_control_indices=fixed_indices if len(fixed_indices) else None,
            min_triangle_angle_degrees=self.minimum_angle,
            max_normal_angle_degrees=self.normal_limit,
        )


mirror_xz = (symmetry_mirror("xz"),)
double_mirror = (*mirror_xz, symmetry_mirror("xy", 40.0))
rotation_z3 = (symmetry_rotation("z", 3),)
GROUPS = {
    "mirror_xz": (2, mirror_xz),
    "rotation_z3": (3, rotation_z3),
    "double_mirror": (4, double_mirror),
    "double_mirror_z3": (12, (*double_mirror, *rotation_z3)),
    "double_mirror_z6": (24, (*double_mirror, symmetry_rotation("z", 6))),
}


def symmetry_cases():
    """Resolve generator groups once for symmetry tests and benchmarks."""
    cases = {}
    for path, options in cases_for("test_symmetry"):
        settings = options.copy()
        name = settings.pop("id")
        if name in cases:
            raise ValueError(f"Duplicate symmetry case {name}")
        cases[name] = SymmetryCase(path, *GROUPS[settings.pop("group")], **settings)
    for path, options in cases_for("test_reconstruction"):
        if initial := options.get("initial_symmetry"):
            name = initial["id"]
            if name in cases:
                raise ValueError(f"Duplicate symmetry case {name}")
            cases[name] = SymmetryCase(path, *GROUPS[initial["group"]])
    return cases


SYMMETRY_CASES = symmetry_cases()


def check_orbits(result, order):
    vertices, faces, relations, transforms, fixed_count = result
    rows = relations.reshape(-1, order, 3)
    assert transforms.shape == (order, 3, 4)
    numpy.testing.assert_allclose(transforms[0], numpy.eye(3, 4))
    numpy.testing.assert_array_equal(
        rows[:, :, 2], numpy.tile(numpy.arange(order), (len(rows), 1))
    )
    numpy.testing.assert_array_equal(rows[:, 0, 0], rows[:, 0, 1])
    assert (rows[:, :, 0] == rows[:, :1, 0]).all()
    primary, image, action = relations.T
    expected = (
        numpy.einsum("nij,nj->ni", transforms[action, :, :3], vertices[primary])
        + transforms[action, :, 3]
    )
    numpy.testing.assert_allclose(vertices[image], expected, atol=1e-9)
    numpy.testing.assert_array_equal(numpy.sort(image), numpy.arange(len(vertices)))
    assert ((image < fixed_count) == (primary < fixed_count)).all()
    check_closed_sphere(vertices, faces)


def check_primary_sources(points, faces, primaries, tolerance=1e-9):
    """Return original vertex indices, checking each inserted control lies inside a source edge."""
    from scipy.spatial import cKDTree

    distances, indices = cKDTree(points).query(primaries)
    inserted = distances > tolerance
    indices[inserted] = -1
    if inserted.any():
        faces = numpy.asarray(faces)
        edges = numpy.unique(
            numpy.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
        )
        starts, ends = points[edges].transpose(1, 0, 2)
        directions = ends - starts
        squared = (directions**2).sum(axis=1)
        midpoints = cKDTree(0.5 * (starts + ends))
        radii = 0.5 * numpy.sqrt(squared.max()) + tolerance
        for point, nearby in zip(
            primaries[inserted], midpoints.query_ball_point(primaries[inserted], radii)
        ):
            offsets = point - starts[nearby]
            weights = (
                numpy.einsum("ij,ij->i", offsets, directions[nearby]) / squared[nearby]
            )
            errors = numpy.linalg.norm(
                offsets - weights[:, None] * directions[nearby], axis=1
            )
            assert ((weights > 0) & (weights < 1) & (errors <= tolerance)).any()
    return indices
