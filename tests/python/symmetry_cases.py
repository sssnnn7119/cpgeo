"""Archived symmetry inputs shared by the acceptance tests and the benchmark."""

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy

from cpgeo import symmetry_mirror, symmetry_rotation


class _SymmetryOptions(TypedDict):
    generators: tuple | numpy.ndarray
    seed_size: float
    fixed_control_indices: numpy.ndarray | None
    min_triangle_angle_degrees: float
    max_normal_angle_degrees: float


@dataclass(frozen=True)
class SymmetryCase:
    filename: str
    order: int
    generators: tuple | None = None  # None uses the generators stored in the archive.
    fixed_key: str | None = None
    minimum_angle: float = 0.1
    normal_limit: float = 150.0

    @property
    def path(self):
        return Path(__file__).parent / "data" / "symmetry" / self.filename

    def options(self, archive) -> _SymmetryOptions:
        return _SymmetryOptions(
            generators=self.generators
            if self.generators is not None
            else archive["generators"],
            seed_size=1.0,
            fixed_control_indices=archive[self.fixed_key] if self.fixed_key else None,
            min_triangle_angle_degrees=self.minimum_angle,
            max_normal_angle_degrees=self.normal_limit,
        )


mirror_xz = (symmetry_mirror("xz"),)
rotation_z3 = (symmetry_rotation("z", 3),)
SYMMETRY_CASES = {
    "workspace": SymmetryCase(
        "workspace_outer_before_symmetry.npz", 2, mirror_xz, "cap_indices"
    ),
    "workspace_initial": SymmetryCase(
        "workspace3t_step0_initial_outer.npz", 2, mirror_xz, "cap_indices"
    ),
    "workspace_first": SymmetryCase(
        "workspace_outer_first_before_symmetry.npz", 2, mirror_xz, "cap_indices"
    ),
    "workspace5": SymmetryCase(
        "workspace_outer_iter5_before_symmetry.npz", 2, mirror_xz, "cap_indices"
    ),
    "workspace11": SymmetryCase(
        "workspace_outer_iter11_before_symmetry.npz", 2, mirror_xz, "cap_indices"
    ),
    "workspace16": SymmetryCase(
        "workspace_outer_iter16_before_symmetry.npz", 2, mirror_xz, "cap_indices"
    ),
    "workspace_cavity": SymmetryCase(
        "workspace_cavity_cap_before_symmetry.npz", 2, mirror_xz
    ),
    "bending18": SymmetryCase(
        "bending_cavity_iteration18_symmetry.npz",
        4,
        (*mirror_xz, symmetry_mirror("xy", 40.0)),
    ),
    "combined": SymmetryCase(
        "combined_symmetry_reconstruction.npz",
        24,
        fixed_key="fixed_control_indices",
        minimum_angle=1.0,
    ),
    "outer_first": SymmetryCase(
        "twisted_outer_first_reconstruction.npz", 3, rotation_z3, "cap_indices"
    ),
    "outer11": SymmetryCase(
        "twisted_outer_step11_reconstruction.npz", 3, rotation_z3, "cap_indices"
    ),
    "cavity90": SymmetryCase(
        "twisted_cavity_reconstruction.npz",
        3,
        rotation_z3,
        minimum_angle=1.0,
        normal_limit=90.0,
    ),
    "cavity150": SymmetryCase(
        "twisted_cavity_reconstruction.npz", 3, rotation_z3, minimum_angle=1.0
    ),
}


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
    edges = numpy.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    assert (numpy.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    assert len(faces) + 4 == 2 * len(vertices)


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
