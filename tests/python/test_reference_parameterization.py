"""Reference-sphere coverage and mapping quality on archived control meshes."""

from pathlib import Path

import numpy
import pytest

from cpgeo import CPGEO


@pytest.mark.parametrize(
    "fixture_name,mean_limit,percentile_limit",
    [
        pytest.param(
            "bending_cavity_sparse_reference.npz", 1.2, 1.5, id="sparse_cavity"
        ),
        pytest.param("bending_cavity_before_reconstruction.npz", 1.5, 2.0, id="cavity"),
        pytest.param("bending_outer_before_reconstruction.npz", 1.5, 2.0, id="outer"),
        pytest.param(
            "workspace3t_step21_middle_cavity.npz",
            1.2,
            1.5,
            id="workspace3t_step21_cavity",
        ),
    ],
)
@pytest.mark.parametrize("reverse", [False, True], ids=["original", "reversed"])
def test_six_chart_reference_covers_surface(
    reverse, fixture_name, mean_limit, percentile_limit
):
    """Check both face windings against the shape limits for this control mesh."""
    fixture = (
        Path(__file__).parent / "data" / "reference_parameterization" / fixture_name
    )
    with numpy.load(fixture) as archive:
        points = archive["control_points"]
        triangles = archive["cp_faces"][:, ::-1] if reverse else archive["cp_faces"]
        influence_count = int(archive["knot_influence_num"])
    with CPGEO(points, triangles, influence_count) as surface:
        state = surface.snapshot()
        numpy.testing.assert_array_equal(state.control_points, points)
        numpy.testing.assert_array_equal(state.triangles, triangles)
        nodes = state.reference_nodes
        assert_balanced_hemispheres(nodes)
        numpy.testing.assert_allclose(numpy.linalg.norm(nodes, axis=1), 1.0, atol=1e-12)
        corners = nodes[triangles]
        determinants = numpy.einsum(
            "ij,ij->i",
            corners[:, 0],
            numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
        )
        denominator = (
            1
            + (corners[:, 0] * corners[:, 1]).sum(axis=1)
            + (corners[:, 1] * corners[:, 2]).sum(axis=1)
            + (corners[:, 2] * corners[:, 0]).sum(axis=1)
        )
        areas = 2 * numpy.arctan2(determinants, denominator)
        assert areas.min() > 0
        sides = numpy.linalg.norm(corners - numpy.roll(corners, 1, axis=1), axis=2)
        double_areas = numpy.linalg.norm(
            numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
            axis=1,
        )
        shape = numpy.square(sides).sum(axis=1) / (2 * numpy.sqrt(3) * double_areas)
        assert shape.mean() < mean_limit
        assert numpy.percentile(shape, 95) < percentile_limit
        assert abs(areas.sum() - 4 * numpy.pi) < 1e-8

        random_generator = numpy.random.default_rng(1713)
        global_queries = random_generator.normal(size=(32768, 3))
        global_queries /= numpy.linalg.norm(global_queries, axis=1)[:, None]
        barycentric = numpy.array(
            [[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]]
        )
        quadrature = numpy.einsum("qv,tvi->tqi", barycentric, corners).reshape(-1, 3)
        quadrature /= numpy.linalg.norm(quadrature, axis=1)[:, None]
        queries = numpy.vstack([global_queries, quadrature])
        assert_regular_mapping(surface, queries)


def assert_balanced_hemispheres(nodes):
    """Count controls on either side of the three equators, sharing boundary knots."""
    positive_fraction = (
        (nodes > 0).sum(axis=0) + 0.5 * (nodes == 0).sum(axis=0)
    ) / len(nodes)
    assert numpy.all((positive_fraction >= 0.45) & (positive_fraction <= 0.55)), (
        positive_fraction
    )


def assert_regular_mapping(surface, queries):
    """Check effective support, tangent area and curvature at the supplied sphere points."""
    basis = surface.basis_reference(queries)
    assert numpy.diff(basis.query_point_offsets).min() >= 3
    effective = numpy.add.reduceat(
        (basis.value > 1e-8).astype(int),
        basis.query_point_offsets[:-1].astype(numpy.intp),
    )
    assert effective.min() >= 3
    position, first, second = surface.evaluate_reference(queries, 2)
    assert (
        numpy.isfinite(position).all()
        and numpy.isfinite(first).all()
        and numpy.isfinite(second).all()
    )
    normals = numpy.cross(first[:, :, 0], first[:, :, 1])
    double_areas = numpy.linalg.norm(normals, axis=1)
    assert (double_areas > 0).all()
    normals /= double_areas[:, None]
    metric = numpy.einsum("pim,pin->pmn", first, first)
    curvature = numpy.einsum("pi,pijk->pjk", normals, second)
    mean_curvature = (
        metric[:, 0, 0] * curvature[:, 1, 1]
        - 2 * metric[:, 0, 1] * curvature[:, 0, 1]
        + metric[:, 1, 1] * curvature[:, 0, 0]
    ) / (2 * double_areas**2)
    assert numpy.isfinite(mean_curvature).all()


def test_reconstruct_step45_middle_cavity():
    """Replay the stopped optimization and inspect its twelve quadrature sites per face."""
    fixture = (
        Path(__file__).parent
        / "data/reference_parameterization/workspace3t_step45_middle_cavity.npz"
    )
    with CPGEO.load(fixture) as surface:
        surface.reconstruct(seed_size=1.0, smoothing_sweeps=4, matching_alpha=0.1)
        state = surface.snapshot()
        assert_balanced_hemispheres(state.reference_nodes)
        a, b, c = state.reference_nodes[state.triangles].transpose(1, 0, 2)
        determinants = numpy.einsum("ij,ij->i", a, numpy.cross(b - a, c - a))
        areas = 2 * numpy.arctan2(determinants, 1 + (a * b + b * c + c * a).sum(axis=1))
        assert areas.min() > 0
        assert areas.max() < 0.01 * (4 * numpy.pi)
        numpy.testing.assert_allclose(areas.sum(), 4 * numpy.pi, atol=1e-8, rtol=0)

        # MorphOpt splits each reference triangle at its spherical edge midpoints.
        midpoints = a + b, b + c, c + a
        ab, bc, ca = (
            points / numpy.linalg.norm(points, axis=1, keepdims=True)
            for points in midpoints
        )
        barycentric = numpy.eye(3) * 0.5 + 1 / 6
        for corners in ((a, ca, ab), (b, ab, bc), (c, bc, ca), (ab, ca, bc)):
            queries = numpy.einsum("qv,vti->tqi", barycentric, corners).reshape(-1, 3)
            queries /= numpy.linalg.norm(queries, axis=1, keepdims=True)
            for batch in numpy.array_split(queries, 4):
                assert_regular_mapping(surface, batch)
