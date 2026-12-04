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
