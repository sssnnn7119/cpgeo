"""Reference-sphere coverage and mapping quality on archived control meshes."""

import numpy
import pytest
from model_data import (
    assert_balanced_hemispheres,
    assert_regular_mapping,
    cases_for,
    check_reference_sphere,
)

from cpgeo import CPGEO


@pytest.mark.parametrize(
    "path,mean_limit,percentile_limit",
    [
        pytest.param(
            path, options["mean_limit"], options["percentile_limit"], id=path.stem
        )
        for path, options in cases_for("test_reference_sphere")
    ],
)
@pytest.mark.parametrize("reverse", [False, True], ids=["original", "reversed"])
def test_reference_sphere(reverse, path, mean_limit, percentile_limit):
    """Check both face windings against the shape limits for this control mesh."""
    with CPGEO.load(path) as source:
        mesh = source.snapshot()
    # Recompute reference knots for each winding from the physical mesh alone.
    triangles = mesh.triangles[:, ::-1] if reverse else mesh.triangles
    with CPGEO(mesh.control_points, triangles, mesh.influence_count) as surface:
        state = surface.snapshot()
        numpy.testing.assert_array_equal(state.control_points, mesh.control_points)
        numpy.testing.assert_array_equal(state.triangles, triangles)
        nodes = state.reference_nodes
        assert_balanced_hemispheres(nodes)
        check_reference_sphere(nodes, triangles)
        corners = nodes[triangles]
        sides = numpy.linalg.norm(corners - numpy.roll(corners, 1, axis=1), axis=2)
        double_areas = numpy.linalg.norm(
            numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
            axis=1,
        )
        shape = numpy.square(sides).sum(axis=1) / (2 * numpy.sqrt(3) * double_areas)
        assert shape.mean() < mean_limit
        assert numpy.percentile(shape, 95) < percentile_limit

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


@pytest.mark.parametrize(
    "path,tolerance,max_spans",
    [
        pytest.param(path, options["tolerance"], options["max_spans"], id=path.stem)
        for path, options in cases_for("test_step_fit")
    ],
)
def test_step_fit(path, tolerance, max_spans):
    """Check the archived STEP fitting error and span budget."""
    with (
        CPGEO.load(path) as surface,
        surface.fit_spline_patches(tolerance, max_spans=max_spans) as fit,
    ):
        assert 0 <= fit.rms_error <= fit.max_error <= tolerance
