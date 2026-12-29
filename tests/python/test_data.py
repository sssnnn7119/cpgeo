"""Run one geometry regression per .cpgeo archive under tests/data."""

import sys
from pathlib import Path

import numpy
import pytest
from model_data import (
    COMMON_TESTS,
    DATA_DIR,
    MODELS,
    assert_regular_mapping,
    check_closed_sphere,
    check_reference_sphere,
)
from symmetry_cases import check_orbits

from cpgeo import CPGEO


@pytest.mark.parametrize(
    "path", [pytest.param(DATA_DIR / name, id=name) for name in MODELS]
)
def test_archived_model(path):
    """Check stored topology, parameterization and derivatives at every face center."""
    with CPGEO.load(path) as surface:
        state = surface.snapshot()
        assert numpy.isfinite(state.control_points).all()
        if len(state.generators):
            assert len(state.transforms) > 0
            check_orbits(
                (
                    state.control_points,
                    state.triangles,
                    state.correspondence,
                    state.transforms,
                    state.fixed_count,
                ),
                len(state.transforms),
            )
        else:
            check_closed_sphere(state.control_points, state.triangles)

        check_reference_sphere(state.reference_nodes, state.triangles)
        queries = state.reference_nodes[state.triangles].mean(axis=1)
        queries /= numpy.linalg.norm(queries, axis=1, keepdims=True)
        assert_regular_mapping(surface, queries)


if __name__ == "__main__":
    options = sys.argv[1:]
    if options == ["--list"]:
        for filename, tests in MODELS.items():
            print(filename, ", ".join([*COMMON_TESTS, *tests]), sep="  ")
        sys.exit(0)
    suites = [__file__]
    if "--full" in options:
        options.remove("--full")
        for suite in (
            "test_reference_parameterization.py",
            "test_symmetry_reconstruction.py",
            "test_extension_meshing.py",
        ):
            suites.append(str(Path(__file__).with_name(suite)))
    sys.exit(pytest.main([*suites, "-v", *options]))
