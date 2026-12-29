"""Shared archive location and geometry checks for the regression suites."""

import json
from pathlib import Path

import numpy

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _unique_fields(pairs):
    """Reject duplicate model names or options instead of silently losing cases."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate models.json entry: {key}")
        result[key] = value
    return result


def _read_models():
    """Check that every archive has one entry and all declared tests exist."""
    catalog = json.loads(
        (DATA_DIR / "models.json").read_text(encoding="utf-8"),
        object_pairs_hook=_unique_fields,
    )
    models = catalog["models"]
    files = {
        path.relative_to(DATA_DIR).as_posix() for path in DATA_DIR.rglob("*.cpgeo")
    }
    if not models or files != set(models):
        raise ValueError(
            f"models.json: missing files {sorted(models.keys() - files)}, "
            f"unlisted archives {sorted(files - models.keys())}"
        )
    supported = {
        "test_reference_sphere",
        "test_step_fit",
        "test_symmetry",
        "test_reconstruction",
        "test_volume_mesh",
    }
    if catalog["all_models"] != ["test_archived_model"]:
        raise ValueError("models.json: expected test_archived_model for all models")
    for filename, tests in models.items():
        if Path(filename).name != filename or tests.keys() - supported:
            raise ValueError(
                f"Invalid model or test in models.json: {filename} {tests}"
            )
        for name, options in tests.items():
            if not isinstance(options, dict) and not (
                name == "test_symmetry"
                and isinstance(options, list)
                and options
                and all(isinstance(item, dict) for item in options)
            ):
                raise ValueError(f"Invalid {name} options for {filename}")
    return catalog["all_models"], models


COMMON_TESTS, MODELS = _read_models()


def cases_for(test_name):
    """Yield the input and settings for each invocation of a catalog test."""
    for filename, tests in MODELS.items():
        if test_name in tests:
            options = tests[test_name]
            for case in options if isinstance(options, list) else [options]:
                yield DATA_DIR / filename, case


def check_closed_sphere(vertices, faces):
    """Check a single connected shell with one closed fan per vertex."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    assert len(faces) + 4 == 2 * len(vertices)
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    numpy.testing.assert_array_equal(
        numpy.unique(directed), numpy.arange(len(vertices))
    )
    _, inverse, counts = numpy.unique(
        numpy.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    assert (counts == 2).all()
    pairs = numpy.argsort(inverse.ravel()).reshape(-1, 2)
    numpy.testing.assert_array_equal(directed[pairs[:, 0]], directed[pairs[:, 1], ::-1])

    # Walking next(twin(edge)) must produce exactly one cycle per origin.
    edges = pairs.ravel()
    twins = pairs[:, ::-1].ravel()
    successors = 3 * (twins // 3) + (twins + 1) % 3
    links = csr_matrix((numpy.ones(len(edges)), (edges, successors)))
    fans = connected_components(links, directed=False, return_labels=False)
    assert fans == len(vertices), f"{fans} fans for {len(vertices)} vertices"
    neighbors = csr_matrix((numpy.ones(len(edges)), (edges // 3, twins // 3)))
    assert connected_components(neighbors, directed=False, return_labels=False) == 1


def check_reference_sphere(nodes, triangles):
    """Check positive orientation and one full spherical cover, returning solid angles."""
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
    assert abs(areas.sum() - 4 * numpy.pi) < 1e-8
    return areas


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


def assert_balanced_hemispheres(nodes):
    """Count controls on either side of the three equators, sharing boundary knots."""
    positive_fraction = (
        (nodes > 0).sum(axis=0) + 0.5 * (nodes == 0).sum(axis=0)
    ) / len(nodes)
    assert numpy.all((positive_fraction >= 0.45) & (positive_fraction <= 0.55)), (
        positive_fraction
    )


def check_reconstructed_quadrature(state, surface):
    """Inspect twelve curvature quadrature sites per reconstructed face."""
    assert_balanced_hemispheres(state.reference_nodes)
    a, b, c = state.reference_nodes[state.triangles].transpose(1, 0, 2)
    areas = check_reference_sphere(state.reference_nodes, state.triangles)
    assert areas.max() < 0.01 * (4 * numpy.pi)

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
