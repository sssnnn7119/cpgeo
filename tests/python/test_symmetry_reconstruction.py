"""Replay archived symmetry models and check each family's geometric regression."""

from contextlib import contextmanager
from html import escape
from pathlib import Path

import numpy
import pytest
from model_data import cases_for, check_reconstructed_quadrature
from scipy.spatial import cKDTree
from symmetry_cases import (
    SYMMETRY_CASES,
    check_orbits,
    check_primary_sources,
)

from cpgeo import CPGEO


@pytest.fixture(scope="module")
def symmetry_html_directory():
    """Collect standalone viewers under build and write a browsable result index."""
    directory = Path(__file__).resolve().parents[2] / "build/symmetry-reconstruction"
    directory.mkdir(parents=True, exist_ok=True)
    yield directory
    links = "\n".join(
        f'<li><a href="{escape(path.name, quote=True)}">{escape(path.stem)}</a></li>'
        for path in sorted(directory.glob("test_*.html"))
    )
    (directory / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        "<title>对称重建测试结果</title><body>"
        "<h1>对称重建测试结果</h1><p>各文件包含参考球和物理空间网格，可旋转、缩放及选取控制点。</p>"
        f"<ul>{links}</ul></body></html>",
        encoding="utf-8",
    )


@pytest.fixture
def symmetry_html(request, symmetry_html_directory):
    """Export each test instance using its pytest name and an optional stage suffix."""

    def export_result(surface, suffix="", *, influence_count=20):
        """Write a current surface or a symmetry preview with its exact output connectivity."""
        name = request.node.name.replace("[", "__").replace("]", "")
        if suffix:
            name += "__" + suffix
        path = symmetry_html_directory / f"{name}.html"
        if isinstance(surface, CPGEO):
            surface.export_html(path)
        else:
            with CPGEO(
                surface.control_points, surface.triangles, influence_count
            ) as preview:
                preview.export_html(path)
        return path

    return export_result


def signed_volume(mesh):
    """Measure global winding independently of reference sphere orientation."""
    return numpy.linalg.det(mesh.control_points[mesh.triangles]).sum() / 6


@contextmanager
def replay_symmetry(case, export_result):
    """Validate mesh closure, symmetry orbits and fixed controls on the archived input."""
    with CPGEO.load(case.path) as surface:
        before = surface.snapshot()
        options = case.options(before.fixed_control_indices)
        preview = surface.symmetry(**options) if case.compare_preview else None
        result = surface.symmetry(apply=case.apply, **options)
        check_orbits(result, case.order)
        assert signed_volume(before) * signed_volume(result) > 0
        primary = result.relations[:: case.order, 0]
        source_indices = check_primary_sources(
            before.control_points, before.triangles, result.control_points[primary]
        )
        fixed_indices = options["fixed_control_indices"]
        if fixed_indices is not None:
            rows = result.relations.reshape(-1, case.order, 3)
            primary_fixed = numpy.isin(source_indices, fixed_indices)
            expected = numpy.sort(rows[primary_fixed, :, 1].ravel())
            numpy.testing.assert_array_equal(expected, numpy.arange(result.fixed_count))
        if case.apply:
            numpy.testing.assert_array_equal(
                surface.control_points, result.control_points
            )
            numpy.testing.assert_array_equal(surface.triangles, result.triangles)
        if preview is not None:
            numpy.testing.assert_array_equal(
                preview.control_points, result.control_points
            )
            numpy.testing.assert_array_equal(preview.triangles, result.triangles)
        export_result(
            surface if case.apply else result, influence_count=before.influence_count
        )
        yield surface, before, result, source_indices


def adjacent_normals(points, triangles):
    """Return neighboring face indices, normal cosines and double areas."""
    vectors = numpy.cross(
        points[triangles[:, 1]] - points[triangles[:, 0]],
        points[triangles[:, 2]] - points[triangles[:, 0]],
    )
    double_areas = numpy.linalg.norm(vectors, axis=1)
    assert double_areas.min() > 1e-10
    normals = vectors / double_areas[:, None]
    edges = numpy.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    order = numpy.lexsort(edges.T)
    pairs = numpy.repeat(numpy.arange(len(triangles)), 3)[order].reshape(-1, 2)
    cosines = (normals[pairs[:, 0]] * normals[pairs[:, 1]]).sum(axis=1)
    return pairs, cosines, double_areas


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(SYMMETRY_CASES[options["id"]], id=f"{path.stem}-{options['id']}")
        for path, options in cases_for("test_symmetry")
    ],
)
def test_symmetry(case, symmetry_html):
    """Replay each symmetry request with the checks enabled for its geometry."""
    with replay_symmetry(case, symmetry_html) as (
        surface,
        before,
        result,
        source_indices,
    ):
        if case.source_count is not None:
            assert len(before.control_points) == case.source_count
        if case.fixed_count is not None:
            assert (
                result.fixed_count
                == case.fixed_count
                == len(before.fixed_control_indices)
            )
        if case.mapping_stride is not None:
            if case.mirror_clearance is not None:
                assert (
                    numpy.abs(result.control_points[:, 1]).min() > case.mirror_clearance
                )
            check_mapping(surface, case.mapping_stride)
        if case.seam_quality:
            check_seam_quality(case, before, result, source_indices)
        if case.discarded_face is not None:
            check_mirror_caps(case, before, result, symmetry_html)
        if case.zipper_quality:
            check_zipper_quality(result.control_points[result.triangles])
        if case.upper_rim is not None:
            check_upper_rim(result.control_points, result.triangles, case.upper_rim)
        if case.normal_percentile is not None:
            _, cosines, _ = adjacent_normals(result.control_points, result.triangles)
            assert numpy.percentile(cosines, case.normal_percentile) >= numpy.cos(
                numpy.deg2rad(case.normal_limit)
            )


def check_seam_quality(case, before, result, source_indices):
    """Measure angles and shape on newly stitched faces."""
    points, triangles = result.control_points, result.triangles
    pairs, cosines, double_areas = adjacent_normals(points, triangles)
    lookup = numpy.full(len(before.control_points), -1, dtype=int)
    retained = source_indices >= 0
    lookup[source_indices[retained]] = numpy.flatnonzero(retained)
    preserved = before.triangles[(lookup[before.triangles] >= 0).all(axis=1)]
    images = result.relations.reshape(-1, case.order, 3)[:, :, 1]
    reused = set()
    for tile in range(case.order):
        source_faces = set(
            map(tuple, numpy.sort(images[lookup[preserved], tile], axis=1))
        )
        reused.update(source_faces)
    new_faces = numpy.array(
        [tuple(face) not in reused for face in numpy.sort(triangles, axis=1)]
    )
    new_pairs = new_faces[pairs].any(axis=1)
    assert cosines[new_pairs].min() > -1.0 + 1e-8
    assert (
        numpy.percentile(cosines[new_pairs], 1)
        >= numpy.cos(numpy.deg2rad(case.normal_limit)) - 1e-9
    )
    sides = numpy.sort(
        numpy.linalg.norm(
            points[triangles] - points[numpy.roll(triangles, 1, axis=1)], axis=2
        ),
        axis=1,
    )
    shortest, middle, longest = sides.T
    angles = numpy.rad2deg(
        numpy.arccos(
            numpy.clip(
                (middle**2 + longest**2 - shortest**2) / (2 * middle * longest),
                -1.0,
                1.0,
            )
        )
    )
    assert angles[new_faces].min() > case.minimum_angle
    if case.distortion:
        distortion = (
            numpy.square(sides).sum(axis=1) / (2 * numpy.sqrt(3) * double_areas)
        ) ** 2
        assert distortion[new_faces].mean() < 5.0
        assert numpy.percentile(longest[new_faces], 95) < 3.0
        assert numpy.percentile(angles[new_faces], 5) > 15.0


def check_mapping(surface, stride):
    """Check support and tangents at a regular subset of triangle centers."""
    queries = surface.reference_nodes[surface.triangles[::stride]].mean(axis=1)
    queries /= numpy.linalg.norm(queries, axis=1)[:, None]
    assert numpy.diff(surface.basis_reference(queries).query_point_offsets).min() >= 3
    positions, first = surface.evaluate_reference(queries, 1)
    assert numpy.isfinite(positions).all() and numpy.isfinite(first).all()
    assert (
        numpy.linalg.norm(numpy.cross(first[:, :, 0], first[:, :, 1]), axis=1) > 0
    ).all()


def check_mirror_caps(case, before, result, symmetry_html):
    """Check mirror connectivity after changing a discarded source face."""
    points, triangles = result.control_points, result.triangles
    images = result.relations.reshape(-1, 2, 3)[:, :, 1]
    mirror = numpy.empty(len(points), dtype=int)
    mirror[images[:, 0]] = images[:, 1]
    for height in case.cap_heights:
        cap = triangles[(numpy.abs(points[triangles, 2] - height) < 1e-10).all(axis=1)]
        positive = cap[(points[cap, 1] > 0.0).all(axis=1)]
        negative = cap[(points[cap, 1] < 0.0).all(axis=1)]
        assert len(positive) > 0
        assert set(map(tuple, numpy.sort(mirror[positive], axis=1))) == set(
            map(tuple, numpy.sort(negative, axis=1))
        )
    # The new zipper can independently select the same diagonal on both caps.
    # Subdivide the discarded negative source face and verify that its original
    # connectivity has no influence on the stitched result.
    (row,) = numpy.flatnonzero(
        (numpy.sort(before.triangles, axis=1) == case.discarded_face).all(axis=1)
    )
    a, b, c = before.triangles[row]
    center = len(before.control_points)
    modified = numpy.vstack(
        (before.control_points, before.control_points[[a, b, c]].mean(axis=0))
    )
    faces = numpy.vstack(
        (
            before.triangles[:row],
            [[a, b, center], [b, c, center], [c, a, center]],
            before.triangles[row + 1 :],
        )
    )
    with CPGEO(modified, faces, before.influence_count) as changed:
        check = changed.symmetry(**case.options(before.fixed_control_indices))
    symmetry_html(check, "modified-source", influence_count=before.influence_count)
    numpy.testing.assert_array_equal(check.control_points, points)
    numpy.testing.assert_array_equal(check.triangles, triangles)


def check_zipper_quality(vertices):
    """Check triangle shapes along the XZ mirror seam."""
    seam = vertices[
        (vertices[:, :, 1].min(axis=1) < 0.0) & (vertices[:, :, 1].max(axis=1) > 0.0)
    ]
    assert len(seam)
    edges = seam - numpy.roll(seam, 1, axis=1)
    shortest, middle, longest = numpy.sort(numpy.linalg.norm(edges, axis=2), axis=1).T
    double_area = numpy.linalg.norm(numpy.cross(edges[:, 0], edges[:, 1]), axis=1)
    angles = numpy.degrees(
        numpy.arctan2(2.0 * double_area, middle**2 + longest**2 - shortest**2)
    )
    assert angles.min() > 10.0
    assert numpy.percentile(angles, 5) > 17.0
    assert (longest**2 / double_area).max() < 10.0
    assert longest.max() < 3.5


def check_upper_rim(points, faces, upper_rim):
    """Check neighboring face normals across the upper rim."""
    corners = points[faces]
    normals = numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    crosses_mirror = (corners[:, :, 1].min(axis=1) < 0.0) & (
        corners[:, :, 1].max(axis=1) > 0.0
    )
    edge_faces = {}
    for face_index, face in enumerate(faces):
        for first, second in zip(face, numpy.roll(face, -1)):
            edge_faces.setdefault(tuple(sorted((first, second))), []).append(face_index)
    cap_edges = [
        incident
        for edge, incident in edge_faces.items()
        if points[list(edge), 2].mean() >= upper_rim and crosses_mirror[incident].any()
    ]
    assert cap_edges
    for first_face, second_face in cap_edges:
        assert numpy.dot(normals[first_face], normals[second_face]) > 0.0


def test_wide_mirror_seam_uses_source_edges(symmetry_html):
    """A 3.4-unit gap between cylinder rings needs new rails at unit target spacing."""
    from cpgeo import symmetry_mirror

    count = 12
    angles = 2 * numpy.pi * numpy.arange(count) / count
    rings = [
        numpy.column_stack(
            (3 * numpy.cos(angles), numpy.full(count, height), 3 * numpy.sin(angles))
        )
        for height in (-2.7, -1.7, 1.7, 2.7)
    ]
    points = numpy.vstack([*rings, [0, -2.7, 0], [0, 2.7, 0]])
    faces = []
    for column in range(count):
        following = (column + 1) % count
        for layer in range(3):
            start, end = layer * count + column, layer * count + following
            faces.extend(
                ((start, end, end + count), (start, end + count, start + count))
            )
        faces.extend(
            (
                (4 * count, following, column),
                (4 * count + 1, 3 * count + column, 3 * count + following),
            )
        )
    with CPGEO(points, faces, 8) as surface:
        result = surface.symmetry([symmetry_mirror("xz")], seed_size=1.0, apply=True)
        symmetry_html(surface)
    check_orbits(result, 2)
    primary = result.control_points[result.relations[::2, 0]]
    sources = check_primary_sources(points, faces, primary)
    assert (sources < 0).any()
    numpy.testing.assert_allclose(primary[sources < 0, 1], 0.5)
    edges = result.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    endpoints = result.control_points[edges]
    crossing = endpoints[endpoints[:, :, 1].prod(axis=1) < 0]
    assert numpy.linalg.norm(crossing[:, 0] - crossing[:, 1], axis=1).max() < 1.5


@pytest.mark.parametrize("recessed_nodes,depth", [(1, 1.0), (2, 1.0), (3, 2.25)])
def test_zipper_can_close_same_side_ears(recessed_nodes, depth, symmetry_html):
    """Successive ears shorten a rail on both copies before the cross-strip bridge."""
    from cpgeo import symmetry_mirror

    count = 16
    angles = 2 * numpy.pi * numpy.arange(count) / count
    rail = numpy.full(count, 0.33)
    # The deep three-site recess needs a third ear before the next good bridge.
    rail[2 : 2 + recessed_nodes] += depth
    rings = [
        numpy.column_stack((2 * numpy.cos(angles), height, 2 * numpy.sin(angles)))
        for height in (numpy.full(count, -4.0), -rail, rail, numpy.full(count, 4.0))
    ]
    points = numpy.vstack([*rings, [0, -4.0, 0], [0, 4.0, 0]])
    faces = []
    for column in range(count):
        following = (column + 1) % count
        for start in range(0, 3 * count, count):
            i, j = start + column, start + following
            faces.extend(((i, j, j + count), (i, j + count, i + count)))
        faces.extend(
            (
                (4 * count, following, column),
                (4 * count + 1, 3 * count + column, 3 * count + following),
            )
        )
    with CPGEO(points, faces, 8) as surface:
        result = surface.symmetry([symmetry_mirror("xz")], seed_size=0.8)
        symmetry_html(result, influence_count=8)
    tree = cKDTree(result.control_points)
    ear_patterns = []
    for start in (count, 2 * count):
        distance, arc = tree.query(points[start + 1 : start + 3 + recessed_nodes])
        numpy.testing.assert_array_equal(distance, 0.0)
        # The chord spanning the entire recess bounds an ear and a cross-rail face.
        ear_faces = numpy.isin(result.triangles, arc).all(axis=1)
        assert ear_faces.sum() == recessed_nodes
        # Compare connectivity in rail order, independent of copy indices and winding.
        local_index = {vertex: index for index, vertex in enumerate(arc)}
        ear_patterns.append(
            {
                tuple(sorted(local_index[vertex] for vertex in face))
                for face in result.triangles[ear_faces]
            }
        )
        incident = (
            numpy.isin(result.triangles, numpy.take(arc, [0, -1])).sum(axis=1) == 2
        )
        assert incident.sum() == 2 and (incident & ear_faces).sum() == 1
        (bridge,) = result.triangles[incident & ~ear_faces]
        assert numpy.ptp(numpy.sign(result.control_points[bridge, 1])) == 2
    assert ear_patterns[0] == ear_patterns[1]


@contextmanager
def reconstruction_input(path, initial_symmetry):
    """Load a checkpoint or construct its initial symmetry from raw controls."""
    with CPGEO.load(path) as source:
        before = source.snapshot()
        if not initial_symmetry:
            yield source, before
            return
    case = SYMMETRY_CASES[initial_symmetry["id"]]
    with CPGEO(
        before.control_points,
        before.triangles,
        before.influence_count,
        **case.options(before.fixed_control_indices),
    ) as surface:
        yield surface, before


@pytest.mark.parametrize(
    "path,options",
    [
        pytest.param(path, options, id=path.stem)
        for path, options in cases_for("test_reconstruction")
    ],
)
def test_reconstruction(path, options, symmetry_html):
    """Reconstruct each model with its archived constraints and quality checks."""
    with reconstruction_input(path, options.get("initial_symmetry")) as (
        surface,
        before,
    ):
        fixed = surface.control_points[surface.fixed_control_indices]
        if "source_count" in options:
            assert len(before.control_points) == options["source_count"]
        if "fixed_count" in options:
            assert len(fixed) == options["fixed_count"]
        iterations = options.get("iterations", 1)
        assert iterations > 0
        for iteration in range(iterations):
            surface.reconstruct(
                seed_size=options["seed_size"], smoothing_sweeps=4, matching_alpha=0.1
            )
            symmetry_html(
                surface, f"iteration-{iteration + 1}" if iterations > 1 else ""
            )
            state = surface.snapshot()
            assert signed_volume(before) * signed_volume(state) > 0
            if "order" in options:
                check_orbits(
                    (
                        state.control_points,
                        state.triangles,
                        state.correspondence,
                        state.transforms,
                        state.fixed_count,
                    ),
                    options["order"],
                )
            assert state.fixed_count == len(fixed)
            if len(fixed):
                distance, nearest = cKDTree(fixed).query(
                    state.control_points[state.fixed_control_indices]
                )
                assert distance.max() < 1e-10
                assert len(numpy.unique(nearest)) == len(fixed)
            if options.get("check_chamber"):
                check_chamber(state, surface)
            if "cap_heights" in options:
                check_fixed_caps(
                    before, state, fixed, options["cap_heights"], options["cap_radius"]
                )
            if "normal_percentile" in options:
                _, cosines, _ = adjacent_normals(state.control_points, state.triangles)
                target = numpy.cos(numpy.deg2rad(state.max_normal_angle_degrees))
                assert numpy.percentile(cosines, options["normal_percentile"]) >= target
            if options.get("quadrature"):
                check_reconstructed_quadrature(state, surface)


def check_chamber(state, surface):
    """Check chamber clearance, physical triangle area and first derivatives."""
    # Check the final fitted controls against every wall of the primary chamber.
    direction = state.primary_direction
    direction = direction / numpy.linalg.norm(direction)
    normals = direction - numpy.einsum(
        "nij,j->ni", state.transforms[1:, :, :3], direction
    )
    normals /= numpy.linalg.norm(normals, axis=1, keepdims=True)
    center = state.transforms[:, :, 3].mean(axis=0)
    primary_indices = numpy.unique(state.correspondence[:, 0])
    clearance = (state.control_points[primary_indices] - center) @ normals.T
    assert clearance.min() > state.symmetry_spacing * 1e-8
    corners = state.control_points[state.triangles]
    double_areas = numpy.linalg.norm(
        numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
        axis=1,
    )
    assert (double_areas > 1e-12).all()
    queries = state.reference_nodes[state.triangles].mean(axis=1)
    queries /= numpy.linalg.norm(queries, axis=1, keepdims=True)
    support_counts = numpy.diff(surface.basis_reference(queries).query_point_offsets)
    assert support_counts.min() >= 3
    positions, derivatives = surface.evaluate_reference(queries, 1)
    assert numpy.isfinite(positions).all() and numpy.isfinite(derivatives).all()
    assert (
        numpy.linalg.norm(
            numpy.cross(derivatives[:, :, 0], derivatives[:, :, 1]), axis=1
        )
        > 0
    ).all()


def check_fixed_caps(before, state, fixed, cap_heights, cap_radius):
    """Compare the area and orientation of every fixed cap before and after fitting."""
    for height in cap_heights:
        rim = fixed[numpy.abs(fixed[:, 2] - height) < 1e-10]
        assert len(rim) * len(cap_heights) == len(fixed)
        assert numpy.linalg.norm(rim[:, :2], axis=1).max() == pytest.approx(cap_radius)
        source_corners = before.control_points[before.triangles]
        source_cap = source_corners[
            (numpy.abs(source_corners[:, :, 2] - height) < 1e-10).all(axis=1)
        ]
        corners = state.control_points[state.triangles]
        cap = corners[(numpy.abs(corners[:, :, 2] - height) < 1e-10).all(axis=1)]
        assert len(cap) > 0
        source_normals = numpy.cross(
            source_cap[:, 1] - source_cap[:, 0], source_cap[:, 2] - source_cap[:, 0]
        )[:, 2]
        normals = numpy.cross(cap[:, 1] - cap[:, 0], cap[:, 2] - cap[:, 0])[:, 2]
        assert (normals * numpy.sign(source_normals.sum()) > 1e-12).all()
        numpy.testing.assert_allclose(
            numpy.abs(normals).sum(),
            numpy.abs(source_normals).sum(),
            rtol=1e-10,
            atol=1e-10,
        )
