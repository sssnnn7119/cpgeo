"""Exercise ownership, topology updates, and STEP export through the installed Python interface."""
from io import BytesIO

import numpy
import pytest
from cpgeo import CPGEO, triangulate_reference, set_max_threads
from scipy.interpolate import BSpline


@pytest.fixture
def model():
    set_max_threads(2)
    node_indices = numpy.arange(80)
    unit_heights = 1 - 2*(node_indices+.5)/len(node_indices)
    azimuth_angles = numpy.pi*(3-numpy.sqrt(5))*node_indices
    radius = numpy.sqrt(1-unit_heights*unit_heights)
    sphere_points = numpy.column_stack(
        (radius * numpy.cos(azimuth_angles), radius * numpy.sin(azimuth_angles), unit_heights)
    )
    with CPGEO(
        sphere_points * [1.2, 1., .9],
        triangles=triangulate_reference(sphere_points),
        influence_count=12,
    ) as surface:
        yield surface


def test_evaluation_and_snapshot(model):
    uv_points = numpy.array([[.2, -.1], [2., 1.]])
    points, first, second = model.evaluate_uv(uv_points, 2)
    basis = model.basis_uv(uv_points, 2)
    for query_index in range(len(uv_points)):
        entry_start, entry_stop = basis.query_point_offsets[query_index : query_index + 2]
        query_entries = slice(entry_start, entry_stop)
        active_control_points = model.control_points[basis.control_indices[query_entries]]
        numpy.testing.assert_allclose(basis.value[query_entries] @ active_control_points, points[query_index])
        numpy.testing.assert_allclose(active_control_points.T @ basis.first[query_entries], first[query_index])
        weighted_second = numpy.einsum("kd,kij->dij", active_control_points, basis.second[query_entries])
        numpy.testing.assert_allclose(weighted_second, second[query_index])
    snapshot = model.snapshot()
    with CPGEO(snapshot.control_points, snapshot.triangles, snapshot.influence_count) as restored:
        numpy.testing.assert_allclose(restored.evaluate_uv(uv_points), points)
    model.close()
    with pytest.raises(ValueError):
        model.evaluate_uv(uv_points)
    assert basis.second.shape == (len(basis.value), 2, 2)


def test_save_load_npz(model, tmp_path):
    model.control_points = model.control_points + [.5, -.2, 1.]
    expected = model.snapshot()
    uv_points = [[.2, -.1], [.7, .8]]
    baseline = model.evaluate_uv(uv_points, 2)
    path = tmp_path / "control.mesh.npz"
    model.save(tmp_path / "control.mesh")
    with numpy.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"control_points", "cp_faces", "knot_influence_num"}
        numpy.testing.assert_array_equal(archive["control_points"], expected.control_points)
        numpy.testing.assert_array_equal(archive["cp_faces"], expected.triangles)
        assert archive["knot_influence_num"].item() == expected.influence_count
    stream = BytesIO()
    model.save(stream)
    stream.seek(0)
    model.close()
    for source in (path, stream):
        with CPGEO.load(source) as restored:
            for actual, wanted in zip(restored.evaluate_uv(uv_points, 2), baseline):
                numpy.testing.assert_allclose(actual, wanted)
    assert not stream.closed


def test_load_morphopt_archive(model):
    state = model.snapshot()
    stream = BytesIO()
    numpy.savez_compressed(stream, control_points=state.control_points, cp_faces=state.triangles.astype("int64"),
                        knot_influence_num=state.influence_count, cap_indices=[0, 1])
    stream.seek(0)
    with CPGEO.load(stream) as restored:
        numpy.testing.assert_allclose(restored.evaluate_reference(state.reference_nodes),
                                   model.evaluate_reference(state.reference_nodes))
    stream.seek(0)
    with numpy.load(stream) as archive:
        numpy.testing.assert_array_equal(archive["cap_indices"], [0, 1])


def test_sampling_reconstruction_and_preview(model):
    reference_points, faces = model.sample_reference_mesh(.35, 1, fixed_count=2)
    points, triangles = model.sample_mesh(.35, 1, fixed_count=2)
    numpy.testing.assert_equal(reference_points[:2], model.reference_nodes[:2])
    numpy.testing.assert_equal(faces, triangles)
    numpy.testing.assert_allclose(points, model.evaluate_reference(reference_points))
    old = model.control_points
    with pytest.raises(ValueError):
        model.reconstruct(fixed_control_indices=[2, 2])
    numpy.testing.assert_equal(model.control_points, old)
    fixed = model.reconstruct(.35, 1, fixed_control_indices=[3, 0])
    numpy.testing.assert_equal(model.control_points[fixed], old[[3, 0]])
    preview = model.symmetry([mirror(1, .03)], seed_size=.35)
    applied = model.symmetry([mirror(1, .03)], seed_size=.35, apply=True)
    numpy.testing.assert_array_equal(model.correspondence, applied[2])
    for expected, actual in zip(preview, applied):
        numpy.testing.assert_equal(expected, actual)


def test_patches(model):
    fit = model.fit_spline_patches(.015, target_nodes=12)
    assert 0 <= fit.rms_error <= fit.max_error <= .015
    covered_node_count = sum(node_count for face_index, bounds, node_count in fit.domains)
    assert covered_node_count == len(model.reference_nodes)
    random_generator = numpy.random.default_rng(382)
    for patch_domain, (u_breaks, v_breaks), poles in zip(fit.domains, fit.breaks, fit.poles):
        face, bounds = patch_domain[:2]
        local = random_generator.uniform(size=(96, 2))
        root = bounds[:, 0] + local*numpy.diff(bounds).ravel()
        cube_points = numpy.empty((len(local), 3))
        axis = face//2
        axes = [(axis+1)%3, (axis+2)%3]
        cube_points[:, axis] = 1 if face%2 == 0 else -1
        cube_points[:, axes[::(-1 if face%2 else 1)]] = 2*root-1
        target = model.evaluate_reference(cube_points/numpy.linalg.norm(cube_points, axis=1)[:, None])
        basis = [
            BSpline.design_matrix(
                local[:, parameter_axis], numpy.pad(axis_breaks, 3, mode="edge"), 3
            ).toarray()
            for parameter_axis, axis_breaks in enumerate((u_breaks, v_breaks))
        ]
        actual = numpy.einsum("ki,kj,ijd->kd", *basis, poles)
        assert numpy.linalg.norm(actual-target, axis=1).max() <= .015
    with pytest.raises(ValueError):
        fit.poles[0][0, 0] = numpy.nan
    fit.close()


def test_step_export(model, tmp_path, monkeypatch):
    """Check the STEP solid, units, and preservation of existing files on failure."""
    pytest.importorskip("OCP")
    from cpgeo import _step

    fit = model.fit_spline_patches(.015, target_nodes=12)
    path = tmp_path / "曲面.stp"
    fit.write_step(path)
    content = path.read_bytes()
    assert b"MANIFOLD_SOLID_BREP" in content
    assert b"SI_UNIT(.MILLI.,.METRE.)" in content

    def reject_file(file, face_count):
        """Simulate a failed validation after the temporary file has been written."""
        assert file.is_file() and face_count == len(fit.poles)
        raise ValueError("Round trip failed")

    monkeypatch.setattr(_step, "_validate_step", reject_file)
    with pytest.raises(ValueError, match="Round trip failed"):
        fit.write_step(path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == content
    fit.close()
    with pytest.raises(ValueError):
        fit.write_step(path)
    assert path.read_bytes() == content


def test_cluster_connectivity_and_winding():
    # A set of nearly coincident controls inside an otherwise well-spaced mesh.
    random_generator = numpy.random.default_rng(334)
    clustered_points = [.2, -.6, -.77] + 1e-9 * random_generator.normal(size=(60, 3))
    points = numpy.vstack((clustered_points, random_generator.normal(size=(80, 3))))
    points /= numpy.linalg.norm(points, axis=1)[:, None]
    faces = triangulate_reference(points)
    assert len(faces) == 2*len(points)-4
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    assert numpy.all(numpy.unique(numpy.sort(edges, axis=1), axis=0, return_counts=True)[1] == 2)
    first_vertices, second_vertices, third_vertices = points[faces].transpose(1, 0, 2)
    face_normals = numpy.cross(second_vertices - first_vertices, third_vertices - first_vertices)
    assert numpy.all(numpy.einsum("ij,ij->i", first_vertices, face_normals) > 0)


def mirror(axis, offset=0.):
    matrix = numpy.eye(4)
    matrix[axis, axis] = -1.
    matrix[axis, 3] = 2 * offset
    return matrix


def rotation(order):
    angle = 2 * numpy.pi / order
    matrix = numpy.eye(4)
    matrix[:2, :2] = [[numpy.cos(angle), -numpy.sin(angle)], [numpy.sin(angle), numpy.cos(angle)]]
    return matrix


def check_orbits(result, order):
    vertices, faces, relations, transforms, fixed_count = result
    rows = relations.reshape(-1, order, 3)
    assert transforms.shape == (order, 4, 4)
    numpy.testing.assert_allclose(transforms[0], numpy.eye(4))
    numpy.testing.assert_array_equal(rows[:, :, 2], numpy.tile(numpy.arange(order), (len(rows), 1)))
    numpy.testing.assert_array_equal(rows[:, 0, 0], rows[:, 0, 1])
    assert (rows[:, :, 0] == rows[:, :1, 0]).all()
    primary, image, action = relations.T
    expected = numpy.einsum("nij,nj->ni", transforms[action, :3, :3], vertices[primary]) + transforms[action, :3, 3]
    numpy.testing.assert_allclose(vertices[image], expected, atol=1e-9)
    numpy.testing.assert_array_equal(numpy.sort(image), numpy.arange(len(vertices)))
    assert ((image < fixed_count) == (primary < fixed_count)).all()
    edges = numpy.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    assert (numpy.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    assert len(faces) + 4 == 2 * len(vertices)


@pytest.mark.parametrize("axis,positive", [(0, True), (1, False), (2, True)])
def test_mirror_copies_primary_controls_and_stitches_the_cut(model, axis, positive):
    from scipy.spatial import cKDTree

    points, faces = model.control_points, model.triangles
    direction = numpy.eye(3)[axis] * (1 if positive else -1)
    matrix = mirror(axis, .03)
    result = model.symmetry([matrix], primary_direction=direction, seed_size=.35, apply=True)
    check_orbits(result, 2)
    distance = (points[:, axis] - .03) * direction[axis]
    tree = cKDTree(result.control_points)
    primary_faces = faces[(distance[faces] > .18 * .35).all(axis=1)]
    assert len(primary_faces)
    for transform in result.transforms:
        delta, _ = tree.query(points @ transform[:3, :3].T + transform[:3, 3])
        assert numpy.max(delta[primary_faces]) < 1e-10
    # Every stitched control comes from an actual retained source control.
    primary = result.relations[::2, 0]
    assert cKDTree(points[distance >= 0]).query(result.control_points[primary])[0].max() < 1e-10


@pytest.mark.parametrize("generators,order", [
    ([rotation(4)], 4), ([mirror(1), rotation(4)], 8), ([mirror(1), mirror(2), rotation(3)], 12),
    ([mirror(0), mirror(0)], 2), ([rotation(2), numpy.diag([1., -1., -1., 1.])], 4),
])
def test_combined_symmetry_preview_commit_and_snapshot(model, generators, order):
    original = model.snapshot()
    preview = model.symmetry(generators, seed_size=.35)
    numpy.testing.assert_array_equal(model.control_points, original.control_points)
    check_orbits(preview, order)
    from scipy.spatial import cKDTree

    primary = preview.relations[::order, 0]
    source_errors, source_indices = cKDTree(original.control_points).query(preview.control_points[primary])
    assert source_errors.max() < 1e-10
    images = preview.relations.reshape(-1, order, 3)[:, :, 1]
    for action, transform in enumerate(preview.transforms):
        expected = original.control_points[source_indices] @ transform[:3, :3].T + transform[:3, 3]
        numpy.testing.assert_allclose(preview.control_points[images[:, action]], expected, atol=1e-10)

    committed = model.symmetry(generators, seed_size=.35, apply=True)
    for actual, expected in zip(committed, preview):
        numpy.testing.assert_allclose(actual, expected, atol=1e-12)
    state = model.snapshot()
    numpy.testing.assert_equal(state.correspondence, preview.relations)
    numpy.testing.assert_equal(state.transforms, preview.transforms)


@pytest.mark.parametrize("generator,orbit", [(mirror(0), [0, 3]), (rotation(4), [0, 1, 3, 4])])
def test_fixed_prefix_excludes_seam_controls(generator, orbit):
    """Remove prescribed seam and axis sites, preserving all interior fixed orbits."""
    cube = numpy.array([[first, second, third] for first in (-1, 1)
                        for second in (-1, 1) for third in (-1, 1)]) / numpy.sqrt(3.)
    vertices = numpy.vstack((numpy.eye(3), -numpy.eye(3), cube))
    with CPGEO(vertices, triangulate_reference(vertices), influence_count=4) as surface:
        with pytest.raises(ValueError):
            surface.symmetry([generator], fixed_control_indices=[0], apply=True)
        numpy.testing.assert_array_equal(surface.control_points, vertices)
        fixed = [2, *orbit]
        strict = surface.symmetry([generator], fixed_control_indices=fixed)
        forced = surface.symmetry([generator], fixed_control_indices=fixed, replicate_primary=True)
        for actual, expected in zip(forced, strict):
            numpy.testing.assert_array_equal(actual, expected)
        numpy.testing.assert_array_equal(strict.control_points[:strict.fixed_count], vertices[orbit])
        check_orbits(strict, len(orbit))
        primary_only = surface.symmetry([generator], fixed_control_indices=[0], replicate_primary=True)
        check_orbits(primary_only, len(orbit))
        assert set(map(tuple, numpy.round(primary_only.control_points[:primary_only.fixed_count], 12))) == set(map(tuple, vertices[orbit]))
        assert surface.symmetry([generator], fixed_control_indices=[3], replicate_primary=True).fixed_count == 0


def test_rotation_cut_removes_both_seam_rays_but_keeps_their_extensions():
    """A threefold sector has half-plane boundaries, including their common rotation axis."""
    ring = numpy.pi * numpy.arange(12) / 6
    belt = numpy.stack([numpy.cos(ring), numpy.sin(ring), numpy.zeros_like(ring)], axis=1)
    vertices = numpy.vstack([belt, (belt + [0., 0., 1.]) / numpy.sqrt(2.),
                             (belt - [0., 0., 1.]) / numpy.sqrt(2.), [0., 0., 1.], [0., 0., -1.]])
    shift = numpy.array([2., -3., .4])
    generator = rotation(3)
    generator[:3, 3] = shift - generator[:3, :3] @ shift
    with CPGEO(vertices + shift, triangulate_reference(vertices), influence_count=4) as surface:
        result = surface.symmetry([generator], primary_direction=[1., 0., .1], seed_size=.4,
                                  fixed_control_indices=numpy.arange(len(vertices)), apply=True)
    check_orbits(result, 3)
    points = result.control_points - shift
    radius = numpy.linalg.norm(points[:, :2], axis=1)
    angles = numpy.arctan2(points[:, 1], points[:, 0])
    assert radius.min() > 1e-8
    assert (numpy.cos(3 * angles) > -1. + 1e-8).all()
    assert (numpy.cos(3 * angles) > 1. - 1e-8).any()
    assert result.fixed_count == len(points)


def test_seam_removal_with_insufficient_vertices_is_atomic():
    vertices = numpy.vstack((numpy.eye(3), -numpy.eye(3)))
    with CPGEO(vertices, triangulate_reference(vertices), influence_count=4) as surface:
        with pytest.raises(ValueError):
            surface.symmetry([mirror(0)], apply=True)
        numpy.testing.assert_array_equal(surface.control_points, vertices)


def test_translated_axis_and_mirror(model):
    center = numpy.array([1.3, -.7, .5])
    frame = numpy.roll(numpy.eye(3), 1, axis=0)
    generators = []
    for local in (mirror(2), rotation(4)):
        matrix = numpy.eye(4)
        matrix[:3, :3] = frame @ local[:3, :3] @ frame.T
        matrix[:3, 3] = center - matrix[:3, :3] @ center
        generators.append(matrix)
    with CPGEO(model.control_points @ frame.T + center, model.triangles, influence_count=12) as surface:
        result = surface.symmetry(generators, seed_size=.35)
        check_orbits(result, 8)


def test_invalid_symmetry_preserves_surface(model):
    original = model.snapshot()
    invalid = numpy.eye(4)
    invalid[3, 3] = 0
    for generators in ([mirror(0, 10)], [invalid], [mirror(0), mirror(0, 1)]):
        with pytest.raises(ValueError):
            model.symmetry(generators, apply=True)
    numpy.testing.assert_array_equal(model.control_points, original.control_points)
    numpy.testing.assert_array_equal(model.triangles, original.triangles)


def test_insufficient_patch_resolution(model):
    with pytest.raises(ValueError):
        model.fit_spline_patches(tolerance=1e-12, max_spans=1)


def test_sharp_seam_relaxes_normal_target_and_preserves_preview():
    """An unmet normal target still yields a valid closed mesh and an atomic preview."""
    points = numpy.array([[.01, 0, 0], [.01, 1, 0], [.01, 0, 1], [-1, 0, 0]])
    faces = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]]
    with CPGEO(points, faces, influence_count=3) as surface:
        before = surface.snapshot()
        options = dict(min_triangle_angle_degrees=0., max_normal_angle_degrees=90.)
        preview = surface.symmetry([mirror(0)], **options)
        numpy.testing.assert_array_equal(surface.control_points, before.control_points)
        numpy.testing.assert_array_equal(surface.triangles, before.triangles)
        result = surface.symmetry([mirror(0)], apply=True, **options)
        numpy.testing.assert_array_equal(result.control_points, preview.control_points)
        numpy.testing.assert_array_equal(result.triangles, preview.triangles)
    check_orbits(result, 2)
    vertices, triangles = result.control_points, result.triangles
    normals = numpy.cross(vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
                          vertices[triangles[:, 2]] - vertices[triangles[:, 0]])
    normals /= numpy.linalg.norm(normals, axis=1)[:, None]
    edges = numpy.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    pairs = numpy.repeat(numpy.arange(len(triangles)), 3)[numpy.lexsort(edges.T)].reshape(-1, 2)
    assert (normals[pairs[:, 0]] * normals[pairs[:, 1]]).sum(axis=1).min() < 0.


def test_combined_cylinder_preserves_primary_controls_and_seam_spacing():
    """Guard against retaining the narrow rings produced by triangle/plane intersections."""
    from scipy.spatial import cKDTree

    segments, layers = 49, 17
    azimuth = .017 + numpy.arange(segments) * (2 * numpy.pi / segments)
    heights = numpy.linspace(-4., 4., layers)
    rings = [numpy.column_stack((3 * numpy.cos(azimuth), 3 * numpy.sin(azimuth),
                                 numpy.full(segments, height))) for height in heights]
    points = numpy.vstack([*rings, [0, 0, -4.], [0, 0, 4.]])
    faces = []
    for layer in range(layers - 1):
        for column in range(segments):
            start = layer * segments + column
            end = layer * segments + (column + 1) % segments
            faces.extend(((start, end, end + segments), (start, end + segments, start + segments)))
    for column in range(segments):
        following = (column + 1) % segments
        top = (layers - 1) * segments
        faces.extend(((len(points) - 2, following, column), (len(points) - 1, top + column, top + following)))
    with CPGEO(points, faces, influence_count=12) as surface:
        result = surface.symmetry([mirror(1), mirror(2), rotation(6)], seed_size=.5)
    check_orbits(result, 24)
    positions = result.control_points
    assert numpy.abs(positions[:, 2]).min() > 1e-8
    assert numpy.linalg.norm(positions[:, :2], axis=1).min() > 1e-8
    angles = numpy.arctan2(positions[:, 1], positions[:, 0])
    assert numpy.abs(numpy.sin(6 * angles)).min() > 1e-8
    # The positive chamber lies between azimuths 0 and 30 degrees and above the mid-plane.
    clearance = numpy.minimum.reduce([points[:, 1], .5 * points[:, 0] - numpy.sqrt(.75) * points[:, 1], points[:, 2]])
    faces = numpy.asarray(faces)
    interior = faces[(clearance[faces] > .09).all(axis=1)]
    assert len(interior) > 10
    tree = cKDTree(result.control_points)
    for matrix in result.transforms:
        errors, _ = tree.query(points @ matrix[:3, :3].T + matrix[:3, 3])
        assert errors[interior].max() < 1e-9
    primary = result.relations[::24, 0]
    assert cKDTree(points).query(result.control_points[primary])[0].max() < 1e-9
    vertices = result.control_points[result.triangles]
    wall = vertices[numpy.ptp(vertices[:, :, 2], axis=1) > .1]
    short, middle, long = numpy.sort(numpy.linalg.norm(wall - numpy.roll(wall, 1, axis=1), axis=2), axis=1).T
    minimum_angle = numpy.degrees(numpy.arccos(numpy.clip((middle**2 + long**2 - short**2) / (2*middle*long), -1, 1)))
    assert numpy.percentile(minimum_angle, 5) > 15.


def test_symmetry_generator_geometry_and_composition(model):
    """Check axis signs, offset planes, shifted oblique axes and use in a combined constraint."""
    from cpgeo import symmetry_mirror, symmetry_rotation

    for plane, axis in (("yz", 0), ("xz", 1), ("xy", 2)):
        matrix = symmetry_mirror(plane, offset=2.)
        numpy.testing.assert_array_equal(matrix, mirror(axis, 2.))
    numpy.testing.assert_allclose(symmetry_mirror([2., 2., 0.], .5),
                                  symmetry_mirror([1., 1., 0.], .5))
    reflection = symmetry_mirror([2., 2., 0.], .5)
    on_plane = numpy.array([.5 / numpy.sqrt(2.), .5 / numpy.sqrt(2.), 3.])
    numpy.testing.assert_allclose(reflection[:3, :3] @ on_plane + reflection[:3, 3], on_plane)
    numpy.testing.assert_allclose(reflection @ reflection, numpy.eye(4), atol=1e-14)
    numpy.testing.assert_allclose(numpy.linalg.det(reflection), -1.)
    axis_point = numpy.array([1.2, -.7, .5])
    direction = numpy.array([1., 2., 3.])
    rotation_matrix = symmetry_rotation(direction, 5, point=axis_point)
    for point in (axis_point, axis_point + direction):
        numpy.testing.assert_allclose(rotation_matrix[:3, :3] @ point + rotation_matrix[:3, 3], point)
    numpy.testing.assert_allclose(numpy.linalg.matrix_power(rotation_matrix, 5), numpy.eye(4), atol=1e-14)
    numpy.testing.assert_allclose(numpy.linalg.det(rotation_matrix), 1., atol=1e-14)
    for axis_index, axis_name in enumerate(("x", "y", "z")):
        generator = symmetry_rotation(axis_name, 4)
        start = numpy.eye(3)[(axis_index + 1) % 3]
        expected = numpy.eye(3)[(axis_index + 2) % 3]
        numpy.testing.assert_allclose(generator[:3, :3] @ start, expected, atol=1e-15)
    numpy.testing.assert_allclose(symmetry_rotation("z", 4), rotation(4))
    result = model.symmetry([symmetry_mirror("xz"), symmetry_rotation("z", 4)], seed_size=.35)
    check_orbits(result, 8)


@pytest.mark.parametrize("function,options", [
    ("mirror", {"plane": [0., 0., 0.]}),
    ("mirror", {"plane": [1., numpy.nan, 0.]}),
    ("mirror", {"offset": numpy.inf}),
    ("rotation", {"axis": [0., 0., 0.]}),
    ("rotation", {"periods": 1}),
    ("rotation", {"point": [numpy.inf, 0., 0.]}),
])
def test_symmetry_generator_invalid_geometry(function, options):
    """Reject degenerate directions and invalid finite-group geometry through the C API."""
    from cpgeo import symmetry_mirror, symmetry_rotation

    helper = symmetry_mirror if function == "mirror" else symmetry_rotation
    with pytest.raises(ValueError):
        helper(**options)


def test_default_sampling_preserves_existing_reference_topology(model):
    """Default seeds retain their existing triangles when every seed is fixed."""
    state = model.snapshot()
    points, triangles = model.sample_reference_mesh(
        seed_size=1., smoothing_sweeps=0, fixed_count=len(state.reference_nodes)
    )
    numpy.testing.assert_array_equal(points, state.reference_nodes)
    numpy.testing.assert_array_equal(triangles, state.triangles)


@pytest.mark.parametrize("fixture_name,normal_limit,minimum_angle", [
    ("twisted_cavity_reconstruction.npz", 90., 1.),
    ("twisted_cavity_reconstruction.npz", 150., 1.),
    ("twisted_outer_first_reconstruction.npz", 150., .1),
    ("twisted_outer_step11_reconstruction.npz", 150., .1),
])
def test_twisted_actuator_reconstruction_stitches_with_quality_targets(fixture_name, normal_limit, minimum_angle):
    """Replay archived seams with hard topology and distribution-based soft-angle quality."""
    from pathlib import Path
    from cpgeo import symmetry_rotation

    fixture = Path(__file__).parent / "data" / fixture_name
    with numpy.load(fixture) as archive, CPGEO.load(fixture) as surface:
        fixed_indices = archive.get("cap_indices", numpy.empty(0, dtype=int))
        before = surface.snapshot()
        result = surface.symmetry([symmetry_rotation("z", 3)], seed_size=1., apply=True,
                                  fixed_control_indices=fixed_indices, replicate_primary=True,
                                  min_triangle_angle_degrees=minimum_angle, max_normal_angle_degrees=normal_limit)
    check_orbits(result, 3)
    points, triangles = result.control_points, result.triangles
    vectors = numpy.cross(points[triangles[:, 1]] - points[triangles[:, 0]],
                          points[triangles[:, 2]] - points[triangles[:, 0]])
    areas = numpy.linalg.norm(vectors, axis=1)
    assert areas.min() > 1e-10
    normals = vectors / areas[:, None]
    edges = numpy.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    order = numpy.lexsort(edges.T)
    pairs = numpy.repeat(numpy.arange(len(triangles)), 3)[order].reshape(-1, 2)
    cosines = (normals[pairs[:, 0]] * normals[pairs[:, 1]]).sum(axis=1)
    primary = result.relations[::3, 0]
    from scipy.spatial import cKDTree
    errors, source_indices = cKDTree(before.control_points).query(points[primary])
    assert errors.max() < 1e-9
    lookup = numpy.full(len(before.control_points), -1, dtype=int)
    lookup[source_indices] = numpy.arange(len(primary))
    preserved = before.triangles[(lookup[before.triangles] >= 0).all(axis=1)]
    images = result.relations.reshape(-1, 3, 3)[:, :, 1]
    reused = set()
    for tile in range(3):
        source_faces = set(map(tuple, numpy.sort(images[lookup[preserved], tile], axis=1)))
        reused.update(source_faces)
    # Identify copied input faces before the final whole-mesh edge optimization.
    distances, output_indices = cKDTree(points).query(before.control_points)
    source_faces = before.triangles[(distances[before.triangles] < 1e-9).all(axis=1)]
    reused.update(map(tuple, numpy.sort(output_indices[source_faces], axis=1)))
    new_faces = numpy.array([tuple(face) not in reused for face in numpy.sort(triangles, axis=1)])
    new_pairs = new_faces[pairs].any(axis=1)
    assert cosines[new_pairs].min() > -1. + 1e-8
    assert numpy.percentile(cosines[new_pairs], 1) >= numpy.cos(numpy.deg2rad(normal_limit)) - 1e-9
    sides = numpy.sort(numpy.linalg.norm(points[triangles] - points[numpy.roll(triangles, 1, axis=1)], axis=2), axis=1)
    shortest, middle, longest = sides.T
    angles = numpy.rad2deg(numpy.arccos(numpy.clip(
        (middle**2 + longest**2 - shortest**2) / (2*middle*longest), -1., 1.)))
    assert angles[new_faces].min() > minimum_angle
    if fixture_name == "twisted_outer_first_reconstruction.npz":
        double_areas = numpy.linalg.norm(vectors, axis=1)
        distortion = (numpy.square(sides).sum(axis=1) / (2*numpy.sqrt(3)*double_areas))**2
        assert distortion[new_faces].mean() < 5.
        assert numpy.percentile(longest[new_faces], 95) < 3.
        assert numpy.percentile(angles[new_faces], 5) > 15.
    if len(fixed_indices):
        errors = cKDTree(points[:result.fixed_count]).query(before.control_points[fixed_indices])[0]
        assert errors.max() < 1e-9



@pytest.mark.parametrize("normal_limit", [150., 180.])
def test_relaxed_normal_limit_keeps_topology_hard(normal_limit):
    """A sharp triangular prism is feasible with a relaxed angle and zero quality floor."""
    from cpgeo import symmetry_mirror

    points = numpy.array([[.01, 0, 0], [.01, 1, 0], [.01, 0, 1], [-1, 0, 0]])
    faces = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]]
    with CPGEO(points, faces, influence_count=3) as surface:
        result = surface.symmetry([symmetry_mirror()], apply=True,
                                  min_triangle_angle_degrees=0., max_normal_angle_degrees=normal_limit)
    check_orbits(result, 2)
    assert len(result.control_points) == 6


@pytest.mark.parametrize("limits", [
    {"min_triangle_angle_degrees": -1.}, {"min_triangle_angle_degrees": 60.},
    {"min_triangle_angle_degrees": numpy.nan}, {"max_normal_angle_degrees": -1.},
    {"max_normal_angle_degrees": 181.}, {"max_normal_angle_degrees": numpy.inf},
])
def test_invalid_stitching_angle_limits_are_atomic(model, limits):
    """Validate angle domains before modifying the surface."""
    before = model.snapshot()
    with pytest.raises(ValueError):
        model.symmetry([mirror(0)], apply=True, **limits)
    numpy.testing.assert_array_equal(model.control_points, before.control_points)
    numpy.testing.assert_array_equal(model.triangles, before.triangles)


def test_unattainable_minimum_angle_remains_a_quality_target(model):
    """A high requested quality remains a preference and permits a manifold result."""
    result = model.symmetry([mirror(0)], apply=True, min_triangle_angle_degrees=59.)
    check_orbits(result, 2)
    numpy.testing.assert_array_equal(model.control_points, result.control_points)


def test_combined_symmetry_quality_threshold_preserves_fixed_controls():
    """Accept a valid fixed-control seam despite an unmet minimum-angle target."""
    from pathlib import Path

    fixture = Path(__file__).parent / "data" / "combined_symmetry_reconstruction.npz"
    with numpy.load(fixture) as data, CPGEO.load(fixture) as surface:
        before = surface.snapshot()
        options = dict(seed_size=1., fixed_control_indices=data["fixed_control_indices"],
                       replicate_primary=True, apply=True)
        result = surface.symmetry(data["generators"], min_triangle_angle_degrees=1., **options)
        check_orbits(result, 24)
        assert result.fixed_count == len(data["fixed_control_indices"])
        from scipy.spatial import cKDTree
        errors = cKDTree(result.control_points[:result.fixed_count]).query(
            before.control_points[data["fixed_control_indices"]])[0]
        assert errors.max() < 1e-9


@pytest.mark.parametrize("fixture_name", [
    "bending_cavity_sparse_reference.npz", "bending_cavity_before_reconstruction.npz",
    "bending_outer_before_reconstruction.npz",
])
@pytest.mark.parametrize("reverse", [False, True])
def test_reference_hemisphere_harmonic_covers_bending_surfaces(reverse, fixture_name):
    """Keep the bending cavity covered with near-equilateral harmonic reference faces."""
    from pathlib import Path

    fixture = Path(__file__).parent / "data" / fixture_name
    with numpy.load(fixture) as archive:
        points = archive["control_points"]
        triangles = archive["cp_faces"][:, ::-1] if reverse else archive["cp_faces"]
        influence_count = int(archive["knot_influence_num"])
    with CPGEO(points, triangles, influence_count) as surface:
        state = surface.snapshot()
        numpy.testing.assert_array_equal(state.control_points, points)
        numpy.testing.assert_array_equal(state.triangles, triangles)
        nodes = state.reference_nodes
        numpy.testing.assert_allclose(numpy.linalg.norm(nodes, axis=1), 1., atol=1e-12)
        corners = nodes[triangles]
        determinants = numpy.einsum("ij,ij->i", corners[:, 0], numpy.cross(
            corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]))
        denominator = 1 + (corners[:, 0]*corners[:, 1]).sum(axis=1) + (
            corners[:, 1]*corners[:, 2]).sum(axis=1) + (corners[:, 2]*corners[:, 0]).sum(axis=1)
        areas = 2*numpy.arctan2(determinants, denominator)
        assert areas.min() > 0
        assert areas.max() < .1
        sides = numpy.linalg.norm(corners - numpy.roll(corners, 1, axis=1), axis=2)
        double_areas = numpy.linalg.norm(numpy.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]), axis=1)
        shape = numpy.square(sides).sum(axis=1) / (2*numpy.sqrt(3)*double_areas)
        assert shape.mean() < (1.2 if fixture_name == "bending_cavity_sparse_reference.npz" else 1.5)
        assert numpy.percentile(shape, 95) < (1.5 if fixture_name == "bending_cavity_sparse_reference.npz" else 2.)
        assert abs(areas.sum() - 4*numpy.pi) < 1e-8

        random_generator = numpy.random.default_rng(1713)
        global_queries = random_generator.normal(size=(32768, 3))
        global_queries /= numpy.linalg.norm(global_queries, axis=1)[:, None]
        barycentric = numpy.array([[2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]])
        quadrature = numpy.einsum("qv,tvi->tqi", barycentric, corners).reshape(-1, 3)
        quadrature /= numpy.linalg.norm(quadrature, axis=1)[:, None]
        queries = numpy.vstack([global_queries, quadrature])
        basis = surface.basis_reference(queries)
        assert numpy.diff(basis.query_point_offsets).min() >= 3
        effective = numpy.add.reduceat((basis.value > 1e-8).astype(int), basis.query_point_offsets[:-1].astype(numpy.intp))
        assert effective.min() >= 3
        position, first, second = surface.evaluate_reference(queries, 2)
        assert numpy.isfinite(position).all() and numpy.isfinite(first).all() and numpy.isfinite(second).all()
        normals = numpy.cross(first[:, :, 0], first[:, :, 1])
        double_areas = numpy.linalg.norm(normals, axis=1)
        assert (double_areas > 0).all()
        normals /= double_areas[:, None]
        metric = numpy.einsum("pim,pin->pmn", first, first)
        curvature = numpy.einsum("pi,pijk->pjk", normals, second)
        mean_curvature = (metric[:, 0, 0]*curvature[:, 1, 1] - 2*metric[:, 0, 1]*curvature[:, 0, 1] +
                          metric[:, 1, 1]*curvature[:, 0, 0]) / (2*double_areas**2)
        assert numpy.isfinite(mean_curvature).all()


def test_bending_iteration18_symmetry_preserves_controls_and_preview():
    """Replay the archived cut with deterministic network remeshing and intact source controls."""
    from pathlib import Path
    from cpgeo import symmetry_mirror

    fixture = Path(__file__).parent / "data" / "bending_cavity_iteration18_symmetry.npz"
    with numpy.load(fixture) as archive, CPGEO.load(fixture) as surface:
        original_points = surface.control_points
        generators = [symmetry_mirror("xz"), symmetry_mirror("xy", 40.)]
        preview = surface.symmetry(generators, seed_size=1., replicate_primary=True)
        result = surface.symmetry(generators, seed_size=1., replicate_primary=True, apply=True)
        numpy.testing.assert_array_equal(result.control_points, preview.control_points)
        numpy.testing.assert_array_equal(result.triangles, preview.triangles)
        from scipy.spatial import cKDTree
        primary = result.relations[::4, 0]
        assert cKDTree(original_points).query(result.control_points[primary])[0].max() < 1e-9
        queries = surface.reference_nodes[surface.triangles[::16]].mean(axis=1)
        queries /= numpy.linalg.norm(queries, axis=1)[:, None]
        assert numpy.diff(surface.basis_reference(queries).query_point_offsets).min() >= 3
        positions, first = surface.evaluate_reference(queries, 1)
        assert numpy.isfinite(positions).all() and numpy.isfinite(first).all()
        assert (numpy.linalg.norm(numpy.cross(first[:, :, 0], first[:, :, 1]), axis=1) > 0).all()
    check_orbits(result, 4)


def test_workspace_outer_symmetry_with_fixed_caps():
    """Replay the failed workspace outer seam with its actual archived cap controls."""
    from pathlib import Path
    from cpgeo import symmetry_mirror
    from scipy.spatial import cKDTree

    fixture = Path(__file__).parent / "data" / "workspace_outer_before_symmetry.npz"
    with numpy.load(fixture) as archive, CPGEO.load(fixture) as surface:
        original = surface.control_points
        fixed = archive["cap_indices"]
        result = surface.symmetry([symmetry_mirror("xz")], seed_size=1.,
                                  fixed_control_indices=fixed, replicate_primary=True, apply=True)
        check_orbits(result, 2)
        numpy.testing.assert_array_equal(surface.control_points, result.control_points)
        numpy.testing.assert_array_equal(surface.triangles, result.triangles)
        assert cKDTree(result.control_points[:result.fixed_count]).query(original[fixed])[0].max() < 1e-9
        assert numpy.abs(result.control_points[:, 1]).min() > 1e-8
        primary = result.relations[::2, 0]
        assert cKDTree(original).query(result.control_points[primary])[0].max() < 1e-9
        queries = surface.reference_nodes[surface.triangles[::64]].mean(axis=1)
        queries /= numpy.linalg.norm(queries, axis=1)[:, None]
        assert numpy.diff(surface.basis_reference(queries).query_point_offsets).min() >= 3
        positions, first = surface.evaluate_reference(queries, 1)
        assert numpy.isfinite(positions).all() and numpy.isfinite(first).all()
        assert (numpy.linalg.norm(numpy.cross(first[:, :, 0], first[:, :, 1]), axis=1) > 0).all()


def test_workspace_cavity_upper_cap_seam():
    """Preserve a smooth upper rim when stitching the archived unfitted cavity."""
    from pathlib import Path
    from cpgeo import symmetry_mirror

    archive = Path(__file__).parent / "data" / "workspace_cavity_cap_before_symmetry.npz"
    with CPGEO.load(archive) as surface:
        result = surface.symmetry([symmetry_mirror("xz")], seed_size=1., replicate_primary=True)
    points, faces = result.control_points, result.triangles
    corners = points[faces]
    normals = numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    crosses_mirror = (corners[:, :, 1].min(axis=1) < 0.) & (corners[:, :, 1].max(axis=1) > 0.)
    edge_faces = {}
    for face_index, face in enumerate(faces):
        for first, second in zip(face, numpy.roll(face, -1)):
            edge_faces.setdefault(tuple(sorted((first, second))), []).append(face_index)
    cap_edges = [incident for edge, incident in edge_faces.items()
                 if points[list(edge), 2].mean() >= 48. and crosses_mirror[incident].any()]
    assert cap_edges
    for first_face, second_face in cap_edges:
        assert numpy.dot(normals[first_face], normals[second_face]) > 0.
