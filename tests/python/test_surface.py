"""Exercise ownership, topology updates, and STEP export through the installed Python interface."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy
import pytest
from cpgeo import CPGEO, triangulate_reference, set_max_threads
from scipy.interpolate import BSpline


@pytest.fixture(name="p_tmp_path")
def temporary_directory_path():
    """Provide a temporary directory for the archive and STEP files."""
    with TemporaryDirectory() as directory:
        yield Path(directory)


@pytest.fixture(name="p_monkeypatch")
def step_validator_patch():
    """Restore the STEP validator after the export test."""
    with pytest.MonkeyPatch.context() as patch_context:
        yield patch_context


@pytest.fixture(name="p_model")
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
        p_triangles=triangulate_reference(sphere_points),
        p_influence_count=12,
    ) as surface:
        yield surface


def test_evaluation_and_snapshot(p_model):
    uv_points = numpy.array([[.2, -.1], [2., 1.]])
    points, first, second = p_model.evaluate_uv(uv_points, 2)
    basis = p_model.basis_uv(uv_points, 2)
    for query_index in range(len(uv_points)):
        entry_start, entry_stop = basis.m_query_point_offsets[query_index : query_index + 2]
        query_entries = slice(entry_start, entry_stop)
        active_control_points = p_model.control_points[basis.m_control_indices[query_entries]]
        numpy.testing.assert_allclose(basis.m_value[query_entries] @ active_control_points, points[query_index])
        numpy.testing.assert_allclose(active_control_points.T @ basis.m_first[query_entries], first[query_index])
        weighted_second = numpy.einsum("kd,kij->dij", active_control_points, basis.m_second[query_entries])
        numpy.testing.assert_allclose(weighted_second, second[query_index])
    snapshot = p_model.snapshot()
    with CPGEO(snapshot.m_control_points, snapshot.m_triangles, snapshot.m_influence_count) as restored:
        numpy.testing.assert_allclose(restored.evaluate_uv(uv_points), points)
    p_model.close()
    with pytest.raises(ValueError):
        p_model.evaluate_uv(uv_points)
    assert basis.m_second.shape == (len(basis.m_value), 2, 2)


def test_save_load_npz(p_model, p_tmp_path):
    p_model.control_points = p_model.control_points + [.5, -.2, 1.]
    expected = p_model.snapshot()
    uv_points = [[.2, -.1], [.7, .8]]
    baseline = p_model.evaluate_uv(uv_points, 2)
    path = p_tmp_path / "control.mesh.npz"
    p_model.save(p_tmp_path / "control.mesh")
    with numpy.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"control_points", "cp_faces", "knot_influence_num"}
        numpy.testing.assert_array_equal(archive["control_points"], expected.m_control_points)
        numpy.testing.assert_array_equal(archive["cp_faces"], expected.m_triangles)
        assert archive["knot_influence_num"].item() == expected.m_influence_count
    stream = BytesIO()
    p_model.save(stream)
    stream.seek(0)
    p_model.close()
    for source in (path, stream):
        with CPGEO.load(source) as restored:
            for actual, wanted in zip(restored.evaluate_uv(uv_points, 2), baseline):
                numpy.testing.assert_allclose(actual, wanted)
    assert not stream.closed


def test_load_morphopt_archive(p_model):
    state = p_model.snapshot()
    stream = BytesIO()
    numpy.savez_compressed(stream, control_points=state.m_control_points, cp_faces=state.m_triangles.astype("int64"),
                        knot_influence_num=state.m_influence_count, cap_indices=[0, 1])
    stream.seek(0)
    with CPGEO.load(stream) as restored:
        numpy.testing.assert_allclose(restored.evaluate_reference(state.m_reference_nodes),
                                   p_model.evaluate_reference(state.m_reference_nodes))
    stream.seek(0)
    with numpy.load(stream) as archive:
        numpy.testing.assert_array_equal(archive["cap_indices"], [0, 1])


def test_sampling_reconstruction_and_preview(p_model):
    reference_points, faces = p_model.sample_reference_mesh(.35, 1, p_fixed_count=2)
    points, triangles = p_model.sample_mesh(.35, 1, p_fixed_count=2)
    numpy.testing.assert_equal(reference_points[:2], p_model.reference_nodes[:2])
    numpy.testing.assert_equal(faces, triangles)
    numpy.testing.assert_allclose(points, p_model.evaluate_reference(reference_points))
    old = p_model.control_points
    with pytest.raises(ValueError):
        p_model.reconstruct(p_fixed_control_indices=[2, 2])
    numpy.testing.assert_equal(p_model.control_points, old)
    fixed = p_model.reconstruct(.35, 1, p_fixed_control_indices=[3, 0])
    numpy.testing.assert_equal(p_model.control_points[fixed], old[[3, 0]])
    preview = p_model.symmetry_mirror("xz", .03)
    applied = p_model.symmetry_mirror("xz", .03, p_apply=True)
    numpy.testing.assert_array_equal(p_model.correspondence, applied[2])
    for expected, actual in zip(preview, applied):
        numpy.testing.assert_equal(expected, actual)


def test_patches(p_model):
    fit = p_model.fit_spline_patches(.015, p_target_nodes=12)
    assert 0 <= fit.m_rms_error <= fit.m_max_error <= .015
    covered_node_count = sum(node_count for face_index, bounds, node_count in fit.m_domains)
    assert covered_node_count == len(p_model.reference_nodes)
    random_generator = numpy.random.default_rng(382)
    for patch_domain, (u_breaks, v_breaks), poles in zip(fit.m_domains, fit.m_breaks, fit.m_poles):
        face, bounds = patch_domain[:2]
        local = random_generator.uniform(size=(96, 2))
        root = bounds[:, 0] + local*numpy.diff(bounds).ravel()
        cube_points = numpy.empty((len(local), 3))
        axis = face//2
        axes = [(axis+1)%3, (axis+2)%3]
        cube_points[:, axis] = 1 if face%2 == 0 else -1
        cube_points[:, axes[::(-1 if face%2 else 1)]] = 2*root-1
        target = p_model.evaluate_reference(cube_points/numpy.linalg.norm(cube_points, axis=1)[:, None])
        basis = [
            BSpline.design_matrix(
                local[:, parameter_axis], numpy.pad(axis_breaks, 3, mode="edge"), 3
            ).toarray()
            for parameter_axis, axis_breaks in enumerate((u_breaks, v_breaks))
        ]
        actual = numpy.einsum("ki,kj,ijd->kd", *basis, poles)
        assert numpy.linalg.norm(actual-target, axis=1).max() <= .015
    with pytest.raises(ValueError):
        fit.m_poles[0][0, 0] = numpy.nan
    fit.close()


def test_step_export(p_model, p_tmp_path, p_monkeypatch):
    """Check the STEP solid, units, and preservation of existing files on failure."""
    pytest.importorskip("OCP")
    from cpgeo import _step

    fit = p_model.fit_spline_patches(.015, p_target_nodes=12)
    path = p_tmp_path / "曲面.stp"
    fit.write_step(path)
    content = path.read_bytes()
    assert b"MANIFOLD_SOLID_BREP" in content
    assert b"SI_UNIT(.MILLI.,.METRE.)" in content

    def reject_file(p_file, p_face_count):
        """Simulate a failed validation after the temporary file has been written."""
        assert p_file.is_file() and p_face_count == len(fit.m_poles)
        raise ValueError("Round trip failed")

    p_monkeypatch.setattr(_step, "_validate_step", reject_file)
    with pytest.raises(ValueError, match="Round trip failed"):
        fit.write_step(path)
    assert list(p_tmp_path.iterdir()) == [path]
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


@pytest.mark.parametrize("p_plane,p_axis,p_positive", [("yz", 0, True), ("xz", 1, False), ("xy", 2, True)])
def test_mirror_copies_whole_faces_and_bridges_the_cut(p_model, p_plane, p_axis, p_positive):
    source, faces = p_model.control_points, p_model.triangles
    offset = .03
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    margin = .1 * numpy.linalg.norm(source[edges[:, 0]] - source[edges[:, 1]], axis=1).mean()
    distance = (source[:, p_axis] - offset) * (1 if p_positive else -1)
    retained = numpy.unique(faces[numpy.all(distance[faces] > margin, axis=1)])
    points, triangles, pairs = p_model.symmetry_mirror(p_plane, offset, p_positive, p_apply=True)
    retained_count = len(retained)
    retained_indices = numpy.arange(retained_count)
    numpy.testing.assert_array_equal(pairs, numpy.column_stack((retained_indices, retained_count + retained_indices)))
    numpy.testing.assert_array_equal(points[:retained_count], source[retained])
    reflected = source[retained].copy()
    reflected[:, p_axis] = 2 * offset - reflected[:, p_axis]
    numpy.testing.assert_array_equal(points[retained_count:], reflected)
    assert numpy.any((triangles.min(axis=1) < retained_count) & (triangles.max(axis=1) >= retained_count))
    assert len(triangles) == 2 * len(points) - 4


def test_mirror_retries_clearance_without_splitting_faces():
    points = numpy.array([[.01, 0, 0], [.01, 1, 0], [.01, 0, 1], [-1, 0, 0]])
    faces = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]]
    with CPGEO(points, faces, p_influence_count=3) as surface:
        mirrored, triangles, pairs = surface.symmetry_mirror()
        numpy.testing.assert_array_equal(mirrored[:3], points[:3])
        numpy.testing.assert_array_equal(pairs, [[0, 3], [1, 4], [2, 5]])
        assert len(triangles) == 8
        with pytest.raises(ValueError):
            surface.symmetry_mirror(p_plane_offset=2., p_apply=True)
        numpy.testing.assert_array_equal(surface.control_points, points)


def test_rotational_preview_and_commit(p_model):
    mesh = p_model.symmetry_rotational(4)
    # Original open-sector selection on this asymmetric 80-control fixture.
    base = [6, 11, 14, 19, 27, 32, 35, 40, 45, 48, 53, 61, 66, 69, 74]
    numpy.testing.assert_array_equal(mesh[0][:len(base)], p_model.control_points[base])
    numpy.testing.assert_array_equal(mesh[2], numpy.arange(4 * len(base)).reshape(4, -1).T)
    assert len(mesh[1]) == 2 * len(mesh[0]) - 4
    original = p_model.control_points.copy()
    with pytest.raises(ValueError):
        p_model.symmetry_rotational(1, p_apply=True)
    numpy.testing.assert_equal(p_model.control_points, original)
    assert mesh[2].shape[1] == 4
    for expected, actual in zip(mesh, p_model.symmetry_rotational(4, p_apply=True)):
        numpy.testing.assert_equal(expected, actual)


def test_insufficient_patch_resolution(p_model):
    with pytest.raises(ValueError):
        p_model.fit_spline_patches(p_tolerance=1e-12, p_max_spans=1)
