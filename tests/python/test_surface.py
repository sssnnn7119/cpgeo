"""Exercise ownership, topology updates, and STEP export through the installed Python interface."""
from io import BytesIO

import numpy as np
import pytest
from cpgeo import CPGEO, triangulate_reference, set_max_threads
from scipy.interpolate import BSpline


@pytest.fixture
def model():
    set_max_threads(2)
    i = np.arange(80)
    z = 1 - 2*(i+.5)/len(i)
    a = np.pi*(3-np.sqrt(5))*i
    radius = np.sqrt(1-z*z)
    p = np.column_stack((radius*np.cos(a), radius*np.sin(a), z))
    with CPGEO(p*[1.2, 1., .9], triangles=triangulate_reference(p), influence_count=12) as surface:
        yield surface


def test_evaluation_and_snapshot(model):
    uv = np.array([[.2, -.1], [2., 1.]])
    points, first, second = model.evaluate_uv(uv, 2)
    b = model.basis_uv(uv, 2)
    for row in range(len(uv)):
        lo, hi = b.query_point_offsets[row:row+2]
        p = model.control_points[b.control_indices[lo:hi]]
        np.testing.assert_allclose(b.value[lo:hi] @ p, points[row])
        np.testing.assert_allclose(p.T @ b.first[lo:hi], first[row])
        np.testing.assert_allclose(np.einsum("kd,kij->dij", p, b.second[lo:hi]), second[row])
    snapshot = model.snapshot()
    with CPGEO(snapshot.control_points, snapshot.triangles, snapshot.influence_count) as restored:
        np.testing.assert_allclose(restored.evaluate_uv(uv), points)
    model.close()
    with pytest.raises(ValueError):
        model.evaluate_uv(uv)
    assert b.second.shape == (len(b.value), 2, 2)


def test_save_load_npz(model, tmp_path):
    model.control_points = model.control_points + [.5, -.2, 1.]
    expected = model.snapshot()
    uv = [[.2, -.1], [.7, .8]]
    baseline = model.evaluate_uv(uv, 2)
    path = tmp_path / "control.mesh.npz"
    model.save(tmp_path / "control.mesh")
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"control_points", "cp_faces", "knot_influence_num"}
        np.testing.assert_array_equal(archive["control_points"], expected.control_points)
        np.testing.assert_array_equal(archive["cp_faces"], expected.triangles)
        assert archive["knot_influence_num"].item() == expected.influence_count
    stream = BytesIO()
    model.save(stream)
    stream.seek(0)
    model.close()
    for source in (path, stream):
        with CPGEO.load(source) as restored:
            for actual, wanted in zip(restored.evaluate_uv(uv, 2), baseline):
                np.testing.assert_allclose(actual, wanted)
    assert not stream.closed


def test_load_morphopt_archive(model):
    state = model.snapshot()
    stream = BytesIO()
    np.savez_compressed(stream, control_points=state.control_points, cp_faces=state.triangles.astype("int64"),
                        knot_influence_num=state.influence_count, cap_indices=[0, 1])
    stream.seek(0)
    with CPGEO.load(stream) as restored:
        np.testing.assert_allclose(restored.evaluate_reference(state.reference_nodes),
                                   model.evaluate_reference(state.reference_nodes))
    stream.seek(0)
    with np.load(stream) as archive:
        np.testing.assert_array_equal(archive["cap_indices"], [0, 1])


def test_sampling_reconstruction_and_preview(model):
    ref, faces = model.sample_reference_mesh(.35, 1, fixed_count=2)
    points, triangles = model.sample_mesh(.35, 1, fixed_count=2)
    np.testing.assert_equal(ref[:2], model.reference_nodes[:2])
    np.testing.assert_equal(faces, triangles)
    np.testing.assert_allclose(points, model.evaluate_reference(ref))
    old = model.control_points
    with pytest.raises(ValueError):
        model.reconstruct(fixed_control_indices=[2, 2])
    np.testing.assert_equal(model.control_points, old)
    fixed = model.reconstruct(.35, 1, fixed_control_indices=[3, 0])
    np.testing.assert_equal(model.control_points[fixed], old[[3, 0]])
    preview = model.symmetry_mirror("xz", .03)
    applied = model.symmetry_mirror("xz", .03, apply=True)
    np.testing.assert_array_equal(model.correspondence, applied[2])
    for expected, actual in zip(preview, applied):
        np.testing.assert_equal(expected, actual)


def test_patches(model):
    fit = model.fit_spline_patches(.015, target_nodes=12)
    assert 0 <= fit.rms_error <= fit.max_error <= .015
    assert sum(count for _, _, count in fit.domains) == len(model.reference_nodes)
    rng = np.random.default_rng(382)
    for (face, bounds, _), (u, v), poles in zip(fit.domains, fit.breaks, fit.poles):
        local = rng.uniform(size=(96, 2))
        root = bounds[:, 0] + local*np.diff(bounds).ravel()
        xyz = np.empty((len(local), 3))
        axis = face//2
        axes = [(axis+1)%3, (axis+2)%3]
        xyz[:, axis] = 1 if face%2 == 0 else -1
        xyz[:, axes[::(-1 if face%2 else 1)]] = 2*root-1
        target = model.evaluate_reference(xyz/np.linalg.norm(xyz, axis=1)[:, None])
        basis = [BSpline.design_matrix(local[:, k], np.pad(t, 3, mode="edge"), 3).toarray()
                 for k, t in enumerate((u, v))]
        actual = np.einsum("ki,kj,ijd->kd", *basis, poles)
        assert np.linalg.norm(actual-target, axis=1).max() <= .015
    with pytest.raises(ValueError):
        fit.poles[0][0, 0] = np.nan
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
    rng = np.random.default_rng(334)
    points = np.vstack(([.2, -.6, -.77] + 1e-9*rng.normal(size=(60, 3)), rng.normal(size=(80, 3))))
    points /= np.linalg.norm(points, axis=1)[:, None]
    faces = triangulate_reference(points)
    assert len(faces) == 2*len(points)-4
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    assert np.all(np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)[1] == 2)
    a, b, c = points[faces].transpose(1, 0, 2)
    assert np.all(np.einsum("ij,ij->i", a, np.cross(b-a, c-a)) > 0)


@pytest.mark.parametrize("plane,axis,positive", [("yz", 0, True), ("xz", 1, False), ("xy", 2, True)])
def test_mirror_copies_whole_faces_and_bridges_the_cut(model, plane, axis, positive):
    source, faces = model.control_points, model.triangles
    offset = .03
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    margin = .1 * np.linalg.norm(source[edges[:, 0]] - source[edges[:, 1]], axis=1).mean()
    distance = (source[:, axis] - offset) * (1 if positive else -1)
    retained = np.unique(faces[np.all(distance[faces] > margin, axis=1)])
    points, triangles, pairs = model.symmetry_mirror(plane, offset, positive, apply=True)
    n = len(retained)
    np.testing.assert_array_equal(pairs, np.column_stack((np.arange(n), n + np.arange(n))))
    np.testing.assert_array_equal(points[:n], source[retained])
    reflected = source[retained].copy()
    reflected[:, axis] = 2 * offset - reflected[:, axis]
    np.testing.assert_array_equal(points[n:], reflected)
    assert np.any((triangles.min(axis=1) < n) & (triangles.max(axis=1) >= n))
    assert len(triangles) == 2 * len(points) - 4


def test_mirror_retries_clearance_without_splitting_faces():
    points = np.array([[.01, 0, 0], [.01, 1, 0], [.01, 0, 1], [-1, 0, 0]])
    faces = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]]
    with CPGEO(points, faces, influence_count=3) as surface:
        mirrored, triangles, pairs = surface.symmetry_mirror()
        np.testing.assert_array_equal(mirrored[:3], points[:3])
        np.testing.assert_array_equal(pairs, [[0, 3], [1, 4], [2, 5]])
        assert len(triangles) == 8
        with pytest.raises(ValueError):
            surface.symmetry_mirror(plane_offset=2., apply=True)
        np.testing.assert_array_equal(surface.control_points, points)


def test_rotational_preview_and_commit(model):
    mesh = model.symmetry_rotational(4)
    # Original open-sector selection on this asymmetric 80-control fixture.
    base = [6, 11, 14, 19, 27, 32, 35, 40, 45, 48, 53, 61, 66, 69, 74]
    np.testing.assert_array_equal(mesh[0][:len(base)], model.control_points[base])
    np.testing.assert_array_equal(mesh[2], np.arange(4 * len(base)).reshape(4, -1).T)
    assert len(mesh[1]) == 2 * len(mesh[0]) - 4
    original = model.control_points.copy()
    with pytest.raises(ValueError):
        model.symmetry_rotational(1, apply=True)
    np.testing.assert_equal(model.control_points, original)
    assert mesh[2].shape[1] == 4
    for expected, actual in zip(mesh, model.symmetry_rotational(4, apply=True)):
        np.testing.assert_equal(expected, actual)


def test_insufficient_patch_resolution(model):
    with pytest.raises(ValueError):
        model.fit_spline_patches(tolerance=1e-12, max_spans=1)
