"""Exercise ownership, topology updates, and STEP export through the installed Python interface."""

import json
import re
from io import BytesIO

import numpy
import pytest
from scipy.interpolate import BSpline
from symmetry_cases import check_orbits, check_primary_sources

from cpgeo import CPGEO, set_max_threads, triangulate_reference


@pytest.fixture
def model():
    set_max_threads(2)
    node_indices = numpy.arange(80)
    unit_heights = 1 - 2 * (node_indices + 0.5) / len(node_indices)
    azimuth_angles = numpy.pi * (3 - numpy.sqrt(5)) * node_indices
    radius = numpy.sqrt(1 - unit_heights * unit_heights)
    sphere_points = numpy.column_stack(
        (
            radius * numpy.cos(azimuth_angles),
            radius * numpy.sin(azimuth_angles),
            unit_heights,
        )
    )
    with CPGEO(
        sphere_points * [1.2, 1.0, 0.9],
        triangles=triangulate_reference(sphere_points),
        influence_count=12,
    ) as surface:
        yield surface


def test_evaluation_and_snapshot(model):
    uv_points = numpy.array([[0.2, -0.1], [2.0, 1.0]])
    points, first, second = model.evaluate_uv(uv_points, 2)
    basis = model.basis_uv(uv_points, 2)
    for query_index in range(len(uv_points)):
        entry_start, entry_stop = basis.query_point_offsets[
            query_index : query_index + 2
        ]
        query_entries = slice(entry_start, entry_stop)
        active_control_points = model.control_points[
            basis.control_indices[query_entries]
        ]
        numpy.testing.assert_allclose(
            basis.value[query_entries] @ active_control_points, points[query_index]
        )
        numpy.testing.assert_allclose(
            active_control_points.T @ basis.first[query_entries], first[query_index]
        )
        weighted_second = numpy.einsum(
            "kd,kij->dij", active_control_points, basis.second[query_entries]
        )
        numpy.testing.assert_allclose(weighted_second, second[query_index])
    snapshot = model.snapshot()
    assert snapshot.generators.shape == snapshot.transforms.shape == (0, 3, 4)
    with CPGEO(
        snapshot.control_points, snapshot.triangles, snapshot.influence_count
    ) as restored:
        numpy.testing.assert_allclose(restored.evaluate_uv(uv_points), points)
    model.close()
    with pytest.raises(ValueError):
        model.evaluate_uv(uv_points)
    assert basis.second.shape == (len(basis.value), 2, 2)


def test_export_html(model, tmp_path):
    """Match both viewer geometries and every selectable index to the native state."""
    path = tmp_path / "曲面.html"
    assert model.export_html(path) == path
    html = path.read_text(encoding="utf-8")
    match = re.search(
        r'<script id="geometry" type="application/json">(.+?)</script>', html
    )
    assert match
    data = json.loads(match[1])
    state = model.snapshot()
    numpy.testing.assert_array_equal(data["reference"], state.reference_nodes)
    numpy.testing.assert_array_equal(data["controls"], state.control_points)
    numpy.testing.assert_array_equal(data["faces"], state.triangles)
    numpy.testing.assert_allclose(
        data["mapped"], model.evaluate_reference(state.reference_nodes)
    )
    model.close()
    with pytest.raises(ValueError):
        model.export_html(path)
    assert path.read_text(encoding="utf-8") == html


def test_save_load_cpgeo(model, tmp_path, monkeypatch):
    """Round-trip native geometry through a Unicode path and a binary stream."""

    def unexpected_codec(*args, **kwargs):
        pytest.fail("Model serialization belongs to the C++ kernel")

    for name in ("savez", "savez_compressed", "load"):
        monkeypatch.setattr(numpy, name, unexpected_codec)
    model.control_points = model.control_points + [0.5, -0.2, 1.0]
    expected = model.snapshot()
    uv_points = [[0.2, -0.1], [0.7, 0.8]]
    baseline = model.evaluate_uv(uv_points, 2)
    path = tmp_path / "曲面.mesh.cpgeo"
    model.save(tmp_path / "曲面.mesh")
    assert list(tmp_path.iterdir()) == [path]
    stream = BytesIO()
    model.save(stream)
    assert stream.getvalue() == path.read_bytes()
    stream.seek(0)
    model.close()
    for source in (path, stream):
        with CPGEO.load(source) as restored:
            state = restored.snapshot()
            for field in expected._fields:
                numpy.testing.assert_array_equal(
                    getattr(state, field), getattr(expected, field), err_msg=field
                )
            for actual, wanted in zip(restored.evaluate_uv(uv_points, 2), baseline):
                numpy.testing.assert_allclose(actual, wanted)
    assert not stream.closed


def test_model_suffix_and_overwrite(model, tmp_path):
    """Normalize the file suffix and replace a single model on repeated saves."""
    path = tmp_path / "model.cpgeo"
    model.save(tmp_path / "model.npz")
    assert list(tmp_path.iterdir()) == [path]
    model.control_points = model.control_points + [1.0, 0.0, 0.0]
    model.save(path)
    assert list(tmp_path.iterdir()) == [path]
    with CPGEO.load(path) as restored:
        numpy.testing.assert_array_equal(restored.control_points, model.control_points)
    previous = path.read_bytes()
    model.close()
    with pytest.raises(ValueError):
        model.save(path)
    assert path.read_bytes() == previous


def test_model_io_errors(model, tmp_path):
    """Separate filesystem errors from truncated payloads and invalid signatures."""
    missing = tmp_path / "absent" / "model.cpgeo"
    with pytest.raises(OSError):
        CPGEO.load(missing)
    with pytest.raises(OSError):
        model.save(missing)
    stream = BytesIO()
    model.save(stream)
    path = tmp_path / "truncated.cpgeo"
    path.write_bytes(stream.getvalue()[:-1])
    with pytest.raises(ValueError):
        CPGEO.load(path)
    malformed = BytesIO(b"?" + stream.getvalue()[1:])
    with pytest.raises(ValueError):
        CPGEO.load(malformed)
    assert not malformed.closed


def test_affine_symmetry_archive(model, tmp_path):
    """Keep the generator and orbit matrices in identical affine layout through .cpgeo."""
    generators = numpy.stack((mirror(1), rotation(4)))
    result = model.symmetry(generators, seed_size=0.35, apply=True)
    path = tmp_path / "affine.cpgeo"
    model.save(path)
    with CPGEO.load(path) as restored:
        state = restored.snapshot()
        numpy.testing.assert_array_equal(state.generators, generators)
        numpy.testing.assert_array_equal(state.transforms, result.transforms)
        assert state.transforms.shape == (8, 3, 4)
        numpy.testing.assert_array_equal(state.correspondence, result.relations)
        assert state.symmetry_spacing == 0.35


def test_reject_homogeneous_symmetry_matrices(model):
    """Reject four-row matrices before handing buffers to the affine ABI."""
    with pytest.raises(ValueError, match="generators"):
        model.symmetry([numpy.eye(4)])
    with pytest.raises(ValueError, match="transforms"):
        CPGEO(
            model.control_points,
            model.triangles,
            12,
            restored_map=(numpy.empty((0, 3), dtype=int), [numpy.eye(4)]),
        )


def test_reject_npz_model(model):
    """A NumPy archive with all former checkpoint fields is a different format."""
    state = model.snapshot()
    stream = BytesIO()
    numpy.savez_compressed(
        stream,
        control_points=state.control_points,
        cp_faces=state.triangles,
        reference_nodes=state.reference_nodes,
        knot_influence_num=state.influence_count,
        fixed_control_indices=[0, 1],
    )
    stream.seek(0)
    with pytest.raises(ValueError):
        CPGEO.load(stream)


def test_sampling_reconstruction_and_preview(model):
    reference_points, faces = model.sample_reference_mesh(0.35, 1, fixed_count=2)
    points, triangles = model.sample_mesh(0.35, 1, fixed_count=2)
    numpy.testing.assert_equal(reference_points[:2], model.reference_nodes[:2])
    numpy.testing.assert_equal(faces, triangles)
    numpy.testing.assert_allclose(points, model.evaluate_reference(reference_points))
    old = model.control_points
    with pytest.raises(ValueError):
        CPGEO(old, model.triangles, 12, fixed_control_indices=[2, 2])
    with CPGEO(old, model.triangles, 12, fixed_control_indices=[3, 0]) as constrained:
        moved = old.copy()
        moved[[0, 1]] += 0.001
        with pytest.raises(ValueError):
            constrained.set_control_points(moved)
        numpy.testing.assert_array_equal(constrained.control_points, old)
        constrained.set_control_points(moved, force=True)
        constrained.reconstruct(0.35, 1)
        numpy.testing.assert_equal(
            constrained.control_points[constrained.fixed_control_indices], moved[[3, 0]]
        )
    model.reconstruct(0.35, 1)
    preview = model.symmetry([mirror(1, 0.03)], seed_size=0.35)
    applied = model.symmetry([mirror(1, 0.03)], seed_size=0.35, apply=True)
    numpy.testing.assert_array_equal(model.correspondence, applied[2])
    for expected, actual in zip(preview, applied):
        numpy.testing.assert_equal(expected, actual)


def test_prefit_flips_parameterize_the_selected_topology(model, tmp_path):
    points = model.control_points * [3.0, 1.0, 1.0]
    with CPGEO(
        points, model.triangles, 12, fixed_control_indices=numpy.arange(len(points))
    ) as surface:
        before = surface.snapshot()
        queries = [[0.2, 0.5], [0.7, -0.3]]
        surface.reconstruct(0.35, 0, matching_alpha=None)
        after = surface.snapshot()
        assert not numpy.array_equal(
            numpy.sort(after.triangles, axis=1), numpy.sort(before.triangles, axis=1)
        )
        numpy.testing.assert_array_equal(after.control_points, points)
        with CPGEO(points, after.triangles, 12) as rebuilt:
            numpy.testing.assert_allclose(
                after.reference_nodes, rebuilt.reference_nodes, rtol=0, atol=1e-12
            )
        expected = surface.evaluate_uv(queries, 2)
        path = tmp_path / "flipped.cpgeo"
        surface.save(path)
        with CPGEO.load(path) as restored:
            numpy.testing.assert_array_equal(restored.triangles, after.triangles)
            for actual, wanted in zip(restored.evaluate_uv(queries, 2), expected):
                numpy.testing.assert_array_equal(actual, wanted)


@pytest.mark.parametrize("fixed_indices", [[], [17, 2, 8]])
def test_ordinary_fit_uses_weights_from_the_selected_topology(model, fixed_indices):
    """Check the free columns and fixed query targets against a dense least-squares solution."""
    alpha = 0.1
    options = {"fixed_control_indices": fixed_indices}
    with (
        CPGEO(model.control_points, model.triangles, 12, **options) as raw,
        CPGEO(model.control_points, model.triangles, 12, **options) as fitted,
    ):
        fixed_samples = (
            raw.evaluate_reference(raw.reference_nodes[fixed_indices])
            if fixed_indices
            else []
        )
        raw.reconstruct(0.35, 1, matching_alpha=None)
        fitted.reconstruct(0.35, 1, matching_alpha=alpha)
        numpy.testing.assert_array_equal(fitted.triangles, raw.triangles)
        numpy.testing.assert_allclose(
            fitted.reference_nodes, raw.reference_nodes, rtol=0, atol=1e-12
        )
        weights = raw.basis_reference(raw.reference_nodes)
        initial = raw.control_points
        basis = numpy.zeros((len(initial), len(initial)))
        rows = numpy.repeat(
            numpy.arange(len(initial)),
            numpy.diff(weights.query_point_offsets).astype(int),
        )
        basis[rows, weights.control_indices] = weights.value
        target = initial.copy()
        fixed_count = len(fixed_indices)
        if fixed_count:
            target[:fixed_count] = fixed_samples
        free_basis = basis[:, fixed_count:]
        expected_delta = numpy.linalg.solve(
            free_basis.T @ free_basis + alpha * numpy.eye(free_basis.shape[1]),
            free_basis.T @ (target - basis @ initial),
        )
        numpy.testing.assert_array_equal(
            fitted.control_points[:fixed_count], initial[:fixed_count]
        )
        numpy.testing.assert_allclose(
            fitted.control_points[fixed_count:],
            initial[fixed_count:] + expected_delta,
            rtol=0,
            atol=1e-9,
        )


@pytest.mark.parametrize("normal_target", [180.0, 15.0])
def test_rotated_orbit_fit_satisfies_reduced_normal_equations(model, normal_target):
    """Verify the full coupled least-squares solution even with a tight seam angle target."""
    from cpgeo import symmetry_rotation

    center = numpy.array([2.0, -3.0, 1.5])
    generator = symmetry_rotation([1.0, 2.0, 3.0], 3, point=center)
    alpha = 0.1
    with CPGEO(
        model.control_points + center,
        model.triangles,
        12,
        generators=[generator],
        seed_size=0.35,
        max_normal_angle_degrees=normal_target,
    ) as fitted:
        archive = BytesIO()
        fitted.save(archive)
        archive.seek(0)
        with CPGEO.load(archive) as raw:
            raw.reconstruct(0.3, 1, matching_alpha=None)
            fitted.reconstruct(0.3, 1, matching_alpha=alpha)
            state = raw.snapshot()
            primary, images, actions = state.correspondence.T
            query_vertices = primary[actions == 0]
            roots = numpy.empty_like(images)
            image_actions = numpy.empty_like(actions)
            roots[images], image_actions[images] = primary, actions
            seam = state.triangles[
                numpy.ptp(image_actions[state.triangles], axis=1) > 0
            ]
            free = numpy.setdiff1d(query_vertices, roots[seam])
            queries = state.reference_nodes[query_vertices]
            basis = raw.basis_reference(queries)
            residual = (
                fitted.evaluate_reference(queries)
                - state.control_points[query_vertices]
            )
            query_rows = numpy.repeat(
                numpy.arange(len(queries)),
                numpy.diff(basis.query_point_offsets).astype(int),
            )
            image_gradient = numpy.zeros_like(state.control_points)
            numpy.add.at(
                image_gradient,
                basis.control_indices,
                basis.value[:, None] * residual[query_rows],
            )
            primary_gradient = numpy.zeros_like(image_gradient)
            rotations = state.transforms[actions, :, :3]
            numpy.add.at(
                primary_gradient,
                primary,
                numpy.einsum("nij,ni->nj", rotations, image_gradient[images]),
            )
            delta = fitted.control_points[free] - state.control_points[free]
            assert numpy.max(numpy.abs(delta)) > 1e-4
            numpy.testing.assert_allclose(
                primary_gradient[free] + alpha * delta, 0.0, rtol=0, atol=1e-9
            )


def test_symmetric_reconstruction_stitches_the_ordinary_sample(model):
    """Without fixed controls the stitching stage consumes the ordinary surface sample."""
    generators = [mirror(1)]
    with CPGEO(
        model.control_points, model.triangles, 12, generators=generators, seed_size=0.35
    ) as surface:
        vertices, triangles = surface.sample_mesh(0.35, 2)
        with CPGEO(vertices, triangles, 12) as sampled:
            expected = sampled.symmetry(generators, seed_size=0.35)

        surface.reconstruct(0.35, 2, matching_alpha=None)
        numpy.testing.assert_array_equal(surface.correspondence, expected.relations)
        numpy.testing.assert_array_equal(
            surface.control_points, expected.control_points
        )


def test_reconstruction_springs_use_prescribed_positions(model):
    """Independent sampling uses the surface map. Reconstruction relaxes toward the physical pins."""
    fixed_count = 4
    with CPGEO(
        model.control_points,
        model.triangles,
        12,
        fixed_control_indices=range(fixed_count),
    ) as surface:
        prescribed = surface.control_points[:fixed_count]
        # Ordinary sampling of the same mesh is independent of the model's fixed labels.
        for expected, actual in zip(
            model.sample_mesh(0.35, 1), surface.sample_mesh(0.35, 1)
        ):
            numpy.testing.assert_array_equal(actual, expected)

        reference, _ = surface.sample_reference_mesh(0.35, 1, fixed_count=fixed_count)
        sampled, _ = surface.sample_mesh(0.35, 1, fixed_count=fixed_count)
        numpy.testing.assert_allclose(
            sampled, surface.evaluate_reference(reference), rtol=0, atol=1e-12
        )
        assert numpy.max(numpy.abs(sampled[:fixed_count] - prescribed)) > 0.01

        # Use the reconstruction geometry for the density-adjusted spring graph.
        # Its fixed coordinates can select different edge flips from ordinary sampling.
        with CPGEO(
            model.control_points,
            model.triangles,
            12,
            fixed_control_indices=range(fixed_count),
            reference_nodes=surface.reference_nodes,
        ) as unrelaxed:
            unrelaxed.reconstruct(0.35, 0, matching_alpha=None)
            baseline = unrelaxed.control_points
            seed_faces = unrelaxed.triangles
        edges = numpy.unique(
            numpy.sort(seed_faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
        )

        def spring_energy(points):
            edge_vectors = points[edges[:, 0]] - points[edges[:, 1]]
            return numpy.square(numpy.square(edge_vectors).sum(axis=1)).sum()

        surface.reconstruct(0.35, 1, matching_alpha=None)
        reconstructed = surface.control_points
        numpy.testing.assert_array_equal(reconstructed[:fixed_count], prescribed)
        assert reconstructed.shape == baseline.shape
        assert spring_energy(reconstructed) < spring_energy(baseline) - 1e-4


def test_failed_symmetry_cut_preserves_surface(model):
    """A cut that excludes a fixed orbit must fail atomically."""
    points = model.control_points
    spacing = 0.35
    with CPGEO(
        points,
        model.triangles,
        4,
        generators=[mirror(1)],
        seed_size=spacing,
        fixed_control_indices=[numpy.argmax(points[:, 1])],
    ) as surface:
        original = surface.control_points
        assert len(surface.fixed_control_indices) == 2
        # Compress along the mirror normal so the fixed orbit lies inside the cut tolerance.
        surface.set_control_points(original * [1.0, 1e-12, 1.0], force=True)
        before = surface.snapshot()
        with pytest.raises(ValueError, match="numerical failure"):
            surface.reconstruct(spacing, 0, matching_alpha=None)
        after = surface.snapshot()
        for field in (
            "control_points",
            "triangles",
            "reference_nodes",
            "correspondence",
            "fixed_control_indices",
        ):
            numpy.testing.assert_array_equal(
                getattr(after, field), getattr(before, field)
            )
        surface.set_control_points(original, force=True)
        surface.reconstruct(spacing, 0, matching_alpha=None)


def test_reconstruction_optimizes_only_free_primary_orbits(model, tmp_path):
    mirror_y = mirror(1)
    points = model.control_points
    fixed = [numpy.argmax(points[:, 1])]
    with CPGEO(
        points,
        model.triangles,
        12,
        fixed_control_indices=fixed,
        generators=[mirror_y],
        seed_size=0.35,
    ) as surface:
        anchors = surface.control_points[surface.fixed_control_indices]
        path = tmp_path / "symmetric.cpgeo"
        surface.save(path)
        with CPGEO.load(path) as raw:
            numpy.testing.assert_array_equal(raw.correspondence, surface.correspondence)
            raw.reconstruct(0.35, 2, matching_alpha=None)
            surface.reconstruct(0.35, 2)
            state = surface.snapshot()
            numpy.testing.assert_array_equal(state.correspondence, raw.correspondence)
            numpy.testing.assert_array_equal(state.triangles, raw.triangles)
            numpy.testing.assert_array_equal(state.reference_nodes, raw.reference_nodes)
            primary, image, action = state.correspondence.T
            actions = numpy.empty(len(image), dtype=int)
            actions[image] = action
            seam = state.triangles[numpy.ptp(actions[state.triangles], axis=1) > 0]
            numpy.testing.assert_array_equal(
                state.control_points[seam], raw.control_points[seam]
            )
            assert (
                numpy.max(numpy.abs(state.control_points - raw.control_points)) > 1e-6
            )
        numpy.testing.assert_array_equal(
            state.control_points[state.fixed_control_indices], anchors
        )
        changes = state.control_points.copy()
        changes[state.fixed_control_indices[0], 2] += 0.01
        with pytest.raises(ValueError):
            surface.set_control_points(changes)
        numpy.testing.assert_array_equal(surface.control_points, state.control_points)
        surface.set_control_points(changes, force=True)
        moved = surface.control_points
        numpy.testing.assert_array_equal(
            moved[image[action == 1]], moved[primary[action == 1]] * [1, -1, 1]
        )
        surface.save(path)
        with CPGEO.load(path) as restored:
            numpy.testing.assert_array_equal(restored.control_points, moved)
            numpy.testing.assert_array_equal(
                restored.fixed_control_indices, state.fixed_control_indices
            )
            restored.reconstruct(0.35, 1)
            numpy.testing.assert_array_equal(
                restored.control_points[restored.fixed_control_indices],
                moved[surface.fixed_control_indices],
            )


@pytest.mark.parametrize("max_spans", [64, 4], ids=["adaptive", "strip-split"])
def test_patches(model, max_spans):
    """Check independent positions after knot refinement and after splitting whole strips."""
    fit = model.fit_spline_patches(0.015, target_nodes=12, max_spans=max_spans)
    assert 0 <= fit.rms_error <= fit.max_error <= 0.015
    covered_node_count = sum(
        node_count for face_index, bounds, node_count in fit.domains
    )
    assert covered_node_count == len(model.reference_nodes)
    random_generator = numpy.random.default_rng(382)
    for patch_domain, (u_breaks, v_breaks), poles in zip(
        fit.domains, fit.breaks, fit.poles
    ):
        assert max(len(u_breaks), len(v_breaks)) - 1 <= max_spans
        face, bounds = patch_domain[:2]
        local = random_generator.uniform(size=(96, 2))
        root = bounds[:, 0] + local * numpy.diff(bounds).ravel()
        cube_points = numpy.empty((len(local), 3))
        axis = face // 2
        axes = [(axis + 1) % 3, (axis + 2) % 3]
        cube_points[:, axis] = 1 if face % 2 == 0 else -1
        cube_points[:, axes[:: (-1 if face % 2 else 1)]] = 2 * root - 1
        target = model.evaluate_reference(
            cube_points / numpy.linalg.norm(cube_points, axis=1)[:, None]
        )
        basis = [
            BSpline.design_matrix(
                local[:, parameter_axis], numpy.pad(axis_breaks, 3, mode="edge"), 3
            ).toarray()
            for parameter_axis, axis_breaks in enumerate((u_breaks, v_breaks))
        ]
        actual = numpy.einsum("ki,kj,ijd->kd", *basis, poles)
        assert numpy.linalg.norm(actual - target, axis=1).max() <= 0.015
    with pytest.raises(ValueError):
        fit.poles[0][0, 0] = numpy.nan
    fit.close()


def test_step_export(model, tmp_path):
    """Keep the fitted grids native and preserve the destination after failed writes."""
    from cpgeo import _native

    fit = model.fit_spline_patches(0.015, target_nodes=12)
    path = tmp_path / "曲面.stp"
    try:
        fit.write_step(path)
    except NotImplementedError as error:
        assert _native._gmsh_runtime() is None
        assert "GMSH_ROOT" in str(error) and not path.exists()
        with pytest.raises(NotImplementedError, match="GMSH_ROOT"):
            model.export_step(path)
        assert not path.exists()
        assert len(fit.poles) > 0
        fit.close()
        return
    assert "poles" not in vars(fit) and "breaks" not in vars(fit)
    content = path.read_bytes()
    assert content.count(b"MANIFOLD_SOLID_BREP") == 1
    assert content.count(b"ADVANCED_FACE(") == fit._handle.contents.m_patch_count
    assert b"GEOMETRIC_SET(" not in content
    assert b"SI_UNIT(.MILLI.,.METRE.)" in content
    with pytest.raises(OSError):
        fit.write_step(tmp_path / "absent" / "model.stp")
    fit.close()
    with pytest.raises(ValueError):
        fit.write_step(path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == content

    # Compare the geometry independently of the STEP timestamp and product ID.
    model.export_step(path, 0.015, target_nodes=12)
    direct = path.read_bytes()
    assert direct.count(b"MANIFOLD_SOLID_BREP") == 1
    assert direct.count(b"ADVANCED_FACE(") == content.count(b"ADVANCED_FACE(")
    coordinates = rb"CARTESIAN_POINT\([^;]+;"
    assert sorted(re.findall(coordinates, direct)) == sorted(
        re.findall(coordinates, content)
    )
    with pytest.raises(ValueError):
        model.export_step(path, tolerance=1e-12, max_spans=1)
    with pytest.raises(OSError):
        model.export_step(tmp_path / "absent" / "model.stp", 0.015, target_nodes=12)
    assert path.read_bytes() == direct


@pytest.mark.parametrize("visible_only", [0, 1])
def test_step_preserves_gmsh_session(model, tmp_path, visible_only):
    """Restore the caller's model and export options after success and failure."""
    gmsh = pytest.importorskip("gmsh", minversion="4.15")
    initialized = gmsh.isInitialized()
    if not initialized:
        model.export_step(tmp_path / "standalone.step", 0.015, target_nodes=12)
        assert not gmsh.isInitialized()
        gmsh.initialize(readConfigFiles=False, interruptible=False)
    previous_model = gmsh.model.getCurrent()
    previous_unit = gmsh.option.getString("Geometry.OCCTargetUnit")
    previous_visibility = gmsh.option.getNumber("Geometry.OCCExportOnlyVisible")
    try:
        gmsh.model.add("caller")
        box = gmsh.model.occ.addBox(0, 0, 0, 1, 2, 3)
        gmsh.model.occ.synchronize()
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        gmsh.option.setNumber("Geometry.OCCExportOnlyVisible", visible_only)
        names = gmsh.model.list()
        tolerance = gmsh.option.getNumber("Geometry.Tolerance")
        terminal = gmsh.option.getNumber("General.Terminal")
        with model.fit_spline_patches(0.015, target_nodes=12) as fit:
            fit.write_step(tmp_path / "model.step")
            assert (
                gmsh.option.getNumber("Geometry.OCCExportOnlyVisible") == visible_only
            )
            # A directory at the destination forces the final rename to fail.
            directory = tmp_path / "directory.step"
            directory.mkdir()
            with pytest.raises(OSError):
                fit.write_step(directory)
        assert directory.is_dir()
        assert not list(tmp_path.glob(".cpgeo-step-*"))
        assert gmsh.isInitialized()
        assert gmsh.model.list() == names
        assert gmsh.model.getCurrent() == "caller"
        assert gmsh.model.getEntities(3) == [(3, box)]
        assert gmsh.option.getString("Geometry.OCCTargetUnit") == "M"
        assert gmsh.option.getNumber("Geometry.OCCExportOnlyVisible") == visible_only
        assert gmsh.option.getNumber("Geometry.Tolerance") == tolerance
        assert gmsh.option.getNumber("General.Terminal") == terminal
    finally:
        if initialized:
            gmsh.model.setCurrent("caller")
            gmsh.model.remove()
            gmsh.model.setCurrent(previous_model)
            gmsh.option.setString("Geometry.OCCTargetUnit", previous_unit)
            gmsh.option.setNumber("Geometry.OCCExportOnlyVisible", previous_visibility)
        elif gmsh.isInitialized():
            gmsh.finalize()


def test_step_solid_round_trip(model, tmp_path):
    """Read the native STEP file with an independent STEP reader."""
    pytest.importorskip("gmsh", minversion="4.15")
    pytest.importorskip("OCP")
    from OCP.BRep import BRep_Tool
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    fit = model.fit_spline_patches(0.015, target_nodes=12)
    path = tmp_path / "surface.stp"
    fit.write_step(path)
    reader = STEPControl_Reader()
    assert reader.ReadFile(str(path)) == IFSelect_RetDone
    assert reader.TransferRoots() == 1
    solid = reader.OneShape()
    assert solid.ShapeType() == TopAbs_SOLID
    shells = TopExp_Explorer(solid, TopAbs_SHELL)
    assert shells.More() and BRep_Tool.IsClosed_s(shells.Current())
    shells.Next()
    assert not shells.More()
    faces = TopExp_Explorer(solid, TopAbs_FACE)
    face_count = 0
    while faces.More():
        face_count += 1
        faces.Next()
    assert face_count == len(fit.poles)


def test_step_exports_self_intersecting_shell(tmp_path):
    """Export a closed bow-tie shell and reject the same geometry with one face missing."""
    import ctypes

    pytest.importorskip("gmsh", minversion="4.15")
    from cpgeo import _bindings as abi
    from cpgeo import _native

    base = numpy.array([[-1, -1, 0], [2, 1, 0], [-1, 1, 0], [1, -1, 0]])
    vertices = numpy.vstack((base, base + [0, 0, 1]))
    faces = [(3, 2, 1, 0), (4, 5, 6, 7)]
    for start in range(4):
        end = (start + 1) % 4
        faces.append((start, end, end + 4, start + 4))

    poles = []
    for first, second, third, fourth in faces:
        left = numpy.linspace(vertices[first], vertices[fourth], 4)
        right = numpy.linspace(vertices[second], vertices[third], 4)
        poles.append(numpy.linspace(left, right, 4))
    knots = (ctypes.c_double * 2)(0.0, 1.0)
    patches = (abi.cpgeo_spline_patch * len(faces))()
    for index, grid in enumerate(poles):
        patches[index] = abi.cpgeo_spline_patch(
            2, knots, 2, knots, _native.array_data_pointer(grid)
        )
    fit = abi.cpgeo_spline_fit(len(faces), patches)
    path = tmp_path / "crossing.stp"
    _native.spline_fit_write_step(ctypes.pointer(fit), path)
    content = path.read_bytes()
    assert b"MANIFOLD_SOLID_BREP" in content
    fit.m_patch_count -= 1
    with pytest.raises(ValueError):
        _native.spline_fit_write_step(ctypes.pointer(fit), path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == content


def test_cluster_connectivity_and_winding():
    # A set of nearly coincident controls inside an otherwise well-spaced mesh.
    random_generator = numpy.random.default_rng(334)
    clustered_points = [0.2, -0.6, -0.77] + 1e-9 * random_generator.normal(size=(60, 3))
    points = numpy.vstack((clustered_points, random_generator.normal(size=(80, 3))))
    points /= numpy.linalg.norm(points, axis=1)[:, None]
    faces = triangulate_reference(points)
    assert len(faces) == 2 * len(points) - 4
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    assert numpy.all(
        numpy.unique(numpy.sort(edges, axis=1), axis=0, return_counts=True)[1] == 2
    )
    first_vertices, second_vertices, third_vertices = points[faces].transpose(1, 0, 2)
    face_normals = numpy.cross(
        second_vertices - first_vertices, third_vertices - first_vertices
    )
    assert numpy.all(numpy.einsum("ij,ij->i", first_vertices, face_normals) > 0)


def mirror(axis, offset=0.0):
    matrix = numpy.eye(3, 4)
    matrix[axis, axis] = -1.0
    matrix[axis, 3] = 2 * offset
    return matrix


def rotation(order):
    angle = 2 * numpy.pi / order
    matrix = numpy.eye(3, 4)
    matrix[:2, :2] = [
        [numpy.cos(angle), -numpy.sin(angle)],
        [numpy.sin(angle), numpy.cos(angle)],
    ]
    return matrix


@pytest.mark.parametrize("axis,positive", [(0, True), (1, False), (2, True)])
def test_mirror_copies_primary_controls_and_stitches_the_cut(model, axis, positive):
    from scipy.spatial import cKDTree

    points, faces = model.control_points, model.triangles
    direction = numpy.eye(3)[axis] * (1 if positive else -1)
    matrix = mirror(axis, 0.03)
    result = model.symmetry(
        [matrix], primary_direction=direction, seed_size=0.35, apply=True
    )
    check_orbits(result, 2)
    distance = (points[:, axis] - 0.03) * direction[axis]
    tree = cKDTree(result.control_points)
    primary_faces = faces[(distance[faces] > 0.18 * 0.35).all(axis=1)]
    assert len(primary_faces)
    for transform in result.transforms:
        delta, _ = tree.query(points @ transform[:, :3].T + transform[:, 3])
        assert numpy.max(delta[primary_faces]) < 1e-10
    # Original and edge-interpolated primaries stay on the requested side.
    primary = result.relations[::2, 0]
    assert ((result.control_points[primary, axis] - 0.03) * direction[axis] > 0).all()
    check_primary_sources(points, faces, result.control_points[primary], 1e-10)


@pytest.mark.parametrize(
    "generators,order",
    [
        ([rotation(4)], 4),
        ([mirror(1), rotation(4)], 8),
        ([mirror(1), mirror(2), rotation(3)], 12),
        ([mirror(0), mirror(0)], 2),
        ([rotation(2), numpy.eye(3, 4) * [1.0, -1.0, -1.0, 1.0]], 4),
    ],
)
def test_combined_symmetry_preview_commit_and_snapshot(model, generators, order):
    original = model.snapshot()
    preview = model.symmetry(generators, seed_size=0.35)
    numpy.testing.assert_array_equal(model.control_points, original.control_points)
    check_orbits(preview, order)

    primary = preview.relations[::order, 0]
    source_indices = check_primary_sources(
        original.control_points,
        original.triangles,
        preview.control_points[primary],
        1e-10,
    )
    retained = source_indices >= 0
    images = preview.relations.reshape(-1, order, 3)[:, :, 1]
    for action, transform in enumerate(preview.transforms):
        expected = (
            original.control_points[source_indices[retained]] @ transform[:, :3].T
            + transform[:, 3]
        )
        numpy.testing.assert_allclose(
            preview.control_points[images[retained, action]], expected, atol=1e-10
        )

    committed = model.symmetry(generators, seed_size=0.35, apply=True)
    for actual, expected in zip(committed, preview):
        numpy.testing.assert_allclose(actual, expected, atol=1e-12)
    state = model.snapshot()
    numpy.testing.assert_equal(state.correspondence, preview.relations)
    numpy.testing.assert_equal(state.transforms, preview.transforms)


@pytest.mark.parametrize(
    "generator,orbit", [(mirror(0), [0, 3]), (rotation(4), [0, 1, 3, 4])]
)
def test_fixed_prefix_excludes_seam_controls(generator, orbit):
    """Remove prescribed seam and axis sites, preserving all interior fixed orbits."""
    cube = numpy.array(
        [
            [first, second, third]
            for first in (-1, 1)
            for second in (-1, 1)
            for third in (-1, 1)
        ]
    ) / numpy.sqrt(3.0)
    vertices = numpy.vstack((numpy.eye(3), -numpy.eye(3), cube))
    with CPGEO(vertices, triangulate_reference(vertices), influence_count=4) as surface:
        primary_only = surface.symmetry([generator], fixed_control_indices=[0])
        check_orbits(primary_only, len(orbit))
        assert set(
            map(
                tuple,
                numpy.round(
                    primary_only.control_points[: primary_only.fixed_count], 12
                ),
            )
        ) == set(map(tuple, vertices[orbit]))
        # Labels on the axis or discarded side cannot change the output orbits.
        full = surface.symmetry(
            [generator], fixed_control_indices=[2, *orbit], apply=True
        )
        for actual, expected in zip(full, primary_only):
            numpy.testing.assert_array_equal(actual, expected)
    with CPGEO(vertices, triangulate_reference(vertices), influence_count=4) as surface:
        assert surface.symmetry([generator], fixed_control_indices=[3]).fixed_count == 0


def test_rotation_cut_removes_both_seam_rays_but_keeps_their_extensions():
    """A threefold sector has half-plane boundaries, including their common rotation axis."""
    ring = numpy.pi * numpy.arange(12) / 6
    belt = numpy.stack(
        [numpy.cos(ring), numpy.sin(ring), numpy.zeros_like(ring)], axis=1
    )
    vertices = numpy.vstack(
        [
            belt,
            (belt + [0.0, 0.0, 1.0]) / numpy.sqrt(2.0),
            (belt - [0.0, 0.0, 1.0]) / numpy.sqrt(2.0),
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    shift = numpy.array([2.0, -3.0, 0.4])
    generator = rotation(3)
    generator[:, 3] = shift - generator[:, :3] @ shift
    with CPGEO(
        vertices + shift, triangulate_reference(vertices), influence_count=4
    ) as surface:
        result = surface.symmetry(
            [generator],
            primary_direction=[1.0, 0.0, 0.1],
            seed_size=0.4,
            fixed_control_indices=numpy.arange(len(vertices)),
            apply=True,
        )
    check_orbits(result, 3)
    points = result.control_points - shift
    radius = numpy.linalg.norm(points[:, :2], axis=1)
    angles = numpy.arctan2(points[:, 1], points[:, 0])
    assert radius.min() > 1e-8
    assert (numpy.cos(3 * angles) > -1.0 + 1e-8).all()
    assert (numpy.cos(3 * angles) > 1.0 - 1e-8).any()
    assert result.fixed_count == len(points)


def test_seam_removal_with_insufficient_vertices_is_atomic():
    vertices = numpy.vstack((numpy.eye(3), -numpy.eye(3)))
    with CPGEO(vertices, triangulate_reference(vertices), influence_count=4) as surface:
        with pytest.raises(ValueError):
            surface.symmetry([mirror(0)], apply=True)
        numpy.testing.assert_array_equal(surface.control_points, vertices)


def test_translated_axis_and_mirror(model):
    center = numpy.array([1.3, -0.7, 0.5])
    frame = numpy.roll(numpy.eye(3), 1, axis=0)
    generators = []
    for local in (mirror(2), rotation(4)):
        linear = frame @ local[:, :3] @ frame.T
        generators.append(numpy.column_stack((linear, center - linear @ center)))
    with CPGEO(
        model.control_points @ frame.T + center, model.triangles, influence_count=12
    ) as surface:
        result = surface.symmetry(generators, seed_size=0.35)
        check_orbits(result, 8)


def test_invalid_symmetry_preserves_surface(model):
    original = model.snapshot()
    invalid = numpy.eye(3, 4)
    invalid[2, 2] = 0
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
    points = numpy.array([[0.01, 0, 0], [0.01, 1, 0], [0.01, 0, 1], [-1, 0, 0]])
    faces = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]]
    with CPGEO(points, faces, influence_count=3) as surface:
        before = surface.snapshot()
        preview = surface.symmetry(
            [mirror(0)], min_triangle_angle_degrees=0.0, max_normal_angle_degrees=90.0
        )
        numpy.testing.assert_array_equal(surface.control_points, before.control_points)
        numpy.testing.assert_array_equal(surface.triangles, before.triangles)
        result = surface.symmetry(
            [mirror(0)],
            apply=True,
            min_triangle_angle_degrees=0.0,
            max_normal_angle_degrees=90.0,
        )
        numpy.testing.assert_array_equal(result.control_points, preview.control_points)
        numpy.testing.assert_array_equal(result.triangles, preview.triangles)
    check_orbits(result, 2)
    vertices, triangles = result.control_points, result.triangles
    normals = numpy.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
        vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
    )
    normals /= numpy.linalg.norm(normals, axis=1)[:, None]
    edges = numpy.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    pairs = numpy.repeat(numpy.arange(len(triangles)), 3)[
        numpy.lexsort(edges.T)
    ].reshape(-1, 2)
    assert (normals[pairs[:, 0]] * normals[pairs[:, 1]]).sum(axis=1).min() < 0.0


def test_combined_cylinder_preserves_primary_controls_and_seam_spacing():
    """Guard against retaining the narrow rings produced by triangle/plane intersections."""
    from scipy.spatial import cKDTree

    segments, layers = 49, 17
    azimuth = 0.017 + numpy.arange(segments) * (2 * numpy.pi / segments)
    heights = numpy.linspace(-4.0, 4.0, layers)
    rings = [
        numpy.column_stack(
            (
                3 * numpy.cos(azimuth),
                3 * numpy.sin(azimuth),
                numpy.full(segments, height),
            )
        )
        for height in heights
    ]
    points = numpy.vstack([*rings, [0, 0, -4.0], [0, 0, 4.0]])
    faces = []
    for layer in range(layers - 1):
        for column in range(segments):
            start = layer * segments + column
            end = layer * segments + (column + 1) % segments
            faces.extend(
                (
                    (start, end, end + segments),
                    (start, end + segments, start + segments),
                )
            )
    for column in range(segments):
        following = (column + 1) % segments
        top = (layers - 1) * segments
        faces.extend(
            (
                (len(points) - 2, following, column),
                (len(points) - 1, top + column, top + following),
            )
        )
    with CPGEO(points, faces, influence_count=12) as surface:
        result = surface.symmetry([mirror(1), mirror(2), rotation(6)], seed_size=0.5)
    check_orbits(result, 24)
    positions = result.control_points
    assert numpy.abs(positions[:, 2]).min() > 1e-8
    assert numpy.linalg.norm(positions[:, :2], axis=1).min() > 1e-8
    angles = numpy.arctan2(positions[:, 1], positions[:, 0])
    assert numpy.abs(numpy.sin(6 * angles)).min() > 1e-8
    # The positive chamber lies between azimuths 0 and 30 degrees and above the mid-plane.
    clearance = numpy.minimum.reduce(
        [
            points[:, 1],
            0.5 * points[:, 0] - numpy.sqrt(0.75) * points[:, 1],
            points[:, 2],
        ]
    )
    faces = numpy.asarray(faces)
    interior = faces[(clearance[faces] > 0.09).all(axis=1)]
    assert len(interior) > 10
    tree = cKDTree(result.control_points)
    for matrix in result.transforms:
        errors, _ = tree.query(points @ matrix[:, :3].T + matrix[:, 3])
        assert errors[interior].max() < 1e-9
    primary = result.relations[::24, 0]
    check_primary_sources(points, faces, result.control_points[primary])
    vertices = result.control_points[result.triangles]
    wall = vertices[numpy.ptp(vertices[:, :, 2], axis=1) > 0.1]
    short, middle, long = numpy.sort(
        numpy.linalg.norm(wall - numpy.roll(wall, 1, axis=1), axis=2), axis=1
    ).T
    minimum_angle = numpy.degrees(
        numpy.arccos(
            numpy.clip((middle**2 + long**2 - short**2) / (2 * middle * long), -1, 1)
        )
    )
    assert numpy.percentile(minimum_angle, 5) > 15.0


def test_symmetry_generator_geometry_and_composition(model):
    """Check axis signs, offset planes, shifted oblique axes and use in a combined constraint."""
    from cpgeo import symmetry_mirror, symmetry_rotation

    for plane, axis in (("yz", 0), ("xz", 1), ("xy", 2)):
        matrix = symmetry_mirror(plane, offset=2.0)
        numpy.testing.assert_array_equal(matrix, mirror(axis, 2.0))
    numpy.testing.assert_allclose(
        symmetry_mirror([2.0, 2.0, 0.0], 0.5), symmetry_mirror([1.0, 1.0, 0.0], 0.5)
    )
    reflection = symmetry_mirror([2.0, 2.0, 0.0], 0.5)
    on_plane = numpy.array([0.5 / numpy.sqrt(2.0), 0.5 / numpy.sqrt(2.0), 3.0])
    numpy.testing.assert_allclose(
        reflection[:, :3] @ on_plane + reflection[:, 3], on_plane
    )
    numpy.testing.assert_allclose(numpy.linalg.det(reflection[:, :3]), -1.0)
    axis_point = numpy.array([1.2, -0.7, 0.5])
    direction = numpy.array([1.0, 2.0, 3.0])
    rotation_matrix = symmetry_rotation(direction, 5, point=axis_point)
    for point in (axis_point, axis_point + direction):
        numpy.testing.assert_allclose(
            rotation_matrix[:, :3] @ point + rotation_matrix[:, 3], point
        )
    numpy.testing.assert_allclose(
        numpy.linalg.det(rotation_matrix[:, :3]), 1.0, atol=1e-14
    )
    for transform, order in ((reflection, 2), (rotation_matrix, 5)):
        points = numpy.vstack((numpy.zeros(3), numpy.eye(3)))
        images = points
        for _ in range(order):
            images = images @ transform[:, :3].T + transform[:, 3]
        numpy.testing.assert_allclose(images, points, atol=1e-14)
    for axis_index, axis_name in enumerate(("x", "y", "z")):
        generator = symmetry_rotation(axis_name, 4)
        start = numpy.eye(3)[(axis_index + 1) % 3]
        expected = numpy.eye(3)[(axis_index + 2) % 3]
        numpy.testing.assert_allclose(generator[:, :3] @ start, expected, atol=1e-15)
    numpy.testing.assert_allclose(symmetry_rotation("z", 4), rotation(4))
    result = model.symmetry(
        [symmetry_mirror("xz"), symmetry_rotation("z", 4)], seed_size=0.35
    )
    check_orbits(result, 8)


@pytest.mark.parametrize(
    "function,options",
    [
        ("mirror", {"plane": [0.0, 0.0, 0.0]}),
        ("mirror", {"plane": [1.0, numpy.nan, 0.0]}),
        ("mirror", {"offset": numpy.inf}),
        ("rotation", {"axis": [0.0, 0.0, 0.0]}),
        ("rotation", {"periods": 1}),
        ("rotation", {"point": [numpy.inf, 0.0, 0.0]}),
    ],
)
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
        seed_size=1.0, smoothing_sweeps=0, fixed_count=len(state.reference_nodes)
    )
    numpy.testing.assert_array_equal(points, state.reference_nodes)
    numpy.testing.assert_array_equal(triangles, state.triangles)


@pytest.mark.parametrize("normal_limit", [150.0, 180.0])
def test_relaxed_normal_limit_keeps_topology_hard(normal_limit):
    """A sharp triangular prism is feasible with a relaxed angle and zero quality floor."""
    from cpgeo import symmetry_mirror

    points = numpy.array([[0.01, 0, 0], [0.01, 1, 0], [0.01, 0, 1], [-1, 0, 0]])
    faces = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]]
    with CPGEO(points, faces, influence_count=3) as surface:
        result = surface.symmetry(
            [symmetry_mirror()],
            apply=True,
            min_triangle_angle_degrees=0.0,
            max_normal_angle_degrees=normal_limit,
        )
    check_orbits(result, 2)
    assert len(result.control_points) == 6


@pytest.mark.parametrize(
    "limits",
    [
        {"min_triangle_angle_degrees": -1.0},
        {"min_triangle_angle_degrees": 60.0},
        {"min_triangle_angle_degrees": numpy.nan},
        {"max_normal_angle_degrees": -1.0},
        {"max_normal_angle_degrees": 181.0},
        {"max_normal_angle_degrees": numpy.inf},
    ],
)
def test_invalid_stitching_angle_limits_are_atomic(model, limits):
    """Validate angle domains before modifying the surface."""
    before = model.snapshot()
    with pytest.raises(ValueError):
        model.symmetry([mirror(0)], apply=True, **limits)
    numpy.testing.assert_array_equal(model.control_points, before.control_points)
    numpy.testing.assert_array_equal(model.triangles, before.triangles)


def test_unattainable_minimum_angle_remains_a_quality_target(model):
    """A high requested quality remains a preference and permits a manifold result."""
    result = model.symmetry([mirror(0)], apply=True, min_triangle_angle_degrees=59.0)
    check_orbits(result, 2)
    numpy.testing.assert_array_equal(model.control_points, result.control_points)
