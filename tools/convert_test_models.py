"""One-time conversion of tests/python/data from NumPy fixtures to native models."""

from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory, mkdtemp

import numpy

from cpgeo import CPGEO, set_max_threads, symmetry_mirror, symmetry_rotation

DATA = Path(__file__).resolve().parents[1] / "tests" / "python" / "data"


def save_checked(path, points, faces, influence, **options):
    """Compare the loaded model with the input mesh and the full constructed state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with CPGEO(points, faces, influence, **options) as source:
        expected = source.snapshot()
        numpy.testing.assert_array_equal(expected.control_points, points)
        numpy.testing.assert_array_equal(expected.triangles, faces)
        source.save(path)
    with CPGEO.load(path) as restored:
        actual = restored.snapshot()
    for field in expected._fields:
        numpy.testing.assert_array_equal(
            getattr(actual, field),
            getattr(expected, field),
            err_msg=f"{path.name}: {field}",
        )


def convert(source, destination):
    """Preserve raw symmetry inputs separately from already reconstructed checkpoints."""
    with numpy.load(source, allow_pickle=False) as data:
        influence = int(data["knot_influence_num"])
        options = {
            "fixed_control_indices": data.get(
                "fixed_control_indices", data.get("cap_indices")
            ),
            "reference_nodes": data.get("reference_nodes"),
        }
        if "symmetry_generators" in data:
            options.update(
                generators=data["symmetry_generators"],
                seed_size=float(data["symmetry_spacing"]),
                primary_direction=data["primary_direction"],
                min_triangle_angle_degrees=float(data["min_triangle_angle_degrees"]),
                max_normal_angle_degrees=float(data["max_normal_angle_degrees"]),
                restored_map=(data["correspondence"], data["transforms"]),
            )

        # These two case parameters live in the regression tests. Applying the generators
        # at construction time would stitch the input before the test exercises that step.
        if "generators" in data:
            numpy.testing.assert_array_equal(
                data["generators"],
                [
                    symmetry_mirror("xz"),
                    symmetry_mirror("xy", 40.0),
                    symmetry_rotation("z", 6),
                ],
            )
        if "cap_disks" in data:
            numpy.testing.assert_array_equal(
                data["cap_disks"], [[0, 0, 0, 8.32], [0, 0, 150, 8.32]]
            )

        save_checked(
            destination, data["control_points"], data["cp_faces"], influence, **options
        )
        if "expected_control_points" in data:
            save_checked(
                destination.with_stem(destination.stem + "_expected"),
                data["expected_control_points"],
                data["expected_triangles"],
                influence,
            )


def main():
    """Stage all conversions and retain the original inputs in a temporary backup."""
    set_max_threads(1)
    sources = sorted(DATA.rglob("*.npz"))
    if not sources:
        print("All test models already converted.")
        return
    with TemporaryDirectory(dir=DATA) as directory:
        staging = Path(directory)
        for source in sources:
            relative = source.relative_to(DATA)
            convert(source, (staging / relative).with_suffix(".cpgeo"))
            print(f"Verified {relative}")
        models = sorted(staging.rglob("*.cpgeo"))
        for model in models:
            target = DATA / model.relative_to(staging)
            if target.exists():
                raise FileExistsError(target)
        backup = Path(mkdtemp(prefix="cpgeo-test-npz-"))
        print(f"Original files: {backup}", flush=True)
        for model in models:
            model.rename(DATA / model.relative_to(staging))
        for source in sources:
            archived = backup / source.relative_to(DATA)
            archived.parent.mkdir(parents=True, exist_ok=True)
            move(source, archived)
        print(f"{len(sources)} archives converted to {len(models)} models.")


if __name__ == "__main__":
    main()
