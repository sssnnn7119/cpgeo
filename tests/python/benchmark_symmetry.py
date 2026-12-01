"""Benchmark archived symmetry cases through one explicitly selected native library.

Example:
    python tests/python/benchmark_symmetry.py --library build/native/lib/libcpgeo.so \
        --output /tmp/cpgeo-symmetry-benchmark --repeat 3 --cases workspace

Each invocation uses a single library. Separate output directories allow exact
comparison of meshes, correspondence tables, and reference parameterizations.
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy


def case_options(case_name, archive):
    """Return public API arguments for one archived geometric regression.

    Args:
        case_name: Name selected from the benchmark case list.
        archive: Open NumPy archive containing control and fixed-point data.

    Returns:
        Keyword arguments for CPGEO.symmetry.
    """
    from cpgeo import symmetry_mirror, symmetry_rotation

    options = dict(seed_size=1., replicate_primary=True, apply=True)
    if case_name == "workspace":
        options.update(generators=[symmetry_mirror("xz")], fixed_control_indices=archive["cap_indices"])
    elif case_name == "bending18":
        options.update(generators=[symmetry_mirror("xz"), symmetry_mirror("xy", 40.)])
    elif case_name == "combined":
        options.update(generators=archive["generators"],
                       fixed_control_indices=archive["fixed_control_indices"], min_triangle_angle_degrees=1.)
    else:
        options.update(generators=[symmetry_rotation("z", 3)],
                       fixed_control_indices=archive.get("cap_indices", numpy.empty(0, dtype=numpy.int32)))
        if case_name.startswith("cavity"):
            options.update(min_triangle_angle_degrees=1.,
                           max_normal_angle_degrees=90. if case_name == "cavity90" else 150.)
    return options


def benchmark_case(case_name, fixture_path, output_directory, repeat_count):
    """Measure symmetry independently of archive loading and save its owned outputs.

    Args:
        case_name: Stable name of the archived case.
        fixture_path: Input control mesh and fixed-point metadata.
        output_directory: Destination for the final repeat's results.
        repeat_count: Number of fresh-surface repetitions.

    Returns:
        Timing samples, median duration, and result counts.
    """
    from cpgeo import CPGEO

    durations = []
    with numpy.load(fixture_path) as archive:
        for repeat_index in range(repeat_count):
            with CPGEO.load(fixture_path) as surface:
                options = case_options(case_name, archive)
                started = time.perf_counter()
                result = surface.symmetry(**options)
                durations.append(time.perf_counter() - started)
                if repeat_index + 1 == repeat_count:
                    numpy.savez_compressed(output_directory / f"{case_name}.npz",
                                           control_points=result.control_points, triangles=result.triangles,
                                           relations=result.relations, transforms=result.transforms,
                                           fixed_count=result.fixed_count, reference_nodes=surface.reference_nodes)
    return dict(seconds=durations, median_seconds=statistics.median(durations),
                control_count=len(result.control_points), triangle_count=len(result.triangles),
                fixed_count=result.fixed_count)


def main():
    """Run selected benchmarks and write timings alongside exact native results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cases", nargs="+", default=["workspace", "bending18", "combined", "outer_first",
                                                       "outer11", "cavity90", "cavity150"])
    arguments = parser.parse_args()
    if arguments.repeat < 1:
        parser.error("--repeat must be positive")
    root = Path(__file__).resolve().parents[2]
    os.environ["CPGEO_LIBRARY"] = str(arguments.library.resolve())
    sys.path.insert(0, str(root / "src" / "python"))
    from cpgeo import set_max_threads

    if arguments.threads < 1:
        parser.error("--threads must be positive")
    set_max_threads(arguments.threads)
    fixtures = {
        "workspace": "workspace_outer_before_symmetry.npz",
        "bending18": "bending_cavity_iteration18_symmetry.npz",
        "combined": "combined_symmetry_reconstruction.npz",
        "outer_first": "twisted_outer_first_reconstruction.npz",
        "outer11": "twisted_outer_step11_reconstruction.npz",
        "cavity90": "twisted_cavity_reconstruction.npz",
        "cavity150": "twisted_cavity_reconstruction.npz",
    }
    arguments.output.mkdir(parents=True, exist_ok=True)
    report = {"library": str(arguments.library.resolve()), "max_threads": arguments.threads, "cases": {}}
    for case_name in arguments.cases:
        if case_name not in fixtures:
            parser.error(f"Unknown case: {case_name}")
        result = benchmark_case(case_name, Path(__file__).parent / "data" / fixtures[case_name],
                                arguments.output, arguments.repeat)
        report["cases"][case_name] = result
        print(f"{case_name}: {result['median_seconds']:.6f} s", flush=True)
    (arguments.output / "timings.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
