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
import statistics
import sys
import time
from pathlib import Path

import numpy


def benchmark_case(case_name, case, output_directory, repeat_count):
    """Measure symmetry independently of archive loading and save its owned outputs.

    Args:
        case_name: Stable name of the archived case.
        case: Shared archive path and symmetry parameters.
        output_directory: Destination for the final repeat's results.
        repeat_count: Number of fresh-surface repetitions.

    Returns:
        Timing samples, median duration, and result counts.
    """
    from cpgeo import CPGEO

    result = None
    durations = []
    with numpy.load(case.path) as archive:
        for repeat_index in range(repeat_count):
            with CPGEO.load(case.path) as surface:
                options = case.options(archive)
                started = time.perf_counter()
                result = surface.symmetry(apply=True, **options)
                durations.append(time.perf_counter() - started)
                if repeat_index + 1 == repeat_count:
                    numpy.savez_compressed(
                        output_directory / f"{case_name}.npz",
                        control_points=result.control_points,
                        triangles=result.triangles,
                        relations=result.relations,
                        transforms=result.transforms,
                        fixed_count=result.fixed_count,
                        reference_nodes=surface.reference_nodes,
                    )
    if result is None:
        raise ValueError("repeat_count must be at least one")
    return {
        "seconds": durations,
        "median_seconds": statistics.median(durations),
        "control_count": len(result.control_points),
        "triangle_count": len(result.triangles),
        "fixed_count": result.fixed_count,
    }


def main():
    """Run selected benchmarks and write timings alongside exact native results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[
            "workspace",
            "bending18",
            "combined",
            "outer_first",
            "outer11",
            "cavity90",
            "cavity150",
        ],
    )
    arguments = parser.parse_args()
    if arguments.repeat < 1:
        parser.error("--repeat must be positive")
    root = Path(__file__).resolve().parents[2]
    os.environ["CPGEO_LIBRARY"] = str(arguments.library.resolve())
    sys.path.insert(0, str(root / "python"))
    from symmetry_cases import SYMMETRY_CASES

    from cpgeo import set_max_threads

    if arguments.threads < 1:
        parser.error("--threads must be positive")
    set_max_threads(arguments.threads)
    arguments.output.mkdir(parents=True, exist_ok=True)
    report = {
        "library": str(arguments.library.resolve()),
        "max_threads": arguments.threads,
        "cases": {},
    }
    for case_name in arguments.cases:
        if case_name not in SYMMETRY_CASES:
            parser.error(f"Unknown case: {case_name}")
        result = benchmark_case(
            case_name, SYMMETRY_CASES[case_name], arguments.output, arguments.repeat
        )
        report["cases"][case_name] = result
        print(f"{case_name}: {result['median_seconds']:.6f} s", flush=True)
    (arguments.output / "timings.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
