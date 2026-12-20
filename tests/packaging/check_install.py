"""Verify that an installed wheel loads its own ctypes library and evaluates a surface."""

import os
import sys
from pathlib import Path

import numpy

import cpgeo
from cpgeo import CPGEO, _native, set_max_threads, triangulate_reference


def main():
    """Check package ownership, ABI compatibility and a native evaluation round trip."""
    assert not os.environ.get("CPGEO_LIBRARY"), (
        "Wheel tests must load the packaged library"
    )
    package_directory = Path(cpgeo.__file__).resolve().parent
    source_directory = Path(__file__).resolve().parents[2] / "python"
    assert not package_directory.is_relative_to(source_directory), (
        "Imported the source checkout"
    )
    library_name = {"win32": "cpgeo.dll", "darwin": "libcpgeo.dylib"}.get(
        sys.platform, "libcpgeo.so"
    )
    library_path = Path(_native.library._name).resolve()
    assert library_path == package_directory / "lib" / library_name, library_path
    assert _native.library.cpgeo_abi_version() == 2
    assert cpgeo.symmetry_mirror("xz").shape == (3, 4)
    assert cpgeo.symmetry_rotation("z", 3).shape == (3, 4)
    set_max_threads(2)
    indices = numpy.arange(48)
    heights = 1 - 2 * (indices + 0.5) / len(indices)
    angles = numpy.pi * (3 - numpy.sqrt(5)) * indices
    radii = numpy.sqrt(1 - heights * heights)
    nodes = numpy.column_stack(
        (radii * numpy.cos(angles), radii * numpy.sin(angles), heights)
    )
    with CPGEO(
        nodes * [1.2, 1.0, 0.9], triangulate_reference(nodes), influence_count=12
    ) as surface:
        positions, first, second = surface.evaluate_uv(
            [[0.2, -0.1], [0.7, 0.3]], derivative=2
        )
        assert positions.shape == (2, 3)
        assert first.shape == (2, 3, 2)
        assert second.shape == (2, 3, 2, 2)
        assert all(
            numpy.isfinite(values).all() for values in (positions, first, second)
        )
    print(f"Installed wheel OK: {library_path}")


if __name__ == "__main__":
    main()
