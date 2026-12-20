# CPGEO — Control-Point Geometry for Closed Surfaces

**Developed by Zenan Song**

CPGEO represents a closed, genus-zero surface by a triangular control mesh and
a map from the unit sphere to physical space. Each surface point is a weighted
combination of nearby control points. Moving those controls changes the shape
while preserving its reference coordinates. MorphOpt uses this representation
to optimize the outer walls and internal cavities of pneumatic soft actuators.

## Features

The C++20 kernel exposes a C99 interface, a [header-only C++20 API](docs/cpp_api.md), and a NumPy-based Python class.

- **Surface construction** from a closed control mesh, including spherical
  parameterization and control-point updates.
- **Surface evaluation** at reference-sphere or UV coordinates, with positions,
  first and second UV derivatives, and sparse control-point weights.
- **Sampling and reconstruction** with adaptive seed spacing, patch-based
  smoothing, and instance-owned fixed control indices. All models use the same surface sampling and smoothing.
  Symmetric models then stitch copies of the primary region before the global edge-flip sweep.
  Control fitting uses the resulting topology and maps primary displacements to each copy.
- **Mirror and rotational symmetry** with mesh previews and control-point
  correspondence between symmetric regions.
- **CAD export** through bicubic B-spline patch fitting with a specified
  geometric tolerance and native STEP solid export using Gmsh.

## Quick Start

Install the platform wheel from PyPI:

```bash
python -m pip install cpgeo
```

For a source checkout, `python -m pip install .` invokes CMake through `setup.py`
and installs the Python package together with the shared library. Source builds
require a C++20 compiler. The Python build environment supplies CMake.
Use `python -m pip install -e ".[test]"` for development. Editable installation
also builds the native library into `python/cpgeo/lib/`.

On Linux x86-64, Windows x86-64 and macOS Apple Silicon, pip installs
[Gmsh 4.15.2](https://pypi.org/project/gmsh/4.15.2/) for both builds and runtime.
Linux systems need the GLU and X11 runtime libraries used by Gmsh.
Linux AArch64 and Windows ARM64 wheels provide the base library, including spline
fitting. To enable STEP on these platforms, set `GMSH_ROOT` to a Gmsh 4.15 SDK
for the target architecture and build CPGEO from source. Make the SDK shared
library available to the system loader at runtime.

Python calls the C99 interface through `ctypes`. Each wheel contains the native
library for one OS and architecture and uses the `py3-none-<platform>` tag.
The release workflow builds wheels for Linux (x86-64 and AArch64), Windows
(x86-64 and ARM64), and macOS (Apple Silicon). Windows ARM64 wheels are tested
on Python 3.12 and 3.14. Other platforms use Python 3.10, 3.12, and 3.14.
Set `CPGEO_LIBRARY` to select an explicit development build. The Python bindings
require C ABI 2. C clients should check `cpgeo_abi_version()` against
`CPGEO_ABI_VERSION` before passing symmetry buffers to the shared library.

```python
from cpgeo import CPGEO, set_max_threads

set_max_threads(4)
with CPGEO.load("surface.cpgeo") as surface:
    surface.export_html("surface.html")
    vertices, faces = surface.sample_mesh(seed_size=1.0, smoothing_sweeps=2)
    surface.export_step("surface.stp", tolerance=0.01)
```

Open `surface.html` locally to inspect the reference sphere and physical surface.
Click a point in either view to highlight its matching index and read its coordinates.

`surface.save("surface")` writes `surface.cpgeo`. The C++ kernel saves the
indexed control mesh, reference nodes, influence count, fixed indices, symmetry
settings and orbit table in an uncompressed binary file. C, C++ and Python share
this format. Python also accepts binary streams such as `io.BytesIO`.
The native reader accepts only the new model format. Renaming a legacy NumPy
archive leaves its contents in the original format.

Python uses NumPy for C buffer layout and result ownership. Geometry operations
run in the shared library. Use the native generator helpers for mirrors and
cyclic rotations, including offset planes and arbitrary rotation axes.

```python
from cpgeo import CPGEO, symmetry_mirror, symmetry_rotation

generators = [symmetry_mirror("xz"), symmetry_rotation("z", periods=6)]
with CPGEO.load("surface.cpgeo") as surface:
    result = surface.symmetry(generators, seed_size=1., apply=True)
    surface.save("symmetric.cpgeo")

primary, image, transform = result.relations.T
fixed_points = result.control_points[:result.fixed_count]
```

The default previews the stitched mesh. With `apply=True`, the surface snapshot
also stores the correspondence and the full group of transformations.
Each generator and group element is a row-major 3 × 4 affine matrix. The
first three columns form the linear part and the last column is the translation.
For a relation `(i, j, k)`, the matrix `T = result.transforms[k]` maps control
point `i` to point `j` by `T[:, :3] @ result.control_points[i] + T[:, 3]`.

`surface.export_step(path, tolerance=0.01, *, max_spans=64, target_nodes=64)`
fits the patches and writes the solid in one native call. The C++ kernel passes
the fitted control nets directly to Gmsh's OpenCASCADE interface. The position
tolerance bounds the error at the sampled points in model units. STEP export
interprets coordinates as millimetres and replaces the destination after a
successful write. The caller handles self-intersection checks.

To inspect fit errors or reuse the same patches, keep the fit as a separate
object. Both paths use the same [spline and STEP module](docs/cpp_kernel/spline_exporter.md).

```python
with CPGEO.load("surface.cpgeo") as surface:
    with surface.fit_spline_patches(tolerance=0.01) as fit:
        print(fit.max_error, fit.rms_error, fit.max_seam_angle_deg)
        fit.write_step("surface.stp")
```

The Python acceptance suite uses pytest and SciPy for independent numerical checks.
To run the C99, C++ and Python suites, use

```bash
python -m pip install -e ".[test]"
python -m pip install "cadquery-ocp>=7.8"  # Independent STEP reader for round-trip tests
cmake -S . -B build/tests -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/tests --parallel
ctest --test-dir build/tests --output-on-failure
python -m pytest -q tests/python
```

The suites check winding, fixed controls, serial and parallel sampling, symmetry
correspondence, independent spline evaluation and STEP round trips.
[Acceptance test guide (Chinese)](tests/README.md)

## Builds and Releases

`pyproject.toml` owns package metadata, dependencies, and the wheel matrix.
`setup.py` connects setuptools to the CMake target. CMake discovers Gmsh through
the selected Python interpreter or an explicit `-DGMSH_ROOT=/path/to/sdk`.
GitHub Actions builds wheels from the source distribution,
repairs runtime dependencies with auditwheel/delocate/delvewheel, and tests the
installed wheels. Version tags trigger PyPI publication through Trusted Publishing.

```bash
python -m pip install build twine
python -m build
python -m twine check dist/*
```

[Build and PyPI publication guide (Chinese)](docs/releasing.md) covers local
builds, the platform matrix, TestPyPI, publisher configuration, and version tags.

C++ projects can use `add_subdirectory` and link `cpgeo_kernel` directly.
Set `CPGEO_BUILD_CAPI=OFF` to skip the shared library and `BUILD_TESTING=OFF`
to skip the test executables. The `cpgeo_capi` target builds the shared library
used by Python, C and C++ clients. Installed CMake clients use
`find_package(cpgeo CONFIG REQUIRED)` and link `CPGEO::capi` for C or
`CPGEO::cpp` for C++20. The [C++ example](example/cpp/basic.cpp) uses
`<cpgeo.hpp>` and needs no private kernel headers.

To install the shared library and public headers, run

```bash
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/native --config Release --parallel
cmake --install build/native --config Release --prefix ./build/install
```

## Repository Layout

| Path | Contents |
| --- | --- |
| [`setup.py`](setup.py) | CMake-backed setuptools build and Python-independent platform wheel tags |
| [`pyproject.toml`](pyproject.toml) | Package metadata, build dependencies, extras, and cibuildwheel configuration |
| [`.github/workflows/release.yml`](.github/workflows/release.yml) | Native tests, six platform wheels, and PyPI/TestPyPI publication |
| [`CMakeLists.txt`](CMakeLists.txt) | Static C++ kernel, optional shared library and C/C++ SDK installation |
| [`include/cpgeo.h`](include/cpgeo.h) | Public C99 interface, surface handles, options, and result types |
| [`include/cpgeo.hpp`](include/cpgeo.hpp) | [Header-only C++20 API](docs/cpp_api.md) and [interface tests](tests/cpp_api/) |
| [`src/cpgeo.cpp`](src/cpgeo.cpp) | C99 adapter for the public header |
| [`src/include/`](src/include/) | Internal C++ declarations for construction, mapping, reconstruction, and symmetry |
| [`src/include/types/`](src/include/types/) | Shared kernel types; private stage data is nested in its owning class |
| [`src/kernel/`](src/kernel/) | C++ translation units mirroring the kernel header tree |
| [`python/cpgeo/`](python/cpgeo/) | NumPy surface class and typed C ABI bindings |
| [`tools/generate_bindings.py`](tools/generate_bindings.py) | Regenerate the ctypes declarations from `include/cpgeo.h` ([developer instructions](docs/releasing.md#python-绑定生成)) |
| [`tests/cpp/`](tests/cpp/) | C++ kernel tests, C99 interface tests, and geometric fixtures |
| [`tests/python/`](tests/python/) | Python binding and STEP round-trip tests |
| [`tests/packaging/`](tests/packaging/) | Wheel layout, native binary format, and installed-library checks |
| [`docs/releasing.md`](docs/releasing.md) | Source builds, platform wheels, and PyPI publication (Chinese) |
| [`docs/api.md`](docs/api.md) | C API reference with parameter types, array layouts, and ownership rules (Chinese) |
| [`docs/cpp_kernel.md`](docs/cpp_kernel.md) | C++ kernel modules, algorithms, and interface reference (Chinese) |

## Citation

For the geometric model and adaptive surface reconstruction used in soft robot
shape optimization, please cite the following paper. [IEEE Transactions on Robotics](https://doi.org/10.1109/TRO.2026.3716051)

```bibtex
@article{song2026continuum,
  author  = {Song, Zenan and Chen, Feifei and Gu, Guoying and Zhu, Xiangyang},
  title   = {Continuum Jacobian-Based Computational Morphogenesis for Soft Robotic Workspace Optimization},
  journal = {IEEE Transactions on Robotics},
  year    = {2026},
  volume  = {42},
  pages   = {3048--3068},
  doi     = {10.1109/TRO.2026.3716051}
}
```
