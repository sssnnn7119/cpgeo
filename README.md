# CPGEO — Control-Point Geometry for Closed Surfaces

**Developed by Zenan Song**

CPGEO represents a closed, genus-zero surface by a triangular control mesh and
a map from the unit sphere to physical space. Each surface point is a weighted
combination of nearby control points. Moving those controls changes the shape
while preserving its reference coordinates. MorphOpt uses this representation
to optimize the outer walls and internal cavities of pneumatic soft actuators.

## Features

The C++20 kernel is being rebuilt around a C99 interface. The interface covers
the following operations.

- **Surface construction** from a closed control mesh, including spherical
  parameterization and control-point updates.
- **Surface evaluation** at reference-sphere or UV coordinates, with positions,
  first and second UV derivatives, and sparse control-point weights.
- **Sampling and reconstruction** with adaptive seed spacing, patch-based
  smoothing, and fixed control points.
- **Mirror and rotational symmetry** with mesh previews and control-point
  correspondence between symmetric regions.
- **CAD export** through bicubic B-spline patch fitting with a specified
  geometric tolerance and an optional STEP backend.

## Quick Start

To build the shared library with the construction and mapping C API, run

```bash
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel
```

To build the acceptance tests and run the baseline checks, use CMake, CTest,
and compilers with C99 and C++20 support. From the repository root, run

```bash
cmake -S tests -B build/acceptance -DCMAKE_BUILD_TYPE=Release
cmake --build build/acceptance --parallel
ctest --test-dir build/acceptance -L baseline --output-on-failure
```

The baseline checks cover the shared types, C ABI defaults, and test meshes.
The full suite defines the numerical and geometric acceptance criteria for
each kernel module as its implementation lands. [Acceptance test guide (Chinese)](tests/README.md)

## Repository Layout

| Path | Contents |
| --- | --- |
| [`include/cpgeo.h`](include/cpgeo.h) | Public C99 interface, surface handles, options, and result types |
| [`src/cpgeo.cpp`](src/cpgeo.cpp) | C99 adapter for the public header |
| [`src/cpp/include/`](src/cpp/include/) | Internal C++ declarations for construction, mapping, reconstruction, and symmetry |
| [`src/cpp/include/types/`](src/cpp/include/types/) | All kernel structs, including internal stage data, with one header per type |
| [`src/cpp/src/`](src/cpp/src/) | C++ translation units mirroring the kernel header tree |
| [`tests/cpp/`](tests/cpp/) | C++ kernel tests, C99 interface tests, and geometric fixtures |
| [`tests/python/`](tests/python/) | Reserved for Python binding tests |
| [`docs/api.md`](docs/api.md) | C API reference with parameter types, array layouts, and ownership rules (Chinese) |
| [`docs/cpp_kernel.md`](docs/cpp_kernel.md) | Complete C++ kernel reference with per-type sections and a dedicated half-edge mesh chapter (Chinese) |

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
