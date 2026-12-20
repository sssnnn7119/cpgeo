"""Build the ctypes shared library through CMake and package a platform wheel."""

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py


class PythonBuild(build_py):
    """Stage the current Python files without artifacts from previous package layouts."""

    def run(self):
        """Clear the generated package staging directory before copying Python sources."""
        destination = Path(self.build_lib).resolve() / "cpgeo"
        source = Path(self.get_package_dir("cpgeo")).resolve()
        if destination == source:
            raise RuntimeError(
                "The package build directory must differ from the source directory"
            )
        if destination.exists():
            shutil.rmtree(destination)
        super().run()


class CMakeBuild(build_ext):
    """Build the C ABI library using setuptools' native and editable build paths."""

    def get_ext_filename(self, fullname):
        """Return a shared-library path without a CPython extension suffix.

        Args:
            fullname: Dotted native target name, or its final component.

        Returns:
            Platform library filename within the target's package path.
        """
        library_name = {"win32": "cpgeo.dll", "darwin": "libcpgeo.dylib"}.get(
            sys.platform, "libcpgeo.so"
        )
        return str(Path(*fullname.split(".")[:-1]) / library_name)

    def build_extension(self, ext):
        """Configure and build one CMake target into the wheel staging directory.

        Args:
            ext: Native target whose package path determines library placement.
        """
        source_directory = Path(__file__).resolve().parent
        library_path = Path(self.get_ext_fullpath(ext.name)).resolve()
        build_directory = Path(self.build_temp).resolve() / ext.name
        build_directory.mkdir(parents=True, exist_ok=True)
        library_path.parent.mkdir(parents=True, exist_ok=True)
        configuration = "Debug" if self.debug else "Release"
        arguments = [
            "-DBUILD_TESTING=OFF",
            "-DCPGEO_PYTHON_PACKAGE=ON",
            f"-DPython3_EXECUTABLE={sys.executable}",
            "-DCMAKE_INSTALL_BINDIR=lib",
            "-DCMAKE_INSTALL_LIBDIR=lib",
        ]
        generator = os.environ.get("CMAKE_GENERATOR", "")
        multi_configuration = (
            generator.startswith("Visual Studio")
            or generator in {"Xcode", "Ninja Multi-Config"}
            or (sys.platform == "win32" and not generator)
        )
        if multi_configuration:
            arguments.append(f"-DCMAKE_CONFIGURATION_TYPES={configuration}")
        else:
            arguments.append(f"-DCMAKE_BUILD_TYPE={configuration}")
        if sys.platform == "win32" and (
            not generator or generator.startswith("Visual Studio")
        ):
            architectures = {"win32": "Win32", "win-amd64": "x64", "win-arm64": "ARM64"}
            arguments.extend(["-A", architectures[self.plat_name]])
        if sys.platform == "darwin":
            architectures = re.findall(
                r"-arch\s+(\S+)", os.environ.get("ARCHFLAGS", "")
            )
            if architectures:
                arguments.append(f"-DCMAKE_OSX_ARCHITECTURES={';'.join(architectures)}")
            deployment_target = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
            if deployment_target:
                arguments.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={deployment_target}")
        arguments.extend(shlex.split(os.environ.get("CMAKE_ARGS", "")))
        subprocess.run(
            [
                "cmake",
                "-S",
                str(source_directory),
                "-B",
                str(build_directory),
                *arguments,
            ],
            check=True,
        )
        build_command = [
            "cmake",
            "--build",
            str(build_directory),
            "--config",
            configuration,
            "--target",
            "cpgeo_capi",
        ]
        if "CMAKE_BUILD_PARALLEL_LEVEL" not in os.environ:
            build_command.extend(
                ["--parallel", str(self.parallel or min(os.cpu_count() or 1, 8))]
            )
        subprocess.run(build_command, check=True)
        # Use one SDK layout for both the native install and the Python package.
        prefixes = [library_path.parents[1]]
        if self.editable_mode or self.inplace:
            prefixes.append(
                Path(
                    self.get_finalized_command("build_py").get_package_dir("cpgeo")
                ).resolve()
            )
        for prefix in dict.fromkeys(prefixes):
            subprocess.run(
                [
                    "cmake",
                    "--install",
                    str(build_directory),
                    "--config",
                    configuration,
                    "--prefix",
                    str(prefix),
                ],
                check=True,
            )
        if not library_path.is_file():
            raise RuntimeError(
                f"CMake did not produce the expected library: {library_path}"
            )


class PlatformWheel(bdist_wheel):
    """Keep the OS/architecture tag while sharing a wheel across Python 3 ABIs."""

    def get_tag(self):
        """Return the Python-independent native wheel tag.

        Returns:
            Python 3, no Python ABI, and the native platform tag.
        """
        return "py3", "none", super().get_tag()[2]


setup(
    ext_modules=[Extension("cpgeo.lib.cpgeo", sources=[], language="c++")],
    cmdclass={
        "build_py": PythonBuild,
        "build_ext": CMakeBuild,
        "bdist_wheel": PlatformWheel,
    },
)
