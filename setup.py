"""Build the platform C ABI into the Python distribution using the native CMake project."""

from pathlib import Path
import os
import shutil
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.bdist_wheel import bdist_wheel


class NativeLibrary(build_ext):
    def get_ext_filename(self, fullname):
        name = {"win32": "cpgeo.dll", "darwin": "libcpgeo.dylib"}.get(
            sys.platform, "libcpgeo.so"
        )
        return str(Path(*fullname.split(".")[:-1], name))

    def build_extension(self, ext):
        root = Path(__file__).resolve().parent
        build = Path(self.build_temp).resolve() / "cpgeo"
        config = "Debug" if self.debug else "Release"
        subprocess.run(
            [
                "cmake",
                "-S",
                str(root),
                "-B",
                str(build),
                f"-DCMAKE_BUILD_TYPE={config}",
            ],
            check=True,
        )
        subprocess.run(
            [
                "cmake",
                "--build",
                str(build),
                "--config",
                config,
                "--parallel",
                os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "4"),
            ],
            check=True,
        )
        target = Path(self.get_ext_fullpath(ext.name))
        target.parent.mkdir(parents=True, exist_ok=True)
        source = next(
            p
            for folder in (build / "lib", build / "bin")
            for p in (folder / config / target.name, folder / target.name)
            if p.is_file()
        )
        shutil.copy2(source, target)


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


setup(
    ext_modules=[Extension("cpgeo.bin._native", sources=[])],
    cmdclass={"build_ext": NativeLibrary, "bdist_wheel": PlatformWheel},
)
