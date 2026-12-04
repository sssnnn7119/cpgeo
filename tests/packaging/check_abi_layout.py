"""Check the generated ctypes layouts against the platform's native C compiler."""

import ctypes
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from cpgeo import _bindings


def main():
    """Compile C99 assertions for the size and field offsets of every complete ABI struct."""
    checks = ['#include "cpgeo.h"']
    for name, record in vars(_bindings).items():
        if not name.startswith("cpgeo_") or not hasattr(record, "_fields_"):
            continue
        checks.append(
            f"typedef char size_{name}[sizeof({name}) == {ctypes.sizeof(record)} ? 1 : -1];"
        )
        for field, field_type in record._fields_:
            offset = getattr(record, field).offset
            checks.append(
                f"typedef char field_{name}_{field}["
                f"offsetof({name}, {field}) == {offset} && "
                f"sizeof((({name} *)0)->{field}) == {ctypes.sizeof(field_type)} ? 1 : -1];"
            )
    include = Path(__file__).resolve().parents[2] / "include"
    with TemporaryDirectory() as directory:
        source = Path(directory)
        (source / "layout.c").write_text("\n".join(checks) + "\n")
        (source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\nproject(cpgeo_layout LANGUAGES C)\n"
            "add_library(layout OBJECT layout.c)\n"
            f'target_include_directories(layout PRIVATE "{include.as_posix()}")\n'
        )
        build = source / "build"
        subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True)
        subprocess.run(["cmake", "--build", str(build)], check=True)


if __name__ == "__main__":
    main()
