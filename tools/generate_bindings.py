"""Generate the package's ctypes declarations from the public C99 header."""

import argparse
import ast
import ctypes
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ctypesgen import options, parser, processor
from ctypesgen.printer_python import WrapperPrinter

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "include/cpgeo.h"
BINDINGS = ROOT / "python/cpgeo/_bindings.py"


class BindingPrinter(WrapperPrinter):
    """Use ctypesgen's type printer with CPGEO's existing library and error handling."""

    def print_header(self):
        self.file.write(
            '"""Generated from include/cpgeo.h by tools/generate_bindings.py."""\n'
        )

    def print_preamble(self):
        self.file.write("from ctypes import *\n")

    def print_loader(self):
        """The package passes its loaded CDLL to bind()."""

    def print_simple_macro(self, macro):
        """Emit constant expressions directly so invalid ABI constants fail on import."""
        self.file.write(f"{macro.name} = {macro.expr.py_string(True)}\n")

    def srcinfo(self, src):
        """Keep host-specific system header paths out of the distributed module."""
        self.file.write("\n")

    def print_function(self, function):
        """Collect signatures for bind() after all types have been defined."""
        self.functions.append(function)

    def __init__(self, path, settings, declarations):
        self.functions = []
        super().__init__(path, settings, declarations)
        self.file.write(
            "def bind(library, check_status):\n"
            '    """Declare CPGEO functions on a loaded ctypes.CDLL."""\n'
        )
        for function in self.functions:
            if function.variadic or function.attrib.get("stdcall") or function.errcheck:
                raise ValueError(
                    f"Unsupported CPGEO calling convention: {function.name}"
                )
            symbol = f"library.{function.c_name()}"
            # The standalone bindings pass UTF-8 bytes directly to const char *.
            arguments = ", ".join(
                "c_char_p" if name == "String" else name
                for name in (argument.py_string() for argument in function.argtypes)
            )
            result = function.restype.py_string()
            self.file.write(
                f"    {symbol}.argtypes = [{arguments}]\n"
                f"    {symbol}.restype = {result}\n"
            )
            if result == "cpgeo_status":
                self.file.write(f"    {symbol}.errcheck = check_status\n")
        self.file.close()


def generate(path):
    """Parse cpgeo.h and reject any export that ctypesgen omitted."""
    settings = options.get_default_options()
    settings.headers = [str(HEADER)]
    settings.cpp = "gcc -E -std=c99 -ffreestanding"
    settings.cpp_defines = ["CPGEO_STATIC"]
    settings.exclude_symbols = [r".*_INIT$", r"^(CPGEO_API|CPGEO_H)$"]
    declarations = parser.parse(settings.headers, settings)
    processor.process(declarations, settings)
    printer = BindingPrinter(str(path), settings, declarations)
    exports = set(
        re.findall(r"\bCPGEO_API\s+\w+\s+(cpgeo_\w+)\s*\(", HEADER.read_text())
    )
    emitted = {function.c_name() for function in printer.functions}
    if not exports or emitted != exports:
        raise ValueError(
            f"Header and generated exports differ: {sorted(exports ^ emitted)}"
        )


def format_bindings(path):
    """Import the ctypes used by the header and format the generated Python module."""
    module = ast.parse(path.read_text())
    names = sorted(
        {
            node.id
            for node in ast.walk(module)
            if isinstance(node, ast.Name) and hasattr(ctypes, node.id)
        }
    )
    statements = []
    for statement in module.body:
        if isinstance(statement, ast.ImportFrom) and statement.module == "ctypes":
            statement.names = [ast.alias(name=name) for name in names]
        # ctypesgen repeats field names in __slots__ after creating the class.
        # Only _fields_ determines the native layout at this point.
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Attribute) and target.attr == "__slots__"
            for target in statement.targets
        ):
            continue
        statements.append(statement)
    module.body = statements
    path.write_text(ast.unparse(module) + "\n", encoding="utf-8")
    ruff = [sys.executable, "-m", "ruff"]
    subprocess.run(
        [*ruff, "check", "--isolated", "--select", "I,UP018", "--fix", str(path)],
        cwd=path.parent,
        check=True,
    )
    subprocess.run(
        [*ruff, "format", "--isolated", "--target-version", "py310", str(path)],
        cwd=path.parent,
        check=True,
    )


def main():
    """Update the checked-in module, or check that it matches the header."""
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument(
        "--check", action="store_true", help="check the existing bindings"
    )
    check = arguments.parse_args().check
    with TemporaryDirectory() as directory:
        generated = Path(directory) / BINDINGS.name
        generate(generated)
        format_bindings(generated)
        content = generated.read_text()
    if check:
        if not BINDINGS.exists() or BINDINGS.read_text() != content:
            raise SystemExit(
                "Run python tools/generate_bindings.py and commit the updated bindings."
            )
    else:
        BINDINGS.write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
