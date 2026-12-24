"""Build the `torchlean` package, with its extension `torchlean._native` where that can be built.

The extension is the Lean module `TorchLeanPython`, which the setuptools plugin `setuptools-lean`
builds with Lake, as `pyproject.toml` asks. It needs what `missing` looks for. Where something is
missing the package is built without the extension, as pure Python, and the reasons go to standard
error (`pip install -v` shows them). A failed Lean build fails the installation.

The plugin runs `lake`. Here that name is `scripts/lake.sh` of the checkout, which takes the
checkout's build locks and uses its CPU build directory.
"""

from collections.abc import Iterator
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import shlex
import shutil
import sys
import sysconfig
import tempfile

from setuptools import Distribution, setup

PACKAGE = Path(__file__).resolve().parent
WRAPPER = PACKAGE.parents[1] / "scripts" / "lake.sh"


def missing() -> list[str]:
    """What the extension needs and this build does not have, empty when it can be built."""
    compiler = os.environ.get("CC", "cc")
    needs = [
        (os.environ.get("TORCHLEAN_NATIVE") != "0", "TORCHLEAN_NATIVE=0 leaves it out"),
        (sys.implementation.name == "cpython" and sys.version_info >= (3, 14)
         and not sysconfig.get_config_var("Py_GIL_DISABLED"),
         "it needs CPython 3.14 or newer, not free-threaded"),
        (bool(sysconfig.get_config_var("Py_ENABLE_SHARED")),
         "it needs a Python built with a shared library"),
        (importlib.util.find_spec("setuptools_lean") is not None, "setuptools-lean is missing"),
        (WRAPPER.is_file(), "it is built from a TorchLean checkout"),
        (shutil.which(os.environ.get("TORCHLEAN_LAKE", "lake")) is not None,
         "Lean's `lake` is missing"),
        (shutil.which(compiler) is not None, f"the C compiler `{compiler}` is missing"),
    ]
    return [reason for present, reason in needs if not present]


MISSING = missing()


class Package(Distribution):
    """The distribution, which keeps setuptools' own commands where the extension is left out."""

    def finalize_options(self) -> None:
        commands = dict(self.cmdclass)
        super().finalize_options()
        if MISSING:
            # Undo what setuptools-lean, when it is installed, has registered.
            self.cmdclass = commands
            vars(self).pop("has_ext_modules", None)


@contextmanager
def checkout_lake() -> Iterator[None]:
    """Within it, `lake` on `PATH` is `scripts/lake.sh` on this package."""
    path = os.environ["PATH"]
    settings = {"PATH": path, "TORCHLEAN_PACKAGE_ROOT": str(PACKAGE),
                "TORCHLEAN_LAKE": shutil.which(os.environ.get("TORCHLEAN_LAKE", "lake"))}
    exports = " ".join(f"{name}={shlex.quote(value)}" for name, value in settings.items())
    with tempfile.TemporaryDirectory(prefix="torchlean-lake-") as directory:
        script = Path(directory) / "lake"
        script.write_text(f'#!/bin/sh\nexec env {exports} {shlex.quote(str(WRAPPER))} "$@"\n',
                          encoding="utf-8")
        script.chmod(0o755)
        os.environ["PATH"] = directory + os.pathsep + path
        try:
            yield
        finally:
            os.environ["PATH"] = path


if MISSING:
    print(f"torchlean: built without torchlean._native: {'; '.join(MISSING)}", file=sys.stderr)
    setup(distclass=Package)
else:
    with checkout_lake():
        setup(distclass=Package)
