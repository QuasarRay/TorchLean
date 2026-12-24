"""The TorchLean checkout the package belongs to, and the checker built in it."""

from __future__ import annotations

from pathlib import Path


def checkout() -> Path:
    """The root of the TorchLean checkout this package lives in, `languages/python/torchlean`
    under it."""
    return Path(__file__).resolve().parents[3]


def _built(directory: Path) -> tuple[Path, list[str]] | None:
    """The checker in the `bin` folder `directory` and its command: `torchlean_check`, or the `ir`
    command of `verify` where only that is built."""
    for name, command in (("torchlean_check", []), ("verify", ["ir"])):
        if (directory / name).is_file():
            return directory / name, [str(directory / name), *command]
    return None


def checker() -> list[str]:
    """The command of the checker built in the checkout, which `scripts/lake.sh build
    torchlean_check` writes: the one of the last build, `.lake/build/bin`, or, where that build has
    none, the newest of the builds for other devices beside it. With none built it is the first,
    which does not exist yet."""
    last = checkout() / ".lake" / "build"
    if found := _built(last / "bin"):
        return found[1]
    others = [found for directory in last.resolve().parent.glob("*/bin")
              if (found := _built(directory))]
    if others:
        return max(others, key=lambda found: found[0].stat().st_mtime)[1]
    return [str(last / "bin" / "torchlean_check")]
