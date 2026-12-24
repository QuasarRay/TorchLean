#!/usr/bin/env python3
"""Decide whether Lake must elaborate a workspace's lakefiles again (`lake -R`).

Lake keeps each package's elaborated lakefile, and without `-R` it elaborates the lakefile again
only when its text, the toolchain or the platform change. It then elaborates it with the `-K`
options and the options of the `require`s of its first elaboration, not those of the command line
or of the requiring lakefile now, and nothing that a lakefile reads while it is elaborated is part
of the comparison: an environment variable read with `IO.getEnv "NAME"` in a `run_io` term (as
FloatLib's reads `FLOATLIB_BUILD_DIR`), or the entries of a directory of its own package (as
TorchLean's reads the directory `TorchLean/Verify/` for `-K compiledCoverage=true`).
`scripts/lake.sh` asks this script before it runs Lake.

`lake_inputs.py WORKSPACE NEXT [KEY=VALUE ...]` takes the `-K` options of the run. It reads the
lakefile of WORKSPACE and of every package of its lake-manifest.json (`lakefile.lean` or
`lakefile.toml`), finds the code each `lakefile.lean` runs while it is elaborated (`run_io`,
`#eval`, `run_cmd`, `run_elab`, `run_meta`, with the definitions of the file that it calls, but not
syntax quotations) and in that code the environment variables read by a plain string name
(`IO.getEnv "NAME"`, or `getEnv "NAME"` with `IO` opened) and the directories named from `__dir__`
with plain string parts, whose entries it lists at every depth. It writes the options, the hash of
every lakefile and those values to NEXT, and prints `-R` when they differ from
WORKSPACE/.lake/lake-inputs.json, which `scripts/lake.sh` replaces with NEXT after a run that
elaborated the lakefiles and succeeded. In that code it also recognizes the reads it cannot record:
a variable by a computed or escaped name, `IO.FS`, `IO.Process`, the working directory, the clock,
random numbers and a directory not named from `__dir__`. It names each on standard error, and every
run of that workspace then passes `-R`. A read hidden behind a definition of another module is not
seen. `scripts/checks/test_lake_inputs.py` tests it.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "checks"))
from dependency_audit import mask_comments_and_strings, package_directories  # noqa: E402

# The code a lakefile runs while Lake elaborates it.
ELABORATION_RE = re.compile(r"(?<![\w.])(?:run_io|#eval|run_cmd|run_elab|run_meta)\b")
# Reads of the environment that this script can record, and the reads of a directory that it records
# by the directory's entries. A bare `getEnv` followed by an argument is `IO.getEnv` opened; without
# one it is Lean's `getEnv`, the environment of declarations.
GETENV_RE = re.compile(r"(?<![\w.'])(IO\.)?getEnv\b")
DIRECTORY_RE = re.compile(r"\b__dir__\b")
DIRECTORY_READS_RE = re.compile(r"\b(?:readDir|isDir|pathExists|isFile)\b")
# Every other read of the environment: files, processes, the clock, random numbers, the working
# directory and the paths of the running executable.
OTHER_READS_RE = re.compile(
    r"\bIO\.(?:FS|Process|currentDir|appPath|appDir|getRandomBytes|rand|monoMsNow|monoNanosNow)\b"
    r"|\b(?:readFile|readBinFile|metadata|captureProc|runProc|testProc|evalLeanFile)\b")
STRING_RE = re.compile(r'\s*"((?:[^"\\\n]|\\.)*)"')
PATH_PART_RE = re.compile(r'\s*/\s*"((?:[^"\\\n]|\\.)*)"')
TOP_LEVEL_DEF_RE = re.compile(
    r"(?m)^(?:(?:private|protected|public|partial|unsafe|noncomputable|meta)\s+)*"
    r"(?:def|abbrev)\s+([^\s:({]+)")
TOP_LEVEL_RE = re.compile(r"(?m)^\S")
# Directories that a listing leaves out: Lake's and git's own.
UNLISTED = {".lake", ".git"}


def lakefiles(workspace: pathlib.Path) -> list[pathlib.Path]:
    """The lakefiles of `workspace` and of every package of its lake-manifest.json that is there
    (`package_directories`): the manifest's `configFile`, `lakefile.lean` and `lakefile.toml`."""
    found = [workspace / "lakefile.lean", workspace / "lakefile.toml"]
    for _, directory, package in package_directories(workspace) or []:
        configs = [package["configFile"]] if package.get("configFile") else []
        found += [directory / name for name in configs + ["lakefile.lean", "lakefile.toml"]]
    return sorted({path.resolve() for path in found if path.is_file()})


def without_quotations(code: str) -> str:
    """`code` with each syntax quotation `` `(…) `` blanked but its newlines: the code it builds
    runs when that syntax is elaborated or run, not where the quotation is."""
    out = list(code)
    start = code.find("`(")
    while start >= 0:
        depth, k = 0, start + 1
        while k < len(code):
            depth += {"(": 1, ")": -1}.get(code[k], 0)
            k += 1
            if depth == 0:
                break
        out[start:k] = [c if c == "\n" else " " for c in code[start:k]]
        start = code.find("`(", k)
    return "".join(out)


def regions(masked: str) -> list[tuple[int, int]]:
    """The spans of the code that runs while the lakefile `masked` (comments, strings and syntax
    quotations masked) is elaborated: from each `run_io`, `#eval`, `run_cmd`, `run_elab` or
    `run_meta` to the end of the last line after it that is indented more than the line it is on."""
    spans = []
    for m in ELABORATION_RE.finditer(masked):
        line_start = masked.rfind("\n", 0, m.start()) + 1
        first = masked[line_start:m.start()]
        indent = len(first) - len(first.lstrip(" "))
        end = masked.find("\n", m.end())
        while 0 <= end < len(masked):
            following = masked.find("\n", end + 1)
            line = masked[end + 1:following if following >= 0 else len(masked)]
            if line.strip() and len(line) - len(line.lstrip(" ")) <= indent:
                break
            end = following
        spans.append((m.start(), len(masked) if end < 0 else end))
    return spans


def listing(directory: pathlib.Path) -> str:
    """A digest of the entries under `directory`, at every depth, each with whether it is a
    directory and, for a link, whether what it links to exists; or of its absence."""
    if not directory.is_dir():
        return "absent" if not directory.exists() else "file"
    entries = []
    for parent, children, names in os.walk(directory):
        children[:] = sorted(c for c in children if c not in UNLISTED)
        relative = pathlib.Path(parent).relative_to(directory)
        for name in children + sorted(names):
            path = pathlib.Path(parent) / name
            kind = "directory" if name in children else "file"
            if path.is_symlink():
                kind += " link" if path.exists() else " broken link"
            entries.append(f"{relative / name}\0{kind}")
    return hashlib.sha256("\n".join(entries).encode()).hexdigest()


def definitions(masked: str) -> dict[str, tuple[int, int]]:
    """The span of the body of each top-level `def` or `abbrev` of the lakefile `masked`, by name:
    from the name to the next line that starts at the first column."""
    found = {}
    for m in TOP_LEVEL_DEF_RE.finditer(masked):
        following = TOP_LEVEL_RE.search(masked, masked.find("\n", m.end()) + 1)
        found[m.group(1)] = (m.end(), following.start() if following else len(masked))
    return found


def reached(masked: str, span: tuple[int, int],
            bodies: dict[str, tuple[int, int]]) -> list[tuple[int, int]]:
    """`span` and the bodies (`definitions`) of the definitions of the file that the code in it
    calls, directly or through one another."""
    spans, pending, seen = [span], [span], set()
    while pending:
        start, end = pending.pop()
        code = masked[start:end]
        for name, body in bodies.items():
            if name not in seen and re.search(rf"(?<![\w.']){re.escape(name)}(?![\w'])", code):
                seen.add(name)
                spans.append(body)
                pending.append(body)
    return spans


def inputs(path: pathlib.Path) -> tuple[dict[str, str | None], dict[str, str], list[str]]:
    """The environment variables and the directories that the lakefile `path` reads while it is
    elaborated, with their values, and the reads it makes in other ways, as messages. The code that
    runs at elaboration is each of its `regions` with the definitions of the file it calls
    (`reached`)."""
    text = path.read_text(encoding="utf-8")
    masked = without_quotations(mask_comments_and_strings(text))
    variables: dict[str, str | None] = {}
    directories: dict[str, str] = {}
    other: list[str] = []
    bodies = definitions(masked)
    for region in regions(masked):
        named: list[pathlib.Path] = []
        reads_directory = False
        for start, end in reached(masked, region, bodies):
            code = masked[start:end]
            line = text.count("\n", 0, start) + 1

            def flag(what: str) -> None:
                other.append(f"{path}:{line}: {what}")

            for m in GETENV_RE.finditer(code):
                literal = STRING_RE.match(text, start + m.end())
                argument = re.match(r"[ \t]*[\w(\"«]", text[start + m.end():start + m.end() + 80])
                if literal is not None and "\\" not in literal.group(1):
                    variables[literal.group(1)] = os.environ.get(literal.group(1))
                elif literal is not None:
                    flag("reads an environment variable whose name has an escape")
                elif m.group(1) or argument:
                    flag("reads an environment variable whose name is not a string literal")
            for m in DIRECTORY_RE.finditer(code):
                k, parts = start + m.end(), []
                while (step := PATH_PART_RE.match(text, k)) is not None:
                    parts.append(step.group(1))
                    k = step.end()
                if re.match(r"\s*/", text[k:k + 80]) or any("\\" in part for part in parts):
                    flag("names a directory from `__dir__` with a part that is not a plain string")
                named.append(path.parent.joinpath(*parts))
            reads_directory = reads_directory or DIRECTORY_READS_RE.search(code) is not None
            if m := OTHER_READS_RE.search(code):
                flag(f"reads its environment with `{m.group(0)}`")
        if reads_directory and not named:
            other.append(f"{path}:{text.count(chr(10), 0, region[0]) + 1}: reads a directory "
                         "that it does not name from `__dir__`")
        for directory in named if reads_directory else []:
            directories[str(directory)] = listing(directory)
    return variables, directories, other


def main() -> int:
    if len(sys.argv) < 3 or not all("=" in option for option in sys.argv[3:]):
        print(__doc__, file=sys.stderr)
        return 2
    workspace, following = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    # The `-K` options, the last value of each key, as Lake reads them.
    options = dict(option.split("=", 1) for option in sys.argv[3:])
    state: dict[str, dict] = {"options": options, "lakefiles": {}, "variables": {},
                              "directories": {}}
    others: list[str] = []
    for path in lakefiles(workspace):
        state["lakefiles"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.suffix != ".lean":
            continue  # a TOML configuration runs no code
        variables, directories, other = inputs(path)
        state["variables"].update(variables)
        state["directories"].update(directories)
        others += other
    for message in others:
        print(f"scripts/lake.sh: {message}, which Lake does not trace: it passes -R",
              file=sys.stderr)
    following.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    try:
        recorded = json.loads(
            (workspace / ".lake" / "lake-inputs.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        recorded = None
    if others or recorded != state:
        print("-R")
    return 0


if __name__ == "__main__":
    sys.exit(main())
