#!/usr/bin/env python3
"""Check that compiled code calls no definition that a `@[csimp]` theorem of TorchLean replaces.

A `@[csimp]` theorem `@f = @g` makes the code that Lean compiles where the theorem is in scope call
`g` in place of `f`. Code compiled where it is not, in a module that does not import the theorem
or in the theorem's own module before it, still calls `f`, the reference definition, which gives
the same values at the reference's cost. The check reads the C that Lean generated for every module
of the libraries' import closure that can reach a replaced definition, TorchLean's and its
dependencies' alike, and fails on each function that calls a replaced `f`, its boxed or
reduced-arity form or a copy specialized at a call site, outside C strings. It does not count the
code of `f` itself, the code of `f`'s own `g` (a fallback to `f` by design), the initializer of
`f`'s module, or the code of any other replaced definition, which runs only from a call of that
definition, itself reported. It does count a call in a closed term lifted out of a replaced
definition, which runs when its module loads, and in a lifted lambda that other code shares.

The theorems are those of the modules of the libraries, which Lean lists from its environment: the
check runs `lean` on a file that imports every module of the libraries whose source names `csimp`
in an attribute and prints each theorem's two definitions with their C symbols. The modules and
their imports come from the sources, those of other packages from the directories of
lake-manifest.json (`dependency_audit.package_directories`), read only for the packages that can
import a replaced definition's module. The C file of a module is the `ir` file beside the build
directory of the first entry of `LEAN_PATH` that has its `.olean`, so the check runs under Lake's
environment: `scripts/lake.sh lint` runs it once the libraries are built, and by hand
`scripts/lake.sh env python3 scripts/checks/csimp_calls.py`.

The fix for a finding is to declare the theorem where no caller can miss it, right after `g`, in
the module that defines `f` or in one that every caller imports, or to import its module where
`f` is called.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import dependency_audit as da

# An attribute list that names `csimp`, or an `attribute [csimp]` command, in masked source.
CSIMP_ATTRIBUTE_RE = re.compile(r"@\[[^\]]*\bcsimp\b[^\]]*\]|\battribute\s*\[[^\]]*\bcsimp\b")
# The query that lists the theorems: the theorem and its module, then the replaced definition,
# its module and its C symbol, then the replacement and its C symbol, tab-separated.
QUERY = """
open Lean in
#eval show CoreM Unit from do
  let env ← getEnv
  let moduleOf (name : Name) : Name :=
    (env.getModuleIdxFor? name).map (env.header.moduleNames[·.toNat]!) |>.getD .anonymous
  for (_, entry) in (Compiler.CSimp.ext.getState env).map.toList do
    IO.println s!"{entry.thmName}\\t{moduleOf entry.thmName}\\t{entry.fromDeclName}\\t\\
      {moduleOf entry.fromDeclName}\\t{getSymbolStem env entry.fromDeclName}\\t\\
      {entry.toDeclName}\\t{getSymbolStem env entry.toDeclName}"
"""
# The first line of a function definition in Lean's generated C, with its symbol. Every other line
# that starts a top-level declaration (a prototype, a closed term's variable) ends with `;`.
C_FUNCTION_RE = re.compile(
    rb"(?:LEAN_EXPORT |static )[A-Za-z_][A-Za-z0-9_ \t*]*?\b([A-Za-z_][A-Za-z0-9_]*)\([^;\n]*\)\{")
# Lean's names for the code of a definition `f` besides `f` itself: its boxed and reduced-arity
# forms and its copies specialized at a call site (`___at___…`). The lambdas and closed terms lifted
# out of them (`___lam__N`, `___closed__N`) are pieces of code that the compiler shares between
# definitions with the same body, so naming one is no call of `f`.
CODE_SUFFIXES = ("___redArg", "___boxed", "___redArg___boxed")
SPECIALIZED = "___at___"
FRAGMENTS = ("___lam__", "___closed__")
# What follows a name in C: a delimiter.
DELIMITERS = ("(", ")", ",", ";", " ")
IDENTIFIER_RE = re.compile(rb"[A-Za-z0-9_]*")


@dataclass(frozen=True)
class Replacement:
    """A `@[csimp]` theorem `@f = @g`: its name and module, `f` with its module and C symbol, and
    `g` with its C symbol."""

    theorem: str
    theorem_module: str
    replaced: str
    replaced_module: str
    replaced_symbol: str
    replacement: str
    replacement_symbol: str


@dataclass(frozen=True)
class Finding:
    """A function of the C of `module` that calls the replaced definition of `replacement`."""

    module: str
    function: str
    replacement: Replacement


def library_modules(root: pathlib.Path) -> dict[str, pathlib.Path]:
    """The modules of the libraries, by name, with their source files."""
    return {da.module_name(root, path): path for path in da.walk_library_sources(root)}


def header_edges(module: str, path: pathlib.Path) -> list[str]:
    """The modules that the header of the source `path` imports. Only the text before the module
    docstring is read, since imports come first."""
    text = path.read_text(encoding="utf-8")
    docstring = text.find("\n/-!")
    head = text if docstring < 0 else text[:docstring]
    edges, _ = da.header_imports(module, str(path), da.mask_comments_and_strings.__wrapped__(head))
    return [e.dst for e in edges]


def dependents(root: pathlib.Path, targets: set[str]) -> list[pathlib.Path]:
    """The source directories of the packages of lake-manifest.json that are among `targets` (by
    name), list one of them in their own lake-manifest.json or have none to read: those whose
    modules can import a module of `targets`."""
    found = []
    for name, directory, _ in da.package_directories(root) or []:
        try:
            listed = {str(p.get("name", "")).strip("«»") for p in json.loads(
                (directory / "lake-manifest.json").read_text(encoding="utf-8"))["packages"]}
        except (OSError, ValueError, KeyError):
            listed = None  # no manifest to read: the package may require one of `targets`
        if directory.is_dir() and (name in targets or listed is None or listed & targets):
            found.append(directory)
    return found


def import_graph(own: dict[str, pathlib.Path], packages: list[pathlib.Path]) \
        -> dict[str, list[str]]:
    """The imports of every module that the libraries reach through modules of the libraries and of
    the package directories `packages`. A module of no such directory has no entry."""
    graph: dict[str, list[str]] = {}
    pending = list(own)
    while pending:
        module = pending.pop()
        if module in graph:
            continue
        path = own.get(module)
        if path is None:
            relative = pathlib.Path(*module.split(".")).with_suffix(".lean")
            path = next((d / relative for d in packages if (d / relative).is_file()), None)
            if path is None:
                continue
        graph[module] = header_edges(module, path)
        pending.extend(d for d in graph[module] if d not in graph)
    return graph


def reaching(graph: dict[str, list[str]], targets: set[str]) -> set[str]:
    """The modules of `graph` that are in `targets` or import one of them, directly or not."""
    importers: dict[str, list[str]] = {}
    for module, imports in graph.items():
        for dst in imports:
            importers.setdefault(dst, []).append(module)
    found = set(targets) & set(graph)
    pending = list(found)
    while pending:
        for module in importers.get(pending.pop(), []):
            if module not in found:
                found.add(module)
                pending.append(module)
    return found


def replacements(own: dict[str, pathlib.Path]) -> list[Replacement]:
    """The `@[csimp]` theorems of the libraries, from Lean's environment after importing every
    module of the libraries whose masked source has a `csimp` attribute."""
    declaring = sorted(module for module, path in own.items()
                       if "csimp" in (text := path.read_text(encoding="utf-8"))
                       and CSIMP_ATTRIBUTE_RE.search(da.mask_comments_and_strings(text)))
    if not declaring:
        return []
    lean = shutil.which("lean")
    if lean is None:
        raise SystemExit("csimp_calls: `lean` is not on PATH; run it under `scripts/lake.sh env`")
    with tempfile.TemporaryDirectory() as directory:
        query = pathlib.Path(directory) / "CSimpCalls.lean"
        query.write_text("import Lean\n" + "".join(f"import {m}\n" for m in declaring) + QUERY,
                         encoding="utf-8")
        result = subprocess.run([lean, str(query)], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, cwd=directory)
    if result.returncode != 0:
        raise SystemExit(f"csimp_calls: the query of the @[csimp] theorems failed:\n"
                         f"{result.stdout[-4000:]}")
    found = []
    for line in result.stdout.splitlines():
        cells = line.split("\t")
        if len(cells) == 7 and cells[1] in own:
            found.append(Replacement(*cells))
    return sorted(found, key=lambda r: r.theorem)


def c_files(modules: set[str]) -> tuple[dict[str, pathlib.Path], list[str]]:
    """The generated C of each of `modules`, from the first entry of `LEAN_PATH` with its `.olean`
    (`<build>/lib/lean/A/B.olean` has `<build>/ir/A/B.c`), and the modules built without one. A
    module that no entry has is not built, so no code of it runs."""
    entries = [pathlib.Path(e) for e in os.environ.get("LEAN_PATH", "").split(os.pathsep) if e]
    if not entries:
        raise SystemExit("csimp_calls: LEAN_PATH is not set; run it under `scripts/lake.sh env` "
                         "(scripts/lake.sh lint does)")
    found: dict[str, pathlib.Path] = {}
    missing: list[str] = []
    for module in sorted(modules):
        relative = pathlib.Path(*module.split("."))
        entry = next((e for e in entries if (e / relative).with_suffix(".olean").is_file()), None)
        if entry is None:
            continue
        source = (entry.parent.parent / "ir" / relative).with_suffix(".c")
        if source.is_file():
            found[module] = source
        else:
            missing.append(module)
    return found, missing


def names_code_of(name: bytes, symbol: bytes) -> bool:
    """Whether the C name `name` is the symbol `symbol` of a definition or of its code: its boxed or
    reduced-arity form or a copy specialized at a call site, not a lifted lambda or closed term."""
    suffix = name[len(symbol):].decode()
    return name.startswith(symbol) and (
        suffix in ("",) + CODE_SUFFIXES
        or suffix.startswith(SPECIALIZED) and not any(f in suffix for f in FRAGMENTS))


def in_string(line: bytes, at: int) -> bool:
    """Whether the place `at` of the C `line` is inside a string literal."""
    inside, k = False, 0
    while k < at:
        if line[k] == 92 and inside:  # a backslash escapes the next character
            k += 2
            continue
        inside ^= line[k] == 34
        k += 1
    return inside


def named(line: bytes, symbols: dict[bytes, Replacement]) -> list[tuple[int, bytes]]:
    """The places in the C `line` that name a symbol of `symbols` or its code (`names_code_of`), as
    a whole word and outside string literals, with the symbol."""
    found = []
    for symbol in symbols:
        start = line.find(symbol)
        while start >= 0:
            name = IDENTIFIER_RE.match(line, start).group(0)
            before = line[start - 1:start]
            if (not (before.isalnum() or before == b"_") and names_code_of(name, symbol)
                    and not in_string(line, start)):
                found.append((start, symbol))
            start = line.find(symbol, start + len(name))
    return found


def lines_naming(paths: list[pathlib.Path], symbols: list[bytes]) \
        -> dict[pathlib.Path, list[tuple[int, bytes]]]:
    """The lines of the C files `paths` that name one of `symbols` followed by a delimiter, a code
    suffix or a specialization, by file, as (byte offset, the line), from `grep -F`, which reads
    the C much faster than Python does, or from Python where `grep` does not run."""
    words = [s + d.encode() for s in symbols
             for d in DELIMITERS + CODE_SUFFIXES[:2] + (SPECIALIZED,)]
    found: dict[pathlib.Path, list[tuple[int, bytes]]] = {}
    grep = shutil.which("grep")
    with tempfile.NamedTemporaryFile("wb", suffix=".txt") as patterns:
        patterns.write(b"\n".join(words) + b"\n")
        patterns.flush()
        for i in range(0, len(paths), 400):
            batch = paths[i:i + 400]
            result = None if grep is None else subprocess.run(
                [grep, "-HbF", "--null", "-f", patterns.name, "--", *map(str, batch)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if result is not None and result.returncode in (0, 1):
                for line in result.stdout.split(b"\n"):
                    path, _, rest = line.partition(b"\0")
                    offset, _, text = rest.partition(b":")
                    if offset:
                        found.setdefault(pathlib.Path(os.fsdecode(path)), []).append(
                            (int(offset), text))
                continue
            for path in batch:
                offset = 0
                for text in path.read_bytes().split(b"\n"):
                    if any(word in text for word in words):
                        found.setdefault(path, []).append((offset, text))
                    offset += len(text) + 1
    return found


def code_of(function: bytes, symbol: bytes, fragments: bool) -> bool:
    """Whether the C function `function` is code of the definition with the C symbol `symbol`: the
    definition, its boxed or reduced-arity form or a copy specialized at a call site, and with
    `fragments` also the lambdas and closed terms lifted out of them and its closed value
    (`_init_…`)."""
    if fragments:
        name = function.removeprefix(b"_init_")
        return name == symbol or name.startswith(symbol + b"___")
    return names_code_of(function, symbol)


def enclosing(data: bytes, at: int) -> bytes | None:
    """The symbol of the function of the C file `data` that the place `at` is in: the one whose
    header (`C_FUNCTION_RE`) is the last top-level line before it, `None` in a prototype or a
    variable."""
    head = max(data.rfind(b"\nLEAN_EXPORT ", 0, at), data.rfind(b"\nstatic ", 0, at)) + 1
    match = C_FUNCTION_RE.match(data, head)
    return None if match is None or match.end() > at else match.group(1)


def calls(data: bytes, lines: list[tuple[int, bytes]], symbols: dict[bytes, Replacement],
          module: str) -> list[tuple[str, Replacement]]:
    """The functions of the C file `data` of `module` that call a replaced definition `f`, each with
    its `Replacement`, once, from `lines` (byte offset, line) that name one (`symbols`, by C
    symbol). Not counted: the code of any replaced definition without its fragments (`code_of`),
    which runs only from a call of that definition, itself reported; the closed terms of `f`; the
    code of `f`'s own `g`; and the lines of the initializer of `f`'s module that set or keep `f`'s
    own value. A lambda lifted out of a replaced definition is counted here, and `check` keeps it
    only where other code shares it (`shared`)."""
    found: list[tuple[str, Replacement]] = []
    seen: set[tuple[bytes, bytes]] = set()
    for offset, text in lines:
        for start, symbol in named(text, symbols):
            function = enclosing(data, offset + start)
            if function is None:
                continue
            replacement = symbols[symbol]
            own_value = rb"\s*(?:%s\s*=|lean_mark_persistent\(%s\))" % (re.escape(symbol),
                                                                           re.escape(symbol))
            initializer = (function.startswith(b"initialize_")
                           and module == replacement.replaced_module
                           and re.match(own_value, text) is not None)
            if (any(code_of(function, other, fragments=False) for other in symbols)
                    or function.startswith(b"_init_") and code_of(function, symbol, fragments=True)
                    or code_of(function, replacement.replacement_symbol.encode(), fragments=True)
                    or initializer):
                continue
            if (function, symbol) not in seen:
                seen.add((function, symbol))
                found.append((function.decode(), replacement))
    return found


def lambda_owner(function: bytes, symbols: dict[bytes, Replacement]) -> bytes | None:
    """The C symbol of the replaced definition that `function` is a lambda lifted out of, if any:
    a name under its symbol that is neither its code (`names_code_of`) nor a closed term's
    initializer, which runs when the module loads."""
    if function.startswith(b"_init_"):
        return None
    return next((s for s in symbols
                 if function.startswith(s + b"___") and not names_code_of(function, s)), None)


def shared(lambdas: dict[bytes, bytes], paths: list[pathlib.Path],
           symbols: dict[bytes, Replacement]) -> set[bytes]:
    """The lambdas of `lambdas` (each with the C symbol of the definition it is lifted out of) that
    a function names, itself or its boxed form, in the C files `paths`, outside that definition's
    code (`code_of` with fragments) and outside the code of every replaced definition of `symbols`,
    which runs only from a call of it: the compiler shares a lifted lambda with other code of the
    same body, and through a shared one a replaced call can run without its definition."""
    found: set[bytes] = set()
    names = {name + suffix: name for name in lambdas for suffix in (b"", b"___boxed")}
    for path, lines in lines_naming(paths, sorted(names)).items():
        data = path.read_bytes()
        for offset, text in lines:
            for start, name in named(text, {n: n for n in names}):
                function = enclosing(data, offset + start)
                lam = names[name]
                if (function is not None and not code_of(function, lambdas[lam], fragments=True)
                        and not any(code_of(function, s, fragments=False) for s in symbols)):
                    found.add(lam)
    return found


def check(root: pathlib.Path) -> tuple[list[Replacement], list[Finding], int, list[str]]:
    """The theorems, the findings, the number of modules read and the modules without C."""
    own = library_modules(root)
    pairs = replacements(own)
    if not pairs:
        return [], [], 0, []
    targets = {p.replaced_module for p in pairs}
    homes = {name for name, directory, _ in da.package_directories(root) or []
             for module in targets
             if (directory / pathlib.Path(*module.split("."))).with_suffix(".lean").is_file()}
    graph = import_graph(own, dependents(root, homes))
    sources, missing = c_files(reaching(graph, targets))
    symbols = {p.replaced_symbol.encode(): p for p in pairs}
    findings: list[Finding] = []
    by_path = {path: module for module, path in sources.items()}
    for path, lines in sorted(lines_naming(sorted(by_path), sorted(symbols)).items()):
        for function, replacement in calls(path.read_bytes(), lines, symbols, by_path[path]):
            findings.append(Finding(by_path[path], function, replacement))
    # A call in a lambda lifted out of a replaced definition runs only through that definition
    # unless other code shares the lambda.
    lambdas = {f.function.encode(): owner for f in findings
               if (owner := lambda_owner(f.function.encode(), symbols)) is not None}
    if lambdas:
        reachable = shared(lambdas, sorted(by_path), symbols)
        findings = [f for f in findings
                    if f.function.encode() not in lambdas or f.function.encode() in reachable]
    return pairs, findings, len(sources), missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=pathlib.Path, default=da.REPO_ROOT,
                        help="the repository (default: this one)")
    args = parser.parse_args()
    pairs, findings, read, missing = check(args.root.resolve())
    for module in missing:
        print(f"ERROR: no generated C for `{module}` beside its build: build the libraries first")
    grouped: dict[tuple[str, str], list[Finding]] = {}
    for f in findings:
        grouped.setdefault((f.module, f.replacement.theorem), []).append(f)
    for (module, _), group in sorted(grouped.items()):
        r = group[0].replacement
        names = ", ".join(sorted(f.function for f in group)[:3])
        more = f" and {len(group) - 3} more" if len(group) > 3 else ""
        print(f"ERROR: the compiled code of `{module}` calls `{r.replaced}` ({names}{more}), "
              f"which `{r.theorem}` of `{r.theorem_module}` replaces by `{r.replacement}` where it "
              "is in scope: declare the theorem where every caller has it, or import it here")
    if missing or findings:
        return 1
    print(f"OK: no compiled code calls a definition that one of the {len(pairs)} @[csimp] "
          f"theorems of the libraries replaces ({read} modules read)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
