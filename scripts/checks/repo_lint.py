#!/usr/bin/env python3
"""
TorchLean repo lints (project-specific).

The linter stays dependency-free so it can run in CI and locally.

Every finding is an error: the command prints each one and exits with status 1 if there is any.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.parse
from dataclasses import dataclass
from typing import Iterable

# Do not create the bytecode artifacts this command checks for.
sys.dont_write_bytecode = True
from dependency_audit import header_imports
from dependency_audit import mask_comments_and_strings as _mask_lean_comments_and_strings


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
LINT_SCOPE_SENTINEL = REPO_ROOT / "TorchLean/Verify/CROWN.lean"

# Prune these before descent, since filtering the yielded paths would walk everything below them.
SOURCE_EXCLUDED_DIR_NAMES = {
    ".git",
    ".lake",
    ".cache",
    ".venv",
    ".bundle",
    ".jekyll-cache",
    ".sass-cache",
    ".verso",
    ".pytest_cache",
    ".mypy_cache",
    "__pycache__",
    "node_modules",
    "_out",
    "_site",
    "vendor",
}

# These output paths have ordinary names that can also occur in authored source directories.
GENERATED_DOC_DIRS = {
    "home_page/docs",
    "home_page/blueprint/print",
    "home_page/blueprint/web",
}

# Axioms must be quarantined, named and documented, so that the trusted boundary stays visible.
# TorchLean has no custom axioms.
ALLOWED_AXIOMS: dict[str, set[str]] = {}

# Visibility and attributes do not change an axiom's contribution to the trusted boundary.
# Run this on masked Lean source so comments and string literals cannot create declarations. A
# match starts on the line of the declaration or of its first attribute, not on a blank line above.
AXIOM_DECL_RE = re.compile(
    r"^[ \t]*(?:@\[[^\]]*\]\s*)*"
    r"(?:(?:public|private|protected|noncomputable|unsafe)\s+)*"
    r"axiom\s+([^\s:({]+)",
    flags=re.MULTILINE,
)

# Documentation may mention producer-side environment variables only when the implementation hook
# exists in source, so guide text cannot advertise phantom integration flags.
DOCUMENTED_ENV_VAR_IMPLEMENTATIONS = {
    "ABCROWN_ARTIFACT_OUT": "scripts/verification/abcrown/export_leaf_artifact.py",
    "TORCHLEAN_PROFILE": "TorchLean/NN/Profiler/Run.lean",
}

TORCHLEAN_SOURCE_LINK_RE = re.compile(
    r"https://github\.com/lean-dojo/TorchLean/blob/main/([^\s\)\]`]+)"
)

DOCGEN_API_LINK_RE = re.compile(
    r"""(?:['"(])(/docs/[A-Za-z0-9_./-]+\.html(?:#[A-Za-z0-9_'.:-]+)?)"""
)

LOCAL_SOURCE_REF_RE = re.compile(
    r"`((?:TorchLean|TorchLeanExamples|TorchLeanTest|python|blueprint|home_page|scripts|csrc)"
    r"/[^`\s]+"
    r"\.(?:lean|md|py|json|sh|cu|c|h|yml|yaml))`"
)

LEAN_DOC_COMMENT_RE = re.compile(r"/-(?:!|-).*?-/", flags=re.DOTALL)
# A single backslash starts the delimiters that MD4Lean does not recognize.
# The negative lookbehind leaves TeX line breaks such as `\\[1ex]` alone.
DOCGEN_UNSUPPORTED_MATH_DELIMITER_RE = re.compile(r"(?<!\\)\\[\(\[]")
DOCGEN_DISPLAY_MATH_RE = re.compile(r"\$\$(.*?)\$\$", flags=re.DOTALL)
DOCGEN_MARKDOWN_LIST_IN_DISPLAY_MATH_RE = re.compile(
    r"^[ \t]*(?:[-+*]|\d+[.)])[ \t]+",
    flags=re.MULTILINE,
)
VERSO_TEX_IN_ORDINARY_CODE_RE = re.compile(
    r"(?<!\$)`[^`\n]*(?:\\[A-Za-z]+|_\{[^}`]+\})[^`\n]*`"
)
FORMALIZATION_MATH_IN_ORDINARY_CODE_RE = re.compile(
    r"(?<!\$)`[^`\n]*(?:\s[\^+*/<>]=?\s|≤|≥|±)[^`\n]*`"
)

NUMERICAL_EXAMPLE_BANNED_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\[[^\]\n]+\]!"),
        "runnable numerical examples should use bounded tensor indices or checked container lookup, "
        "not forced indexing.",
    ),
    (
        re.compile(r"\bunreachable!"),
        "runnable numerical examples should report invalid runtime input explicitly, not use "
        "`unreachable!`.",
    ),
]

# The tensor compiler's internal language uses Lean vectors for compiler indices and
# proof-recursive lists for syntax. The public numerical-container policies apply everywhere else.
TENSOR_COMPILER_PATHS = (
    "TorchLean/Tensor/Einops/",
    "TorchLean/Tensor/Native/",
    "TorchLean/Tensor/Rep/",
    "TorchLean/Tensor/Literal.lean",
    "TorchLean/Tensor/Promotion.lean",
    "TorchLean/Tensor/Rep.lean",
    "TorchLean/Tensor/Shape/Coord.lean",
    "TorchLean/Tensor/Storage.lean",
)
# Namespace components that name a role or stage instead of a concept.
ROLE_NAMESPACES = frozenset({"Internal", "Core", "Spec", "Proofs", "Impl", "Aux", "Helper", "Helpers", "Util",
                             "Utils"})

TENSOR_VECTOR_BOUNDARY_FILES = {
    "TorchLean/Tensor/Conversion.lean",
}

# A line of a Lean header that imports a module (`import`, `public import`, `meta import`, with or
# without `all`).
IMPORT_LINE_RE = re.compile(r"(?m)^[ \t]*(?:(?:public|meta)[ \t]+)*import\b.*$")


CONTRACT_GUARD_SOURCE_PATH_RE = re.compile(
    r"\.runtimeGuard\s+\"[^\"]*\.(?:c|cc|cpp|cu|cuh|h|hpp)\"",
)


# The source roots: the libraries under `TorchLean/`, the examples and the tests.
SOURCE_ROOTS = ("TorchLean", "TorchLeanExamples", "TorchLeanTest")

# Path-scoped rules name files and directories under these roots. A rule whose path matches no
# file passes vacuously, so `_check_rule_paths` fails on such a path.
RULE_PATH_RE = re.compile(
    r"(?:TorchLean|TorchLeanExamples|TorchLeanTest|languages)(?:/[^\s\"'`*?\[\]]*)?"
)

# `{src "path"}` and `{srcDir "path"}` (TorchLeanBlueprint/Roles.lean) link a file or a directory.
VERSO_SOURCE_ROLE_RE = re.compile(r'\{(src|srcDir)[ \t]+"((?:[^"\\\n]|\\.)*)"[ \t]*\}')
SITE_FIGURE_RE = re.compile(r"<figure\b.*?</figure>", flags=re.DOTALL)
SITE_IMAGE_RE = re.compile(r"<img\b|!\[[^\]\n]*\]\(")
SITE_CAPTION_RE = re.compile(r"<figcaption>\s*Figure (\d+)\.")


@dataclass(frozen=True)
class Finding:
    """One repository-lint error."""

    level: str  # always "ERROR", the prefix `render` prints
    path: pathlib.Path
    line: int | None
    col: int | None
    message: str

    def render(self) -> str:
        """Format the finding for terminal and CI output."""
        rel = self.path.relative_to(REPO_ROOT)
        if self.line is None:
            return f"{self.level}: {rel}: {self.message}"
        if self.col is None:
            return f"{self.level}: {rel}:{self.line}: {self.message}"
        return f"{self.level}: {rel}:{self.line}:{self.col}: {self.message}"


# Words banned in the code of every Lean file, each with its message, which may name a group of the
# match (`\1`). They are matched in the text with comments and strings masked (`banned_findings`);
# `test_repo_lint.py` tests each one.
BANNED_REGEXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bnative_decide\b"), "`native_decide` is banned in TorchLean."),
    (re.compile(r"\bsorry\b"), "`sorry` is banned in TorchLean sources."),
    (re.compile(r"\badmit\b"), "`admit` is banned in TorchLean sources."),
    (re.compile(r"\bsimp\s*\[\s*\*(\s*[,\]])"), "`simp [*]` is banned; prefer `simp [h₁, h₂]` or `simp (config := ...)` with explicit hypotheses."),
    (
        re.compile(r"\bset_option\s+maxHeartbeats\b"),
        "proof-level `maxHeartbeats` overrides are not allowed; split the declaration or isolate expensive normalization behind reusable lemmas.",
    ),
    (
        re.compile(r"^\s*public\s+import\s+Mathlib\.Tactic\b", flags=re.MULTILINE),
        "Do not `public import Mathlib.Tactic.*`; import the specific tactic modules you use (non-public).",
    ),
    (
        re.compile(r"^\s*import\s+Mathlib\.Tactic(?!\.)\b", flags=re.MULTILINE),
        "Do not `import Mathlib.Tactic` (umbrella import). Import the specific `Mathlib.Tactic.*` modules you use.",
    ),
    (re.compile(r"@\[\s*de" r"precated\b"), "`@[de" "precated]` is banned in TorchLean sources."),
    # Warning and visibility checks are part of the build contract, `linter.patternDefaults` and
    # `linter.all` among them. Do not hide them locally: fix the declaration or proof that emits the
    # diagnostic.
    (
        re.compile(r"set_option\s+linter\.([A-Za-z0-9_]+)\s+false(?:\s+in)?"),
        r"suppresses Lean linter `\1`; fix the diagnostic instead.",
    ),
]


def banned_findings(path: pathlib.Path, text: str, masked: str) -> list[Finding]:
    """The findings of `BANNED_REGEXES` in the Lean file `path` with text `text`, read in `masked`,
    the text with its comments and strings masked."""
    findings = []
    for rx, msg in BANNED_REGEXES:
        for m in rx.finditer(masked):
            line, col = _line_col(text, m.start())
            findings.append(Finding("ERROR", path, line, col, m.expand(msg)))
    return findings


def mask_lean(text: str) -> str:
    """The text of a Lean file with its comments, strings and Verso prose masked, positions kept."""
    return _mask_lean_comments_and_strings(_mask_verso_prose(text))


def _iter_lean_files() -> Iterable[pathlib.Path]:
    """Yield tracked and non-ignored project Lean sources without crawling build trees."""
    yield from _iter_project_files("*.lean")


def _iter_project_files(pattern: str) -> Iterable[pathlib.Path]:
    """Yield tracked and non-ignored project files matching a Git pathspec."""
    command = [
        "git",
        "ls-files",
        "--cached",
        "--others",
        "--exclude-standard",
        "-z",
        "--",
        pattern,
    ]
    try:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as error:
        raise RuntimeError("repo lint requires Git to enumerate project sources") from error
    except subprocess.CalledProcessError as error:
        message = error.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"failed to enumerate project sources with Git: {message}") from error

    for relative_bytes in result.stdout.split(b"\0"):
        if not relative_bytes:
            continue
        relative = pathlib.Path(relative_bytes.decode("utf-8", errors="surrogateescape"))
        if "_out" in relative.parts:
            continue
        path = REPO_ROOT / relative
        if path.is_file():
            yield path

# FloatLib owns the shared numerical library. The TorchLean adapters follow the same
# source-style rules as the rest of this repository.
MAX_LINE_LENGTH = 100


def _check_line_style(path: pathlib.Path, text: str, findings: list[Finding]) -> None:
    """Check the 100-column limit, except for single-line Verso directives."""
    for lineno, line in enumerate(text.split("\n"), start=1):
        # Verso block directives (`:::theorem "label" (lean := "...")`) must stay on one line, so
        # the column limit does not apply to them.
        if line.lstrip().startswith(":::"):
            continue
        if len(line) > MAX_LINE_LENGTH:
            findings.append(
                Finding("ERROR", path, lineno, MAX_LINE_LENGTH + 1,
                        f"line exceeds {MAX_LINE_LENGTH} characters; wrap it.")
            )


def _in_source_roots(path: pathlib.Path) -> bool:
    """Check whether `path` lies under one of the source roots."""

    return any(path.is_relative_to(REPO_ROOT / top) for top in SOURCE_ROOTS)


def _check_rule_paths(findings: list[Finding]) -> None:
    """Fail on a path in this file's rules (a string literal under `TorchLean/`,
    `TorchLeanExamples/`, `TorchLeanTest/` or `languages/`) that matches no project file, so a rule
    cannot pass vacuously after files move."""

    source = pathlib.Path(__file__).resolve()
    tree = ast.parse(source.read_text(encoding="utf-8"))
    files = [path.relative_to(REPO_ROOT).as_posix() for path in _iter_project_files("*")]
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        if RULE_PATH_RE.fullmatch(node.value) and not any(
            rel.startswith(node.value) for rel in files
        ):
            findings.append(
                Finding(
                    "ERROR",
                    source,
                    node.lineno,
                    node.col_offset + 1,
                    f"rule path `{node.value}` matches no file; update the rule or delete it.",
                )
            )


def _check_verso_source_roles(path: pathlib.Path, text: str, findings: list[Finding]) -> None:
    """Check that every `{src "…"}` names a file and every `{srcDir "…"}` a directory."""

    for m in VERSO_SOURCE_ROLE_RE.finditer(text):
        role, target = m.group(1), m.group(2)
        kind = "file" if role == "src" else "directory"
        resolved = REPO_ROOT / target
        if not (resolved.is_file() if role == "src" else resolved.is_dir()):
            line, col = _line_col(text, m.start())
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    line,
                    col,
                    f"dead `{{{role}}}` link: `{target}` is not a {kind} in this checkout.",
                )
            )


def _iter_source_files(
    root: pathlib.Path, suffix: str, *, exclude_dirs: Iterable[str] = ()
) -> Iterable[pathlib.Path]:
    """Yield authored files, including untracked sources, without entering generated trees."""

    excluded_names = SOURCE_EXCLUDED_DIR_NAMES | set(exclude_dirs)
    excluded_paths = {REPO_ROOT / relative for relative in GENERATED_DOC_DIRS}
    if root.name in excluded_names or root in excluded_paths:
        return
    for directory, directories, files in os.walk(root, topdown=True, followlinks=False):
        parent = pathlib.Path(directory)
        directories[:] = sorted(
            name for name in directories
            if name not in excluded_names and parent / name not in excluded_paths
        )
        for name in sorted(files):
            if name.endswith(suffix):
                yield parent / name


def _iter_authored_public_docs() -> Iterable[pathlib.Path]:
    """Yield maintained guide and website sources, excluding generated and vendored trees."""

    yield REPO_ROOT / "README.md"
    yield from (REPO_ROOT / "docs").glob("*.md")
    yield from _iter_source_files(REPO_ROOT / "home_page/blueprint/TorchLeanBlueprint", ".lean")
    yield from _iter_source_files(
        REPO_ROOT / "home_page", ".md", exclude_dirs={"blueprint", "docs"}
    )


def _iter_doc_paths() -> Iterable[pathlib.Path]:
    """Yield guide, website, blueprint, and source-local documentation for link checks."""

    yield from REPO_ROOT.glob("README.md")
    yield from (REPO_ROOT / "docs").glob("*.md")
    yield from _iter_source_files(REPO_ROOT / "home_page/blueprint", ".lean")
    for relative in (
        "home_page", "TorchLean", "TorchLeanExamples", "TorchLeanTest", "languages",
        "scripts",
    ):
        yield from _iter_source_files(REPO_ROOT / relative, ".md")


def _iter_generated_script_artifacts() -> Iterable[pathlib.Path]:
    """Yield generated files under `scripts/` (`__pycache__`, `.pyc`, `.pyo`, `.DS_Store`)."""

    scripts_dir = REPO_ROOT / "scripts"
    if not scripts_dir.exists():
        return
    for p in scripts_dir.rglob("*"):
        if "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"} or p.name == ".DS_Store":
            yield p


def _iter_script_files() -> Iterable[pathlib.Path]:
    """Yield every file on disk under `scripts/`, tracked or not."""

    scripts_dir = REPO_ROOT / "scripts"
    if not scripts_dir.exists():
        return
    for p in scripts_dir.rglob("*"):
        if p.is_file():
            yield p


def _is_executable(path: pathlib.Path) -> bool:
    """Return whether any executable bit is set for `path`."""

    return bool(path.stat().st_mode & 0o111)


def _has_shebang(text: str) -> bool:
    """Return whether `text` starts with a Unix shebang line."""

    return text.startswith("#!")


def _has_python_module_docstring(text: str) -> bool:
    """Return whether a Python script starts with a module docstring after an optional shebang."""

    lines = text.splitlines()
    if lines and lines[0].startswith("#!"):
        lines = lines[1:]
    body = "\n".join(lines).lstrip()
    return body.startswith(('"""', "'''"))


def _line_col(text: str, idx: int) -> tuple[int, int]:
    """Translate a string offset into 1-based line and column coordinates."""
    # 1-based (Lean-style).
    line = text.count("\n", 0, idx) + 1
    last_nl = text.rfind("\n", 0, idx)
    col = idx - last_nl
    return line, col


TORCHLEAN_HEADER = (
    "Copyright (c) 2026 TorchLean",
    "Released under MIT license as described in the file LICENSE.",
    "Authors: TorchLean Team",
)


def _has_torchlean_header(path: pathlib.Path, text: str) -> bool:
    """Check whether a source file under one of the source roots (`SOURCE_ROOTS`) carries the
    standard TorchLean header."""
    # TorchLean policy: library, example and test sources carry a consistent header at the top
    # of the file.
    if not _in_source_roots(path):
        return True
    head = text.splitlines()[:10]
    return all(line in head for line in TORCHLEAN_HEADER)


def _has_lean_module_docstring(text: str) -> bool:
    """Return whether a Lean source contains a module docstring (`/-! ... -/`)."""
    return "/-!" in text


def _mask_verso_prose(text: str) -> str:
    """Preserve Lean examples in a `#doc` body without treating its prose as Lean code."""

    doc = re.search(r"^#doc\b[^\n]*=>[ \t]*\n", text, flags=re.MULTILINE)
    if doc is None:
        return text
    out = [text[:doc.end()]]
    fence: str | None = None
    lean_block = False
    for line in text[doc.end():].splitlines(keepends=True):
        marker = re.match(r"^[ \t]*(`{3,}|~{3,})(.*?)[\r\n]*$", line)
        if marker is not None and fence is None:
            fence = marker.group(1)
            language = marker.group(2).strip().split()
            lean_block = not language or language[0] in {"lean", "leanTerm", "leanInit"}
        elif (
            marker is not None
            and fence is not None
            and marker.group(1)[0] == fence[0]
            and len(marker.group(1)) >= len(fence)
            and not marker.group(2).strip()
        ):
            fence = None
            lean_block = False
        elif lean_block:
            out.append(line)
            continue
        # Inline Lean roles also elaborate terms, so keep them for the banned-construct checks.
        masked = list(re.sub(r"[^\r\n]", " ", line))
        if fence is None:
            for role in re.finditer(r"\{lean(?:\s[^}\n]*)?\}(`+)(.*?)\1", line):
                start, end = role.span(2)
                masked[start:end] = line[start:end]
        out.append("".join(masked))
    return "".join(out)




def _check_local_source_refs(path: pathlib.Path, text: str, findings: list[Finding]) -> None:
    """Check backtick-quoted local source paths in authored docs/comments."""

    for m in LOCAL_SOURCE_REF_RE.finditer(text):
        raw_target = m.group(1).split("#", 1)[0]
        if any(marker in raw_target for marker in ("*", "<", ">", "...")):
            continue
        target = pathlib.Path(urllib.parse.unquote(raw_target))
        if target.is_absolute():
            continue
        if not (REPO_ROOT / target).exists():
            line, col = _line_col(text, m.start())
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    line,
                    col,
                    f"dead local source reference: `{raw_target}` does not exist in this checkout.",
                )
            )


def _check_docgen_api_links(path: pathlib.Path, text: str, findings: list[Finding]) -> None:
    """Check website links to generated API pages against the corresponding Lean source."""

    for m in DOCGEN_API_LINK_RE.finditer(text):
        url = urllib.parse.unquote(m.group(1))
        module_path = url.removeprefix("/docs/").split("#", 1)[0].removesuffix(".html")
        target = REPO_ROOT / f"{module_path}.lean"
        if not target.exists():
            line, col = _line_col(text, m.start())
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    line,
                    col,
                    f"dead generated API link: `/docs/{module_path}.html` has no `{module_path}.lean` source.",
                )
            )


def _check_lean_doc_math(path: pathlib.Path, text: str, findings: list[Finding]) -> None:
    """Reject documentation math that DocGen cannot pass intact to MathJax."""

    for comment in LEAN_DOC_COMMENT_RE.finditer(text):
        for match in DOCGEN_UNSUPPORTED_MATH_DELIMITER_RE.finditer(comment.group()):
            offset = comment.start() + match.start()
            line, col = _line_col(text, offset)
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    line,
                    col,
                    "DocGen does not preserve this math delimiter; use `$...$` or `$$...$$`.",
                )
            )
        for display in DOCGEN_DISPLAY_MATH_RE.finditer(comment.group()):
            for match in DOCGEN_MARKDOWN_LIST_IN_DISPLAY_MATH_RE.finditer(display.group(1)):
                offset = comment.start() + display.start(1) + match.start()
                line, col = _line_col(text, offset)
                findings.append(
                    Finding(
                        "ERROR",
                        path,
                        line,
                        col,
                        "a display-math line starts like a Markdown list item; move the operator "
                        "to the preceding TeX line so DocGen keeps the equation together.",
                    )
                )


def _check_verso_math_roles(path: pathlib.Path, text: str, findings: list[Finding]) -> None:
    """Catch mathematical TeX that would render as an ordinary monospace code span."""

    patterns = [VERSO_TEX_IN_ORDINARY_CODE_RE]
    if path.is_relative_to(REPO_ROOT / "home_page/blueprint/TorchLeanBlueprint/FormalizationMap"):
        patterns.append(FORMALIZATION_MATH_IN_ORDINARY_CODE_RE)
    for pattern in patterns:
        for match in pattern.finditer(text):
            line, col = _line_col(text, match.start())
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    line,
                    col,
                    "mathematical prose is in an ordinary code span; use a Verso `$` math role.",
                )
            )


def _check_backend_contract_refs(
    path: pathlib.Path,
    text: str,
    findings: list[Finding],
) -> None:
    """Reject native source paths used as backend runtime-guard labels."""

    for m in CONTRACT_GUARD_SOURCE_PATH_RE.finditer(text):
        line, col = _line_col(text, m.start())
        findings.append(
            Finding(
                "ERROR",
                path,
                line,
                col,
                "a runtime-guard label names the guard, not a native source path.",
            )
        )


def _check_python_native_decide(path: pathlib.Path, text: str, findings: list[Finding]) -> None:
    """Reject `native_decide` in a Python source, including in the Lean proofs it writes."""

    for m in re.finditer(r"\bnative_decide\b", text):
        line, col = _line_col(text, m.start())
        findings.append(
            Finding(
                "ERROR",
                path,
                line,
                col,
                "`native_decide` is banned in TorchLean, including in generated Lean proofs.",
            )
        )


def _check_site_figures(path: pathlib.Path, text: str, findings: list[Finding]) -> None:
    """Require each image of a website page to be a figure captioned `Figure N.` in page order."""

    figures = list(SITE_FIGURE_RE.finditer(text))
    for m in SITE_IMAGE_RE.finditer(text):
        if not any(f.start() <= m.start() < f.end() for f in figures):
            line, col = _line_col(text, m.start())
            findings.append(
                Finding("ERROR", path, line, col,
                        "put the image in a `<figure>` with a numbered `<figcaption>`.")
            )
    for number, m in enumerate(figures, start=1):
        caption = SITE_CAPTION_RE.search(m.group(0))
        if caption is None or int(caption.group(1)) != number:
            line, col = _line_col(text, m.start())
            findings.append(
                Finding("ERROR", path, line, col,
                        f"start this figure's `<figcaption>` with `Figure {number}.`.")
            )


# The headings of the trust ledger's reasons with their counts, and the figure of those counts, which
# scripts/figures.py draws with matplotlib and the lint only reads.
TRUST_LEDGER_PATH = "docs/TRUST_BOUNDARIES.md"
TRUST_FIGURE_PATH = "docs/figures/trust-ledger.svg"
TRUST_COUNT_RE = re.compile(r"^### `\w+` \((\d+)\)$", re.M)
TRUST_FIGURE_RE = re.compile(r"^!\[([^]]*)\]\(figures/trust-ledger\.svg\)", re.M)


def _check_trust_figure(findings: list[Finding]) -> None:
    """The figure of the trust ledger and its description give the counts of the ledger's headings,
    the largest first."""
    path = REPO_ROOT / TRUST_LEDGER_PATH
    text = path.read_text(encoding="utf-8")
    counts = sorted(map(int, TRUST_COUNT_RE.findall(text)), reverse=True)
    described = TRUST_FIGURE_RE.search(text)
    drawn = (REPO_ROOT / TRUST_FIGURE_PATH).read_text(encoding="utf-8")
    for place, numbers in (
            ("its description", re.findall(r"\b\d+\b", described.group(1)) if described else []),
            ("the figure", re.findall(r">(\d+)</text>", drawn))):
        if list(map(int, numbers)) != counts:
            findings.append(
                Finding("ERROR", path, None, None,
                        f"{TRUST_FIGURE_PATH}: {place} has the counts {numbers}, and the ledger "
                        f"{counts}: run scripts/figures.py and correct the description.")
            )


# `Op.cost` (TorchLean/Tensor/Op/Work.lean) has one arm per constructor of `Op`
# (TorchLean/Tensor/Op/Table.lean) and no wildcard, so that a new operator gets its own cost.
OP_TABLE_PATH = "TorchLean/Tensor/Op/Table.lean"
OP_WORK_PATH = "TorchLean/Tensor/Op/Work.lean"
OP_CTOR_RE = re.compile(r"^  \| ([a-zA-Z][A-Za-z0-9_']*)\b", flags=re.MULTILINE)
OP_COST_ARM_RE = re.compile(r"^  \| _, _, (\S+)", flags=re.MULTILINE)


def _check_op_cost_arms(findings: list[Finding]) -> None:
    """Fail unless the arms of `Op.cost` name exactly the constructors of `Op`, each once, and
    none is a wildcard or a variable."""
    table = REPO_ROOT / OP_TABLE_PATH
    work = REPO_ROOT / OP_WORK_PATH
    table_text = table.read_text(encoding="utf-8")
    work_text = work.read_text(encoding="utf-8")
    header = "inductive Op : List Port → List Port → Type where"
    if header not in table_text or "def Op.cost " not in work_text:
        findings.append(Finding("ERROR", work, None, None,
                                f"cannot find `inductive Op` in {OP_TABLE_PATH} or `Op.cost`."))
        return
    start = table_text.index(header)
    stop = table_text.find("\nnamespace Op\n", start)
    ctors = OP_CTOR_RE.findall(table_text[start:stop if stop >= 0 else None])
    start = work_text.index("def Op.cost ")
    stop = work_text.find("\n\n", start)
    stop = stop if stop >= 0 else len(work_text)
    arms = OP_COST_ARM_RE.findall(work_text[start:stop])
    names = []
    for arm in arms:
        if not re.fullmatch(r"\.[a-zA-Z][A-Za-z0-9_']*", arm):
            line, _ = _line_col(work_text, start + work_text[start:stop].index(f"| _, _, {arm}"))
            findings.append(Finding("ERROR", work, line, None,
                                    f"`Op.cost` arm `{arm}` is not a constructor; give every "
                                    "operator its own arm, without a wildcard."))
        else:
            names.append(arm[1:])
    missing = [c for c in ctors if c not in names]
    extra = sorted({n for n in names if n not in ctors or names.count(n) > 1})
    if missing or extra:
        findings.append(Finding("ERROR", work, None, None,
                                f"`Op.cost` must have one arm per constructor of `Op`: missing "
                                f"{missing}, unknown or repeated {extra}."))


# `formalization.yaml` describes the FloatLib dependency that `lake-manifest.json` pins.
FORMALIZATION_PATH = "formalization.yaml"
MANIFEST_PATH = "lake-manifest.json"
NUMERIC_DEPENDENCY_RE = re.compile(r"^numeric_dependency:\n((?:[ \t]+.*\n|[ \t]*\n)*)",
                                   re.MULTILINE)


def _check_floatlib_revision(findings: list[Finding]) -> None:
    """Fail unless the repository and revision of `numeric_dependency` in `formalization.yaml` are
    those of the `floatlib` package in `lake-manifest.json`."""
    manifest = REPO_ROOT / MANIFEST_PATH
    described = REPO_ROOT / FORMALIZATION_PATH
    try:
        packages = json.loads(manifest.read_text(encoding="utf-8"))["packages"]
        entry = next(p for p in packages if p.get("name") == "floatlib")
        pinned = {"repository": entry["url"], "revision": entry["rev"]}
    except (OSError, ValueError, KeyError, StopIteration) as e:
        findings.append(Finding("ERROR", manifest, None, None,
                                f"cannot read the floatlib package of the manifest: {e!r}"))
        return
    text = described.read_text(encoding="utf-8")
    block = NUMERIC_DEPENDENCY_RE.search(text)
    if block is None:
        findings.append(Finding("ERROR", described, None, None,
                                "cannot find the `numeric_dependency` block."))
        return
    for key, value in pinned.items():
        field = re.search(rf'^[ \t]+{key}:[ \t]*"([^"]*)"', block.group(1), re.MULTILINE)
        if field is None or field.group(1) != value:
            line = text.count("\n", 0, block.start(1) + (field.start() if field else 0)) + 1
            found = field.group(1) if field else "missing"
            findings.append(Finding("ERROR", described, line, None,
                                    f"`numeric_dependency.{key}` is {found!r}, but "
                                    f"{MANIFEST_PATH} pins floatlib at {value!r}."))


# `docs/MAP.md` has one table of the folders of each layer, under the heading of the layer.
MAP_PATH = "docs/MAP.md"
MAP_LAYER_RE = re.compile(r"^### `TorchLean/(\w+)`.*\n((?:(?!#).*\n)*)", re.MULTILINE)
MAP_ROW_RE = re.compile(r"^\| `(\w+)` \|", re.MULTILINE)


def _check_map(findings: list[Finding]) -> None:
    """Fail unless the tables of `docs/MAP.md` list exactly the folders of each layer of
    `TorchLean/`."""
    path = REPO_ROOT / MAP_PATH
    listed = [f"{layer}/{folder}" for layer, table in MAP_LAYER_RE.findall(
        path.read_text(encoding="utf-8")) for folder in MAP_ROW_RE.findall(table)]
    folders = {"/".join(f.relative_to(REPO_ROOT).parts[1:3])
               for f in _iter_lean_files()
               if f.relative_to(REPO_ROOT).parts[0] == "TorchLean"
               and len(f.relative_to(REPO_ROOT).parts) > 3}
    for folder in sorted(folders.symmetric_difference(listed)):
        problem = "has no row for" if folder in folders else "lists the missing folder"
        findings.append(Finding("ERROR", path, None, None, f"{problem} `TorchLean/{folder}`."))
    for folder in sorted({f for f in listed if listed.count(f) > 1}):
        findings.append(Finding("ERROR", path, None, None,
                                f"lists `TorchLean/{folder}` more than once."))


def lint_repo() -> list[Finding]:
    """Run TorchLean's repository hygiene checks and return all findings."""
    findings: list[Finding] = []
    if not LINT_SCOPE_SENTINEL.exists():
        findings.append(
            Finding(
                "ERROR",
                LINT_SCOPE_SENTINEL,
                None,
                None,
                "repo linter is not rooted at TorchLean; expected to see "
                "TorchLean/Verify/CROWN.lean.",
            )
        )

    _check_rule_paths(findings)
    _check_op_cost_arms(findings)
    _check_floatlib_revision(findings)
    _check_map(findings)

    for path in _iter_generated_script_artifacts():
        findings.append(
            Finding(
                "ERROR",
                path,
                None,
                None,
                "generated Python/cache artifact under `scripts/`; remove it from the source tree.",
            )
        )



    for env_var, rel_impl in DOCUMENTED_ENV_VAR_IMPLEMENTATIONS.items():
        docs_mention = False
        for path in _iter_authored_public_docs():
            try:
                if env_var in path.read_text(encoding="utf-8"):
                    docs_mention = True
                    break
            except OSError:
                continue
        if docs_mention:
            impl = REPO_ROOT / rel_impl
            try:
                impl_text = impl.read_text(encoding="utf-8")
            except OSError as e:
                findings.append(Finding("ERROR", impl, None, None, f"documented env var `{env_var}` has no readable implementation: {e}"))
                continue
            if env_var not in impl_text:
                findings.append(
                    Finding(
                        "ERROR",
                        impl,
                        None,
                        None,
                        f"documented env var `{env_var}` is not implemented in its declared producer helper.",
                    )
                )

    for path in _iter_doc_paths():
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if path.suffix != ".lean":
            _check_local_source_refs(path, text, findings)
            _check_docgen_api_links(path, text, findings)
        elif path.is_relative_to(REPO_ROOT / "home_page/blueprint/TorchLeanBlueprint"):
            _check_verso_math_roles(path, text, findings)
            _check_verso_source_roles(path, text, findings)
        for m in TORCHLEAN_SOURCE_LINK_RE.finditer(text):
            raw_target = m.group(1).split("#", 1)[0]
            target = urllib.parse.unquote(raw_target)
            if not (REPO_ROOT / target).exists():
                line, col = _line_col(text, m.start())
                findings.append(
                    Finding(
                        "ERROR",
                        path,
                        line,
                        col,
                        f"dead TorchLean source link: `{raw_target}` does not exist in this checkout.",
                    )
                )

    for path in _iter_script_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        except OSError as e:
            findings.append(Finding("ERROR", path, None, None, f"failed to read file: {e}"))
            continue

        if path.suffix in {".py", ".sh"}:
            has_shebang = _has_shebang(text)
            is_executable = _is_executable(path)
            if has_shebang and not is_executable:
                findings.append(
                    Finding("ERROR", path, 1, 1, "script has a shebang but is not executable.")
                )
            if is_executable and not has_shebang:
                findings.append(
                    Finding("ERROR", path, 1, 1, "executable script should start with a shebang.")
                )

        if path.suffix == ".py" and not _has_python_module_docstring(text):
            findings.append(
                Finding("ERROR", path, 1, 1, "Python scripts/helpers should start with a module docstring.")
            )


    for path in _iter_lean_files():
        try:
            raw = path.read_bytes()
        except OSError as e:
            findings.append(Finding("ERROR", path, None, None, f"failed to read file: {e}"))
            continue

        # Enforce LF-only line endings. CRLF and stray CR cause confusing diffs and occasional
        # parser weirdness.
        if b"\r" in raw:
            findings.append(Finding("ERROR", path, None, None, "contains CR (`\\r`) characters (use LF)."))
            continue

        text = raw.decode("utf-8", errors="replace")
        masked = mask_lean(text)
        rel = path.relative_to(REPO_ROOT).as_posix()
        _check_line_style(path, text, findings)
        _check_local_source_refs(path, text, findings)
        _check_lean_doc_math(path, text, findings)
        _check_backend_contract_refs(path, text, findings)

        # A declaration sits in a namespace block of its own namespace, and a name
        # that coincides with a root name is `protected`, so no source needs `_root_.`. A handler
        # that declares generated names elaborates them in the root namespace, so no source quotes
        # `_root_` either.
        for match in re.finditer(r"_root_\.|`_root_\b", masked):
            line, col = _line_col(text, match.start())
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    line,
                    col,
                    "Lean sources resolve and declare names without `_root_`: declare in a "
                    "namespace block of the name's namespace, make the shadowing declaration "
                    "`protected`, or elaborate generated commands in the root namespace.",
                )
            )
        # A namespace names a concept, never a role or stage.
        declared_types = set(re.findall(
            r"^[ \t]*(?:@\[[^\]]*\]\s*)?(?:(?:public|private|protected|noncomputable)\s+)*"
            r"(?:abbrev|def|structure|class|inductive)\s+([A-Za-z_][\w']*)\b", masked, re.M))
        for match in re.finditer(
            r"^[ \t]*(?:namespace|(?:(?:private|protected|noncomputable|partial|unsafe|public)\s+)*"
            r"(?:def|theorem|lemma|abbrev|instance|structure|class|inductive|opaque))\s+"
            r"([A-Za-z_][\w'?!.]*)", masked, re.M):
            parts = match.group(1).split(".")[:-1] if not match.group(0).lstrip().startswith("namespace") \
                else match.group(1).split(".")
            # The namespace of a type the file declares is that type's concept: `Core.fn` for a type
            # `Core`.
            bad = [part for part in parts if part in ROLE_NAMESPACES and part not in declared_types]
            if bad:
                line, col = _line_col(text, match.start(1))
                findings.append(
                    Finding(
                        "ERROR",
                        path,
                        line,
                        col,
                        f"namespace component `{bad[0]}` names a role or stage; put the declaration in "
                        "the namespace of its concept.",
                    )
                )

        if rel.startswith("TorchLeanExamples/Quickstart/"):
            quickstart_internals = [
                (re.compile(r"(?<![\w.'])(?:TorchLean\.)?Pack\b"),
                 "heterogeneous runtime packs"),
                (re.compile(r"(?<![\w.'])(?:TorchLean\.)?(?:Tape|Dual|TypedGraph)\b"),
                 "runtime autograd internals"),
                (re.compile(r"(?<![\w.'])(?:TorchLean\.)?IR\b"), "raw compiler IR"),
                (re.compile(r"\bTensor\.ofFn\b"), "proof-level tensor construction"),
                (re.compile(r"\bList\.finRange\b"), "bounded-index proof plumbing"),
            ]
            for pattern, description in quickstart_internals:
                for match in pattern.finditer(masked):
                    line, col = _line_col(text, match.start())
                    findings.append(
                        Finding(
                            "ERROR",
                            path,
                            line,
                            col,
                            f"quickstarts must use reader-facing APIs, not {description}; "
                            "move the internal demonstration to `DeepDives` or add a public wrapper.",
                        )
                    )

        runtime_example_prefixes = (
            "TorchLeanExamples/Quickstart/",
            "TorchLeanExamples/Data/",
            "TorchLeanExamples/Models/Supervised/",
            "TorchLeanExamples/Models/Vision/",
            "TorchLeanExamples/Models/Sequence/",
            "TorchLeanExamples/Models/Generative/",
            "TorchLeanExamples/Models/Operators/",
        )
        if rel.startswith(runtime_example_prefixes):
            for match in re.finditer(r"\bSpec\.", masked):
                line, col = _line_col(text, match.start())
                findings.append(
                    Finding(
                        "ERROR",
                        path,
                        line,
                        col,
                        "runtime-facing examples must call the public executable API, not `Spec`; "
                        "move proof-only material to a proof example or add a public operation.",
                    )
                )

        if rel.startswith("TorchLeanExamples/Models/"):
            prefixed_name_re = re.compile(
                r'\bdef\s+exeName\s*:\s*String\s*:=\s*"torchlean(?:\s|")'
            )
            for match in prefixed_name_re.finditer(text):
                line, col = _line_col(text, match.start())
                findings.append(
                    Finding(
                        "ERROR",
                        path,
                        line,
                        col,
                        "model examples store only their CLI subcommand in `exeName`; help text "
                        "adds `lake exe torchlean` at the rendering boundary.",
                    )
                )


        if rel.startswith("TorchLeanExamples/Models/") or rel == "TorchLean/NN/RL/CLI.lean":
            for match in re.finditer(r"\.drop\s+10\b", masked):
                line, col = _line_col(text, match.start())
                findings.append(
                    Finding(
                        "ERROR",
                        path,
                        line,
                        col,
                        "do not recover a CLI subcommand by stripping a fixed prefix; store the "
                        "subcommand directly.",
                    )
                )


        import_directives: dict[str, int] = {}
        # The header's imports as the dependency audit reads them, so an `import` in a Verso code
        # example below the header is not one of the module's.
        for edge in header_imports("", rel, masked)[0]:
            previous_line = import_directives.get(edge.directive)
            if previous_line is None:
                import_directives[edge.directive] = edge.line
            else:
                findings.append(
                    Finding(
                        "ERROR",
                        path,
                        edge.line,
                        edge.column,
                        f"duplicate import `{edge.dst}`; it was already imported on line "
                        f"{previous_line}.",
                    )
                )

        ownership_sensitive_cuda_modules = {
            "TorchLean/CUDA/LibTorch/Buffer.lean",
            "TorchLean/CUDA/LibTorch/Kernels.lean",
            "TorchLean/CUDA/LibTorch/ConvPool.lean",
        }
        if rel in ownership_sensitive_cuda_modules:
            unsafe_extern = re.compile(r"@\[(?![^\]]*\bnever_extract\b)[^\]]*\bextern\b[^\]]*\]")
            for m in unsafe_extern.finditer(masked):
                line, col = _line_col(text, m.start())
                findings.append(
                    Finding(
                        "ERROR",
                        path,
                        line,
                        col,
                        "CUDA buffer externs must use `never_extract`; these calls allocate, "
                        "observe, or mutate native resources and may not be commoned or deleted.",
                    )
                )

        if not _has_torchlean_header(path, text):
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    1,
                    1,
                    "missing TorchLean header in the first 10 lines (expected the lines `Copyright (c) 2026 TorchLean`, "
                    "`Released under MIT license as described in the file LICENSE.` and `Authors: TorchLean Team`).",
                )
            )

        if _in_source_roots(path) and not _has_lean_module_docstring(text):
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    1,
                    1,
                    "missing Lean module docstring (`/-! ... -/`); add purpose, main declarations, and import guidance.",
                )
            )

        # Line-level whitespace hygiene: Lean rejects tabs, and trailing whitespace is diff noise.
        for i, line in enumerate(text.splitlines(), start=1):
            if "\t" in line:
                col = line.find("\t") + 1
                findings.append(Finding("ERROR", path, i, col, "tab character found (use spaces)."))
            if line.endswith(" "):
                findings.append(Finding("ERROR", path, i, len(line), "trailing whitespace."))

        if _in_source_roots(path):
            fixed_vector_re = re.compile(r"\b(?:List\.)?Vector\b|#v\[")
            # An import names a module, not data: `import all Init.Data.Vector.OfFn` lets the kernel
            # read a core body. The masked text keeps every position, so columns stay exact.
            code = IMPORT_LINE_RE.sub(lambda m: " " * len(m.group(0)), masked)
            if (
                not rel.startswith(TENSOR_COMPILER_PATHS)
                and rel not in TENSOR_VECTOR_BOUNDARY_FILES
            ):
                for m in fixed_vector_re.finditer(code):
                    line, col = _line_col(text, m.start())
                    findings.append(
                        Finding(
                            "ERROR",
                            path,
                            line,
                            col,
                            "fixed-shape numerical data must use `TorchLean.Tensor`; use `Array` for "
                            "dynamic homogeneous storage.",
                        )
                    )


            dynamic_numeric_list_re = re.compile(
                r"\bList\s+(?:Float|Rat|Int|Bool|UInt8|UInt16|UInt32|UInt64)\b|"
                r"\bList\s*\(\s*(?:Probe|Sample\.Supervised|SomeLinear)\b|"
                r"\bIO\.Ref\s*\(\s*List\s+Nat\s*\)|"
                r"\bList\s+(?:TorchLean\.)?Backend\.(?:AcceptedKernel|Provider)\b|"
                r"\bhiddenDims\s*:\s*List\s+Nat\b"
            )
            # The safetensors JSON readers are specified on a list of bytes, where their round trips
            # are inductions, and run on a `ByteArray` (`Reader.agrees`): proof-recursive structure,
            # one `abbrev Bytes`; no runtime path holds a header in it. `List.bytesKey` is the number
            # whose digits are a list of bytes, by structural recursion, so that `decide +kernel`
            # evaluates `List.nodupKeys List.stringKey`: proof-recursive too.
            # Only those declarations are exempt, so a runtime list added to any of these files
            # later is still reported.
            proof_recursive_bytes = {
                "TorchLean/NN/Checkpoint/Safetensors/Json.lean": "abbrev Bytes :=",
                "TorchLean/Tensor/List/Nodup.lean": "def bytesKey : List UInt8 → Nat",
            }
            if not rel.startswith(TENSOR_COMPILER_PATHS):
                for m in dynamic_numeric_list_re.finditer(masked):
                    line, col = _line_col(text, m.start())
                    exempt = proof_recursive_bytes.get(rel)
                    if exempt and text.splitlines()[line - 1].lstrip().startswith(exempt):
                        continue
                    findings.append(
                        Finding(
                            "ERROR",
                            path,
                            line,
                            col,
                            "dynamic homogeneous numerical collections must use `Array`; reserve "
                            "`List` for type-level or proof-recursive structure.",
                        )
                    )

        findings.extend(banned_findings(path, text, masked))

        # The models of the zoo have no theorem and no library user. They keep the library's rules
        # for model APIs.
        is_shape_generic_public_api = rel.startswith((
            "TorchLean/NN/Models/", "TorchLean/NN/Builder/", "TorchLean/NN/Sequential/",
            "TorchLeanExamples/Zoo/",
        ))
        if is_shape_generic_public_api:
            for m in re.finditer(r"\bPNat\b", masked):
                line, col = _line_col(text, m.start())
                findings.append(
                    Finding(
                        "ERROR",
                        path,
                        line,
                        col,
                        "public tensor and model APIs use ordinary `Nat` dimensions and validate "
                        "positivity at construction time; do not expose proof-carrying `PNat` "
                        "configuration fields.",
                    )
                )
            for m in re.finditer(r"\bList\s+Nat\b", masked):
                line_start = masked.rfind("\n", 0, m.start()) + 1
                binder = masked[line_start:m.start()]
                # a coordinate is the list `Tensor.get?` takes, no geometry
                if re.search(r"\b(?:hiddenWidths|modelWidths|coordinates?|coordinatePrefix)\s*:\s*$"
                             r"|\bTensor\.to coordinate \($", binder):
                    continue
                line, col = _line_col(text, m.start())
                findings.append(
                    Finding(
                        "ERROR",
                        path,
                        line,
                        col,
                        "public tensor and model geometry must use `Shape` for static "
                        "shape indices or `Tensor Nat [d]` for computed geometry, not `List Nat`; "
                        "ordinary lists are reserved for explicitly named recursive architecture "
                        "plans named `hiddenWidths` or `modelWidths` and for coordinates.",
                    )
                )

        # The zoo's model definitions follow the library's rules, not those of runnable examples.
        if (rel.endswith(".lean") and rel.startswith("TorchLeanExamples/")
                and not rel.startswith("TorchLeanExamples/Zoo/")):
            for rx, msg in NUMERICAL_EXAMPLE_BANNED_PATTERNS:
                for m in rx.finditer(masked):
                    line, col = _line_col(text, m.start())
                    findings.append(Finding("ERROR", path, line, col, msg))

        # Axioms must be quarantined and listed by name in `ALLOWED_AXIOMS`.
        allowed_axiom_names = ALLOWED_AXIOMS.get(rel, set())
        for m in AXIOM_DECL_RE.finditer(masked):
            axiom_name = m.group(1)
            if axiom_name not in allowed_axiom_names:
                line, col = _line_col(text, m.start())
                findings.append(
                    Finding(
                        "ERROR",
                        path,
                        line,
                        col,
                        f"axiom `{axiom_name}` is not allowlisted; quarantine and document trusted axioms.",
                    )
                )

        # A `nolint` attribute, first in its list or not, is accepted only with its reason: a line
        # comment directly above the line that holds it, as in Mathlib. The exceptions are a
        # linter that misreads a declaration and a declaration that Lean generates.
        nolint_re = re.compile(r"(?:@\[|attribute\s+\[)[^\]\n]*\bnolint\b")
        source_lines = text.split("\n")
        for m in nolint_re.finditer(masked):
            line, col = _line_col(text, m.start())
            above = source_lines[line - 2].strip() if line >= 2 else ""
            if above.startswith("--"):
                continue
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    line,
                    col,
                    "suppresses a Lean linter with `nolint` and no reason: fix the diagnostic, or say "
                    "in a line comment directly above why the linter is wrong here.",
                )
            )

        private_compat_re = re.compile(r"\bbackward\.privateInPublic(?:\.warn)?\b")
        for m in private_compat_re.finditer(masked):
            line, col = _line_col(text, m.start())
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    line,
                    col,
                    "overrides Lean's strict private-in-public boundary; remove the override.",
                )
            )

        hidden_warning_re = re.compile(
            r"(?:set_option\s+warningAsError\s+false|"
            r"⟨\s*`warningAsError\s*,\s*false\s*⟩)"
        )
        for m in hidden_warning_re.finditer(masked):
            line, col = _line_col(text, m.start())
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    line,
                    col,
                    "disables warnings-as-errors; keep compiler warnings visible and fix them.",
                )
            )

    # Python generators write Lean proofs that Lean checks later, so the same ban covers them.
    for path in _iter_project_files("*.py"):
        if path == pathlib.Path(__file__).resolve():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            findings.append(Finding("ERROR", path, None, None, f"failed to read file: {e}"))
            continue
        _check_python_native_decide(path, text, findings)

    _check_trust_figure(findings)

    site = _iter_source_files(REPO_ROOT / "home_page", ".md", exclude_dirs={"blueprint", "docs"})
    for path in site:
        _check_site_figures(path, path.read_text(encoding="utf-8"), findings)

    return findings


def main() -> int:
    """Print every finding of `lint_repo`. Return 1 if there is any, else 0."""
    ap = argparse.ArgumentParser(description="TorchLean repo lints (project policies).")
    ap.parse_args()

    findings = lint_repo()
    for f in findings:
        print(f.render())

    if findings:
        print(f"\nFAILED: {len(findings)} error(s).")
        return 1

    print("OK: no issues found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
