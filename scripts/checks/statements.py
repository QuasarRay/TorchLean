#!/usr/bin/env python3
"""Compare the statements of two trees, as `scripts/checks/Library.lean` dumps them.

    TORCHLEAN_STATEMENTS=$PWD/old.tsv scripts/lake.sh lint    # in a checkout of the first tree
    TORCHLEAN_STATEMENTS=$PWD/new.tsv scripts/lake.sh lint    # in a checkout of the second
    python3 scripts/checks/statements.py old.tsv new.tsv [--map MAP.tsv]... [--accept ACCEPT.tsv]...
        [--write-pins] [--duplicates]
    python3 scripts/checks/statements.py --duplicates DUMP.tsv

A dump has one line per public declaration of `TorchLean`, `TorchLeanExamples` and `TorchLeanTest`
that `Library.lean` lists, with five fields separated by tabs: the name, the kind (`theorem`, `def`,
`opaque`, `axiom`, `inductive`, `constructor` or `quot`), the module, the origin and the type. The
section on the statement dump in `Library.lean` says which declarations it lists and how it prints
their types: with full names and every implicit argument explicit, each instance argument as `_` and
each proof as `⋯`, and a type too large to print as `#digest:` and 16 hexadecimal digits. The origin
is `reserved` for a name that Lean reserves and adds when a proof first asks for it, such as the
equation lemma `f.eq_1` of a listed `f`; `=NAME` for a theorem whose statement, or a definition
whose type and value, are those of the earlier declaration NAME of the dump; and `-` otherwise.

Every declaration of the first dump must be in the second, of the same kind and with the same type,
unless an ACCEPT file lists it. A declaration in another module is reported (`moved`) and is no
failure: the check compares names and types, not modules. A reserved name that the second dump
lacks while it lists the name's owner is reported as `unrealized` and is no failure either, since
no module of the second tree asked for it.

MAP files (old name, new name, separated by a tab, one row per public declaration that a rename
moved) rename the names of the first dump, and the names inside its types: those with a dot whose
first component begins with an ASCII letter, `_` or an escape. A reserved name of the first dump
moves with its owner, and so does a name inside a type that Lean generates inside a declaration
(`f.match_1`, `f.proof_1`, `f._unary`, `f.eq_1`, `T.rec`, `T.casesOn`, `T.mk.injEq`). A row whose
two names end in `✝` renames a private declaration, which no dump lists, where a type of the first
dump names it (Lean prints it as `name✝`): a namespace rename moves the private declarations of the
namespace too. Such a row keeps the last component, moves a namespace that a public row moves, and
is the only row onto its name.

ACCEPT files list the declarations of the first dump that may be missing or changed: one deleted
because its old statement is proved from a kept one, or a change the maintainers accepted. A row is
the name, the reason, optionally the proof (the test that proves the old statement, or the decision
the change rests on, when the reason does not name it) and the pin, separated by tabs. The pin fixes
what was accepted: `deleted`, or `sha256:` and the SHA-256 of the kind and the normalized type that
the declaration has in the second dump; a third or fourth cell of that form is the pin. A row whose
pin does not match the second dump (a later change of an accepted declaration) fails, and so does a
row without a pin; `--write-pins` adds the missing pins to the rows in the files they belong to,
only when every other check passes. `--map` and `--accept` may each be given several times; a name
may have one row in all of them together. In every file, empty lines and lines that begin with `#`
are skipped.

`--duplicates` counts DUPTHM, the theorems whose origin names another theorem, and DUPDEF, the
definitions whose origin names another definition: the copies beyond the first of each group. With
one dump it prints every copy; with two it prints the copies of the second dump that were not copies
in the first, and fails when either count of the second dump is above the first's.

Two types are the same when they are equal once each run of whitespace outside string literals and
escapes is one space (none next to a literal or at either end) and each escape of an identifier
(`«as»`) is read unescaped: Lean escapes an identifier only where it is a token, and which words are
tokens depends on what the dump imports. Any other escape (`«b.c»`, `«1»`) stays as the dump wrote
it, so `A.«b.c»` (two components) and `A.b.c` (three) differ. Inside string literals nothing is
normalized or renamed, and a digest is compared as it is. The text is read without Lean's parser, so
a character literal holding a quote or a guillemet, and a name component that Lean prints unescaped
although it is no identifier (one holding `»`), are not read as Lean reads them, and a name without
a dot is not renamed inside types.

These are errors, and the check fails on them: a line that is not five nonempty fields, a name on
two lines of a dump, a malformed row, an ACCEPT row of four cells whose last is no pin, a MAP or
ACCEPT row whose name is not in the first dump, a MAP row of two names whose private marks differ,
and two MAP rows onto one new name or one onto a name that the first dump keeps. The check prints
the declarations missing, changed, moved, unrealized and added, and exits with status 1 on an error,
on a declaration missing or changed outside the ACCEPT files, on a row without a pin or with one the
second dump does not match, and, with `--duplicates`, on a count that grew.

The check compares the printed type of every listed declaration. It does not see the bodies of
definitions, proofs, private declarations or attributes, so a definition whose body changed changes
what a theorem about it says without changing the theorem's printed type. The equation lemmas that
some module asked for show part of such a change.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

DAGGER = '✝'
TOKEN = re.compile(r'("(?:[^"\\]|\\.)*")|«[^»]*»')
ESCAPED = re.compile(r'«([^»]*)»')
WHITESPACE = re.compile(r'\s+')
# A pin of an ACCEPT row.
PIN = re.compile(r'deleted|sha256:[0-9a-f]{64}')
# A name with a dot outside an escape, then an optional private mark; or an escape on its own.
NAME = re.compile(r"(?<![\w.'])((?:[A-Za-z_][\w'!?]*|«[^»]*»)(?:\.(?:[\w'!?]+|«[^»]*»))+)(✝?)"
                  r"|«[^»]*»")
# The name of a private declaration as a type prints it.
PRIVATE = re.compile(r"(?<![\w.'])((?:[A-Za-z_][\w'!?]*)(?:\.[\w'!?]+)+)✝")
# A component that Lean generates inside a declaration: an internal name, a matcher, an auxiliary
# proof, an equation or congruence lemma, an induction principle, or a construction of an inductive
# type or a constructor.
GENERATED = re.compile(
    r"_.*|(match|proof|eq|congr_eq|hcongr)_[0-9]+|eq_def|eq_unfold|congr_simp|"
    r"induct|induct_unfolding|mutual_induct|fun_cases|fun_cases_unfolding|"
    r"(below|ibelow|brecOn|binductionOn|rec|recOn|casesOn|noConfusion|noConfusionType|ctorIdx|"
    r"ctorElim|ctorElimType|injEq|inj|sizeOf_spec)(_[0-9]+)?")
ROOTS = ('TorchLean', 'TorchLeanExamples', 'TorchLeanTest')

errors: list[str] = []


def literals(t: str) -> list[str]:
    """`t` cut at its string literals: the text between them at even indices, the literals at odd
    ones. Literals and escapes are read in one pass from the left, so a quote inside an escape
    starts no literal."""
    parts, start = [], 0
    for m in TOKEN.finditer(t):
        if m.group(1) is not None:
            parts += [t[start:m.start()], m.group(1)]
            start = m.end()
    return parts + [t[start:]]


def letter_like(c: str) -> bool:
    """Lean's `isLetterLike` (`Init/Meta/Defs.lean`): Greek and Coptic letters but lambda, Pi and
    Sigma, the letter-like symbols and the other characters besides ASCII letters and `_` that may
    begin an identifier."""
    v = ord(c)
    return ((0x3b1 <= v <= 0x3c9 and v != 0x3bb)
            or (0x391 <= v <= 0x3a9 and v not in (0x3a0, 0x3a3))
            or 0x3ca <= v <= 0x3fb or 0x1f00 <= v <= 0x1ffe or 0x2100 <= v <= 0x214f
            or 0x1d49c <= v <= 0x1d59f or (0xc0 <= v <= 0xff and v not in (0xd7, 0xf7))
            or 0x100 <= v <= 0x17f)


def identifier(s: str) -> bool:
    """Whether `s` is an identifier by Lean's `isIdFirst` and `isIdRest`, a name component that the
    printer escapes only where it is a token: an ASCII letter, `_` or a letter-like character, then
    also ASCII digits, `'`, `!`, `?` and the subscripts of `isSubScriptAlnum`."""
    def first(c: str) -> bool:
        return 'a' <= c <= 'z' or 'A' <= c <= 'Z' or c == '_' or letter_like(c)

    def rest(c: str) -> bool:
        v = ord(c)
        return (first(c) or '0' <= c <= '9' or c in "'!?" or 0x2080 <= v <= 0x2089
                or 0x2090 <= v <= 0x209c or 0x1d62 <= v <= 0x1d6a or v == 0x2c7c)

    return bool(s) and first(s[0]) and all(map(rest, s[1:]))


def code(part: str) -> str:
    """A part of a type between string literals, normalized as `norm` says. An escape that stays as
    written begins and ends with a guillemet, so no run of whitespace crosses it."""
    out = []
    for i, piece in enumerate(ESCAPED.split(part)):
        if i % 2 == 0:
            out.append(WHITESPACE.sub(' ', piece))
        else:
            out.append(piece if identifier(piece) else f'«{piece}»')
    return ''.join(out).strip()


def norm(t: str) -> str:
    """`t` without the printer's layout and token escapes: each run of whitespace outside string
    literals and kept escapes is one space (none next to a literal or at either end), and each
    escape of an identifier is read unescaped. Any other escape is kept as the dump wrote it."""
    return ''.join(p if i % 2 else code(p) for i, p in enumerate(literals(t))).strip()


def read(path: Path) -> dict[str, tuple[str, str, str, str]]:
    """The declarations of a dump: name to kind, module, origin and normalized type."""
    rows: dict[str, tuple[str, str, str, str]] = {}
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            cells = line.rstrip('\n').split('\t', 4)
            if len(cells) != 5 or not all(cell.strip() for cell in cells):
                errors.append(f'{path}:{number}: expected five nonempty fields')
            elif cells[0] in rows:
                errors.append(f'{path}:{number}: {cells[0]} again')
            else:
                rows[cells[0]] = (cells[1], cells[2], cells[3], norm(cells[4]))
    if not rows:
        errors.append(f'{path}: no declarations')
    return rows


def table(paths: list[Path], widths: tuple[int, ...]) -> dict[str, tuple[list[str], Path]]:
    """The rows of the MAP or ACCEPT files `paths`, by their first cell, each with its file: rows of
    one of `widths` cells (empty cells at the end not counted), the first two nonempty."""
    rows: dict[str, tuple[list[str], Path]] = {}
    for path in paths:
        with path.open(encoding='utf-8') as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip() or line.startswith('#'):
                    continue
                cells = line.rstrip('\n').split('\t')
                while cells and not cells[-1].strip():
                    cells.pop()
                if len(cells) not in widths or not all(cell.strip() for cell in cells[:2]):
                    errors.append(f'{path}:{number}: malformed row')
                elif cells[0] in rows:
                    errors.append(f'{path}:{number}: a second row for {cells[0]} '
                                  f'(the first in {rows[cells[0]][1]})')
                else:
                    rows[cells[0]] = (cells[1:], path)
    return rows


def root(module: str) -> str:
    """The library of a module: the first component of its name."""
    return module.split('.', 1)[0]


def copies(dump: dict[str, tuple[str, str, str, str]], kind: str) -> dict[str, str]:
    """The declarations of `kind` whose origin names an earlier declaration, with that name."""
    return {name: origin[1:] for name, (k, _, origin, _) in dump.items()
            if k == kind and origin.startswith('=')}


def tally(found: dict[str, str], dump: dict[str, tuple[str, str, str, str]]) -> str:
    """A count of copies with its share in each library."""
    by_root = Counter(root(dump[name][1]) for name in found)
    shares = ', '.join(f'{r} {by_root[r]}' for r in ROOTS if by_root[r])
    return f'{len(found)}' + (f' ({shares})' if shares else '')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('dumps', type=Path, nargs='+', metavar='DUMP',
                        help='the first and the second dump, or one dump with --duplicates')
    parser.add_argument('--map', type=Path, action='append', default=[],
                        help='a file of renames (old name, new name); may be repeated')
    parser.add_argument('--accept', type=Path, action='append', default=[],
                        help='a file of accepted changes (name, reason, [proof,] pin); may be '
                             'repeated')
    parser.add_argument('--write-pins', action='store_true',
                        help='write the missing pins of the ACCEPT files when all else passes')
    parser.add_argument('--duplicates', action='store_true',
                        help='count the duplicate theorems (DUPTHM) and definitions (DUPDEF)')
    args = parser.parse_args()
    if len(args.dumps) == 1:
        if not args.duplicates or args.map or args.accept or args.write_pins:
            parser.error('one dump is read only with --duplicates alone')
        return duplicates_of(args.dumps[0])
    if len(args.dumps) != 2:
        parser.error('give two dumps, or one with --duplicates')
    if args.write_pins and not args.accept:
        parser.error('--write-pins needs --accept')
    return compare(args)


def duplicates_of(path: Path) -> int:
    """Print the copies of one dump and their counts."""
    dump = read(path)
    found = {'DUPTHM': copies(dump, 'theorem'), 'DUPDEF': copies(dump, 'def')}
    for e in errors:
        print(f'error\t{e}')
    for label, group in found.items():
        for name, first in sorted(group.items(), key=lambda item: (item[1], item[0])):
            print(f'{label.lower()}\t{name}\t{first}')
    print('; '.join(f'{label} {tally(group, dump)}' for label, group in found.items()),
          file=sys.stderr)
    return 1 if errors else 0


def compare(args: argparse.Namespace) -> int:
    """Compare two dumps as the module docstring says, and print what it finds."""
    old, new = read(args.dumps[0]), read(args.dumps[1])
    rename: dict[str, str] = {}
    private: dict[str, str] = {}
    for a, (cells, _) in table(args.map, (2,)).items():
        b = cells[0]
        if a.endswith(DAGGER) != b.endswith(DAGGER):
            errors.append(f'map: {a} and {b} differ in their private marks')
        elif a.endswith(DAGGER):
            private[a[:-1]] = b[:-1]
        else:
            rename[a] = b
    accept = table(args.accept, (2, 3, 4))
    for name, (cells, path) in accept.items():
        if len(cells) == 3 and not PIN.fullmatch(cells[2]):
            errors.append(f'{path}: the row of {name} ends in no pin')
    for label, names in (('map', rename), ('accept', accept)):
        for name in sorted(names.keys() - old.keys()):
            errors.append(f'{label}: {name} is not a declaration of {args.dumps[0]}')

    def target(name: str) -> str:
        """Where a declaration of the first dump goes: its MAP row, or for a reserved name, its
        owner's place."""
        if name in rename:
            return rename[name]
        owner, _, last = name.rpartition('.')
        if owner and old[name][2] == 'reserved' and owner in old:
            moved_owner = target(owner)
            if moved_owner != owner:
                return f'{moved_owner}.{last}'
        return name

    targets = {name: target(name) for name in old}
    onto: dict[str, list[str]] = {}
    for name, place in targets.items():
        onto.setdefault(place, []).append(name)
    for place, names in sorted(onto.items()):
        if len(names) > 1:
            errors.append(f'map: {", ".join(sorted(names))} all become {place}')

    # A private row is the image of a public rename: the same last component, in a namespace NS that
    # a public row moves to NS' (a row from `NS.y` to `NS'.y`). It must rename a private name that a
    # type of the first dump names, and no two private names may become one, nor one that such a
    # type names and that stays.
    old_private = {m.group(1) for _, _, _, ty in old.values() for m in PRIVATE.finditer(ty)}
    for a, b in sorted(private.items()):
        (na, _, la), (nb, _, lb) = a.rpartition('.'), b.rpartition('.')
        if la != lb or not na or not any(x.startswith(na + '.') and y == nb + x[len(na):]
                                         for x, y in rename.items()):
            errors.append(f'map: the private row {a}{DAGGER} -> {b}{DAGGER} is not the image of '
                          "a public row's namespace")
        if a not in old_private:
            errors.append(f'map: the private row {a}{DAGGER} renames no name of a type of '
                          f'{args.dumps[0]}')
        if b in old_private and b not in private:
            errors.append(f'map: the private row {a}{DAGGER} -> {b}{DAGGER} ends on a private name '
                          f'of {args.dumps[0]} that stays')
    for b in sorted(set(private.values())):
        sources = sorted(a for a, t in private.items() if t == b)
        if len(sources) > 1:
            errors.append(f'map: the private names {", ".join(x + DAGGER for x in sources)} all '
                          f'become {b}{DAGGER}')

    def lookup(n: str) -> str:
        """A name inside a type after the renames: its MAP row, or for a name that Lean generates
        inside a declaration (`GENERATED`), its declaration's row."""
        if n in rename:
            return rename[n]
        parts = n.split('.')
        for k in range(len(parts) - 1, 0, -1):
            prefix = '.'.join(parts[:k])
            if prefix in rename and GENERATED.fullmatch(parts[k]):
                return rename[prefix] + '.' + '.'.join(parts[k:])
        return n

    def renamed(m: re.Match[str]) -> str:
        """A name that `NAME` matched, after the renames (a private one, `name✝`, by its row
        only)."""
        if not m.group(1):
            return m.group(0)
        if m.group(2):
            return private.get(m.group(1), m.group(1)) + m.group(2)
        return lookup(m.group(1))

    def moved(t: str) -> str:
        """`t` with the names outside its string literals renamed. An escape that is not a
        component of a name with a dot is left as it is, and no name inside an escape is renamed."""
        return ''.join(p if i % 2 else NAME.sub(renamed, p) for i, p in enumerate(literals(t)))

    def pin(name: str) -> str:
        """What an accepted declaration is in the second dump: `deleted`, or the hash of its kind
        and type."""
        if name not in new:
            return 'deleted'
        kind, _, _, ty = new[name]
        return 'sha256:' + hashlib.sha256(f'{kind}\t{ty}'.encode()).hexdigest()

    missing, changed, relocated, unrealized, drifted = [], [], [], [], []
    unpinned: dict[str, str] = {}
    for name, (kind, module, origin, ty) in old.items():
        place = targets[name]
        if name in accept:
            cells = accept[name][0]
            if len(cells) < 2 or not PIN.fullmatch(cells[-1]):
                unpinned[name] = pin(place)
            elif cells[-1] != pin(place):
                drifted.append(name)
            continue
        if place not in new:
            owner = name.rpartition('.')[0]
            if origin == 'reserved' and targets.get(owner, owner) in new:
                unrealized.append(name)
            else:
                missing.append(name)
        elif new[place][0] != kind or new[place][3] != moved(ty):
            changed.append(name)
        elif new[place][1] != module:
            relocated.append(name)
    added = sorted(new.keys() - set(targets.values()))

    grown, counts, listing = [], [], []
    if args.duplicates:
        for label, kind in (('DUPTHM', 'theorem'), ('DUPDEF', 'def')):
            before, after = copies(old, kind), copies(new, kind)
            known = {targets[name] for name in before}
            counts.append(f'{label} {tally(before, old)} -> {tally(after, new)}')
            if len(after) > len(before):
                grown.append(label)
            listing += [f'{label.lower()}\t{name}\t{first}' for name, first in
                        sorted(after.items(), key=lambda item: (item[1], item[0]))
                        if name not in known]

    for e in errors:
        print(f'error\t{e}')
    for n in missing:
        print(f'missing\t{n}')
    for n in changed:
        print(f'changed\t{n}')
    for n in drifted:
        print(f'drifted\t{n}\t{pin(targets[n])}')
    for n in relocated:
        print(f'moved\t{n}\t{old[n][1]}\t{new[targets[n]][1]}')
    for n in unrealized:
        print(f'unrealized\t{n}')
    for n in added:
        print(f'added\t{n}')
    if unpinned and args.write_pins and not (errors or missing or changed or drifted or grown):
        for path in args.accept:
            lines = path.read_text(encoding='utf-8').split('\n')
            for k, line in enumerate(lines):
                cells = line.split('\t')
                while cells and not cells[-1].strip():
                    cells.pop()
                if line.strip() and not line.startswith('#') and cells[0] in unpinned \
                        and accept[cells[0]][1] == path:
                    lines[k] = '\t'.join(cells + [unpinned[cells[0]]])
            path.write_text('\n'.join(lines), encoding='utf-8')
        print(f'pinned {len(unpinned)} rows', file=sys.stderr)
        unpinned = {}
    for n, h in unpinned.items():
        print(f'unpinned\t{n}\t{h}')
    for line in listing:
        print(line)
    if counts:
        print('; '.join(counts), file=sys.stderr)
    renames = sum(1 for n in old if targets[n] != n)
    print(f'{len(old)} declarations, {renames} renamed; missing {len(missing)}, changed '
          f'{len(changed)}, accepted {sum(1 for n in old if n in accept)}, moved {len(relocated)}, '
          f'unrealized {len(unrealized)}, added {len(added)}; unpinned {len(unpinned)}, drifted '
          f'{len(drifted)}; errors {len(errors)}', file=sys.stderr)
    return 1 if errors or missing or changed or unpinned or drifted or grown else 0


if __name__ == '__main__':
    sys.exit(main())
