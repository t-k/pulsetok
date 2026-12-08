#!/usr/bin/env python3
"""Verify release version consistency across pyproject.toml, Python package, CMakeLists.txt, and CHANGELOG.md."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read_versions() -> tuple[str, str, str]:
    pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m_pyproj = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, re.MULTILINE)
    if m_pyproj is None:
        raise RuntimeError("Could not parse version from pyproject.toml")

    init_py = (ROOT / "python" / "pulsetok" / "__init__.py").read_text(encoding="utf-8")
    m_init = re.search(r'^__version__\s*=\s*"([^"]+)"', init_py, re.MULTILINE)
    if m_init is None:
        raise RuntimeError("Could not parse __version__ from python/pulsetok/__init__.py")

    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    m_cmake = re.search(r"project\(\s*pulsetok\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake)
    if m_cmake is None:
        raise RuntimeError("Could not parse VERSION from CMakeLists.txt")

    return m_pyproj.group(1), m_init.group(1), m_cmake.group(1)


def extract_changelog_section(version: str) -> str:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    pat = re.compile(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    m = pat.search(text)
    if m is None:
        raise RuntimeError(f"CHANGELOG.md has no '## [{version}]' section")
    body = m.group(1).strip()
    if not body:
        raise RuntimeError(f"CHANGELOG.md section '## [{version}]' is empty")
    return body + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="", help="Optional git tag (e.g. v0.2.0) to verify against package version")
    ap.add_argument("--write-notes", default="", help="Optional output path for extracted release notes")
    ap.add_argument("--print-version", action="store_true", help="Print verified version and exit")
    args = ap.parse_args()

    v_pyproj, v_init, v_cmake = read_versions()
    if not (v_pyproj == v_init == v_cmake):
        print(
            f"Version mismatch: pyproject.toml={v_pyproj}, __init__.py={v_init}, CMakeLists.txt={v_cmake}",
            file=sys.stderr,
        )
        return 1

    if args.tag:
        expected_tag = f"v{v_pyproj}"
        if args.tag != expected_tag:
            print(f"Tag mismatch: tag={args.tag!r} != expected {expected_tag!r}", file=sys.stderr)
            return 1

    notes = extract_changelog_section(v_pyproj)
    if not (ROOT / "LICENSE").is_file():
        print("LICENSE file missing at repository root", file=sys.stderr)
        return 1

    if args.write_notes:
        pathlib.Path(args.write_notes).write_text(notes, encoding="utf-8")

    if args.print_version:
        print(v_pyproj)
    else:
        print(f"Release version {v_pyproj} verified across pyproject.toml, __init__.py, CMakeLists.txt, LICENSE, and CHANGELOG.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
