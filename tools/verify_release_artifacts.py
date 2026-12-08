#!/usr/bin/env python3
"""Verify completeness, version/tag integrity, and archive contents of all PyPI and GitHub release artifacts."""

from __future__ import annotations

import argparse
import io
import pathlib
import sys
import tarfile
import tempfile
import zipfile

EXPECTED_CPYTHONS = ("cp39", "cp310", "cp311", "cp312", "cp313", "cp314")
NATIVE_TARGETS = (
    ("linux-x86_64", False),
    ("linux-aarch64", False),
    ("macos-arm64", False),
    ("macos-x86_64", False),
    ("windows-x86_64", True),
    ("windows-arm64", True),
)


def _list_archive_files(archive_path: pathlib.Path) -> set[str]:
    if archive_path.name.endswith(".tar.gz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            return {m.name.lstrip("./") for m in tf.getmembers() if m.isfile()}
    if archive_path.name.endswith((".zip", ".whl")):
        with zipfile.ZipFile(archive_path, "r") as zf:
            return {
                zi.filename.replace("\\", "/").lstrip("./")
                for zi in zf.infolist()
                if not zi.is_dir()
            }
    raise ValueError(f"Unsupported archive format: {archive_path}")


def verify_release_trees(version: str, pypi_dir: pathlib.Path, github_dir: pathlib.Path) -> None:
    if not pypi_dir.is_dir():
        raise AssertionError(f"Missing PyPI artifact directory: {pypi_dir}")
    if not github_dir.is_dir():
        raise AssertionError(f"Missing GitHub artifact directory: {github_dir}")

    pypi_files = sorted(p.name for p in pypi_dir.iterdir() if p.is_file())
    gh_files = sorted(p.name for p in github_dir.iterdir() if p.is_file())

    sdists = [f for f in pypi_files if f.endswith(".tar.gz")]
    wheels = [f for f in pypi_files if f.endswith(".whl")]
    if sdists != [f"pulsetok-{version}.tar.gz"]:
        raise AssertionError(f"Expected sdist ['pulsetok-{version}.tar.gz'], got {sdists}")
    if len(pypi_files) != len(sdists) + len(wheels):
        raise AssertionError(f"Unexpected non-wheel/sdist files in PyPI directory: {pypi_files}")

    # Verify sdist internal completeness
    sdist_members = _list_archive_files(pypi_dir / f"pulsetok-{version}.tar.gz")
    sdist_prefix = f"pulsetok-{version}/"
    for req in (
        "LICENSE",
        "CMakeLists.txt",
        "pyproject.toml",
        "setup.py",
        "native/include/pulsetok.h",
        "tools/pulsetok_pyext.c",
        "tools/ptok_cli.c",
        "test/test_main.c",
    ):
        if sdist_prefix + req not in sdist_members:
            raise AssertionError(f"Missing {sdist_prefix + req} inside sdist tarball")

    parsed_wheels: list[tuple[str, str, str]] = []
    for w in wheels:
        parts = w[:-4].split("-")
        if len(parts) != 5:
            raise AssertionError(f"Malformed wheel filename (expected 5 PEP 427 fields): {w}")
        dist_name, w_ver, py_tag, abi_tag, plat_tag = parts
        if dist_name != "pulsetok" or w_ver != version:
            raise AssertionError(
                f"Wheel distribution/version mismatch (expected pulsetok {version}): {w}"
            )
        w_members = _list_archive_files(pypi_dir / w)
        if f"pulsetok-{version}.dist-info/METADATA" not in w_members:
            raise AssertionError(f"Missing dist-info/METADATA inside wheel {w}")
        if "pulsetok/__init__.py" not in w_members:
            raise AssertionError(f"Missing pulsetok/__init__.py inside wheel {w}")
        if not any(
            m.startswith("pulsetok/_pulsetok_pyext.") and (m.endswith(".so") or m.endswith(".pyd"))
            for m in w_members
        ):
            raise AssertionError(f"Missing compiled _pulsetok_pyext extension inside wheel {w}")
        parsed_wheels.append((py_tag, abi_tag, plat_tag))

    for py in EXPECTED_CPYTHONS:
        checks = (
            ("manylinux_x86_64", lambda p, a, pl: p == py and a == py and "manylinux" in pl and "x86_64" in pl),
            ("manylinux_aarch64", lambda p, a, pl: p == py and a == py and "manylinux" in pl and "aarch64" in pl),
            ("musllinux_x86_64", lambda p, a, pl: p == py and a == py and "musllinux" in pl and "x86_64" in pl),
            ("musllinux_aarch64", lambda p, a, pl: p == py and a == py and "musllinux" in pl and "aarch64" in pl),
            ("macosx_arm64", lambda p, a, pl: p == py and a == py and "macosx" in pl and pl.endswith("_arm64")),
            ("macosx_x86_64", lambda p, a, pl: p == py and a == py and "macosx" in pl and pl.endswith("_x86_64")),
            ("win_amd64", lambda p, a, pl: p == py and a == py and pl == "win_amd64"),
            ("win_arm64", lambda p, a, pl: p == py and a == py and pl == "win_arm64"),
        )
        for label, pred in checks:
            if not any(pred(p, a, pl) for p, a, pl in parsed_wheels):
                raise AssertionError(f"Missing wheel for {py} on {label}")

    expected_gh = sorted(
        [
            "release_notes.md",
            f"pulsetok-amalgamation-v{version}.tar.gz",
            f"pulsetok-amalgamation-v{version}.zip",
            *[
                f"pulsetok-c11-v{version}-{tgt}.{'zip' if is_win else 'tar.gz'}"
                for tgt, is_win in NATIVE_TARGETS
            ],
        ]
    )
    if gh_files != expected_gh:
        raise AssertionError(f"GitHub artifact set mismatch: expected {expected_gh}, got {gh_files}")

    if (github_dir / "release_notes.md").stat().st_size == 0:
        raise AssertionError("release_notes.md is empty")

    for ext in ("tar.gz", "zip"):
        am = _list_archive_files(github_dir / f"pulsetok-amalgamation-v{version}.{ext}")
        prefix = f"pulsetok-amalgamation-v{version}/"
        for req in ("pulsetok.c", "pulsetok.h", "LICENSE", "README.md", "CHANGELOG.md", "VERIFICATION.md"):
            if prefix + req not in am:
                raise AssertionError(f"Missing {prefix + req} inside amalgamation .{ext}")

    for tgt, is_win in NATIVE_TARGETS:
        ext = "zip" if is_win else "tar.gz"
        members = _list_archive_files(github_dir / f"pulsetok-c11-v{version}-{tgt}.{ext}")
        prefix = f"pulsetok-c11-v{version}-{tgt}/"
        for req in ("include/pulsetok.h", "LICENSE", "README.md", "CHANGELOG.md", "VERIFICATION.md"):
            if prefix + req not in members:
                raise AssertionError(f"Missing {prefix + req} in native archive {tgt}")
        if is_win:
            if prefix + "bin/ptok_cli.exe" not in members:
                raise AssertionError(f"Missing bin/ptok_cli.exe in native archive {tgt}")
            if prefix + "bin/pulsetok.dll" not in members:
                raise AssertionError(f"Missing bin/pulsetok.dll in native archive {tgt}")
            if not any(m.startswith(prefix) and m.endswith("/pulsetok.lib") for m in members):
                raise AssertionError(f"Missing shared import library pulsetok.lib in {tgt}")
            if not any(m.startswith(prefix) and m.endswith("/pulsetok_static.lib") for m in members):
                raise AssertionError(f"Missing static archive pulsetok_static.lib in {tgt}")
        else:
            if prefix + "bin/ptok_cli" not in members:
                raise AssertionError(f"Missing bin/ptok_cli in native archive {tgt}")
            if not any(m.startswith(prefix) and m.endswith("/libpulsetok.a") for m in members):
                raise AssertionError(f"Missing static archive libpulsetok.a in {tgt}")
            shared_ext = ".dylib" if tgt.startswith("macos-") else ".so"
            if not any(m.startswith(prefix) and shared_ext in m for m in members):
                raise AssertionError(f"Missing shared library ({shared_ext}) in {tgt}")


def _write_tar_gz(path: pathlib.Path, files: list[str]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for rel in files:
            data = b"ok"
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def _write_zip(path: pathlib.Path, files: list[str]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for rel in files:
            zf.writestr(rel, b"ok")


def _run_self_test() -> None:
    ver = "0.2.0"
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        pypi_dir = root / "pypi"
        gh_dir = root / "gh"
        pypi_dir.mkdir()
        gh_dir.mkdir()

        _write_tar_gz(
            pypi_dir / f"pulsetok-{ver}.tar.gz",
            [
                f"pulsetok-{ver}/{r}"
                for r in (
                    "LICENSE",
                    "CMakeLists.txt",
                    "pyproject.toml",
                    "setup.py",
                    "native/include/pulsetok.h",
                    "tools/pulsetok_pyext.c",
                    "tools/ptok_cli.c",
                    "test/test_main.c",
                )
            ],
        )
        plat_tags = (
            ("manylinux_2_28_x86_64", ".so"),
            ("manylinux_2_28_aarch64", ".so"),
            ("musllinux_1_2_x86_64", ".so"),
            ("musllinux_1_2_aarch64", ".so"),
            ("macosx_11_0_arm64", ".so"),
            ("macosx_10_13_x86_64", ".so"),
            ("win_amd64", ".pyd"),
            ("win_arm64", ".pyd"),
        )
        for py in EXPECTED_CPYTHONS:
            for plat, ext in plat_tags:
                _write_zip(
                    pypi_dir / f"pulsetok-{ver}-{py}-{py}-{plat}.whl",
                    [
                        f"pulsetok-{ver}.dist-info/METADATA",
                        "pulsetok/__init__.py",
                        f"pulsetok/_pulsetok_pyext.{py}{ext}",
                    ],
                )

        (gh_dir / "release_notes.md").write_text("## [0.2.0]\n- ok\n", encoding="utf-8")
        am_files = [
            f"pulsetok-amalgamation-v{ver}/{r}"
            for r in ("pulsetok.c", "pulsetok.h", "LICENSE", "README.md", "CHANGELOG.md", "VERIFICATION.md")
        ]
        _write_tar_gz(gh_dir / f"pulsetok-amalgamation-v{ver}.tar.gz", am_files)
        _write_zip(gh_dir / f"pulsetok-amalgamation-v{ver}.zip", am_files)

        for tgt, is_win in NATIVE_TARGETS:
            p = f"pulsetok-c11-v{ver}-{tgt}/"
            common = [p + r for r in ("include/pulsetok.h", "LICENSE", "README.md", "CHANGELOG.md", "VERIFICATION.md")]
            if is_win:
                _write_zip(
                    gh_dir / f"pulsetok-c11-v{ver}-{tgt}.zip",
                    common + [p + "bin/ptok_cli.exe", p + "bin/pulsetok.dll", p + "lib/pulsetok.lib", p + "lib/pulsetok_static.lib"],
                )
            elif tgt.startswith("macos-"):
                _write_tar_gz(
                    gh_dir / f"pulsetok-c11-v{ver}-{tgt}.tar.gz",
                    common + [p + "bin/ptok_cli", p + "lib/libpulsetok.a", p + "lib/libpulsetok.0.dylib"],
                )
            else:
                _write_tar_gz(
                    gh_dir / f"pulsetok-c11-v{ver}-{tgt}.tar.gz",
                    common + [p + "bin/ptok_cli", p + "lib/libpulsetok.a", p + "lib/libpulsetok.so.0"],
                )

        # 1. Valid matrix passes
        verify_release_trees(ver, pypi_dir, gh_dir)

        # 2. Wrong-version wheel must be rejected
        rogue = pypi_dir / "pulsetok-0.1.9-cp312-cp312-win_amd64.whl"
        _write_zip(rogue, ["pulsetok-0.1.9.dist-info/METADATA", "pulsetok/__init__.py", "pulsetok/_pulsetok_pyext.pyd"])
        try:
            verify_release_trees(ver, pypi_dir, gh_dir)
            raise RuntimeError("Expected wrong-version wheel to fail validation")
        except AssertionError:
            pass
        finally:
            rogue.unlink()

        # 3. Native archive missing static lib must be rejected
        win_zip = gh_dir / f"pulsetok-c11-v{ver}-windows-arm64.zip"
        p = f"pulsetok-c11-v{ver}-windows-arm64/"
        _write_zip(
            win_zip,
            [p + "include/pulsetok.h", p + "LICENSE", p + "README.md", p + "CHANGELOG.md", p + "VERIFICATION.md", p + "bin/ptok_cli.exe", p + "bin/pulsetok.dll", p + "lib/pulsetok.lib"],
        )
        try:
            verify_release_trees(ver, pypi_dir, gh_dir)
            raise RuntimeError("Expected missing pulsetok_static.lib to fail validation")
        except AssertionError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", help="Expected package version (e.g. 0.2.0)")
    ap.add_argument("--pypi-dir", help="Directory containing downloaded PyPI sdist & wheels")
    ap.add_argument("--github-dir", help="Directory containing downloaded GitHub release bundles")
    ap.add_argument("--self-test", action="store_true", help="Run positive & negative self-tests")
    args = ap.parse_args()

    if args.self_test:
        _run_self_test()
        print("[verify-release-artifacts] self-test OK (positive + negative cases passed).")
        return 0

    if not args.version or not args.pypi_dir or not args.github_dir:
        ap.error("--version, --pypi-dir, and --github-dir are required unless --self-test is set")

    verify_release_trees(args.version, pathlib.Path(args.pypi_dir), pathlib.Path(args.github_dir))
    print(f"[verify-release-artifacts] OK: all PyPI & GitHub artifacts for v{args.version} verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
