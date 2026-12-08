#!/usr/bin/env python3
"""Verify completeness, CRC/stream integrity, version/tag exactness, and archive contents of all PyPI and GitHub release artifacts."""

from __future__ import annotations

import argparse
import io
import pathlib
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


def _inspect_archive_files(archive_path: pathlib.Path) -> dict[str, int]:
    """Verify full archive decompression & CRC integrity and return {member_path: byte_size}."""
    if archive_path.stat().st_size == 0:
        raise AssertionError(f"Empty archive file: {archive_path}")
    if archive_path.name.endswith(".tar.gz"):
        sizes: dict[str, int] = {}
        try:
            with tarfile.open(archive_path, "r:gz") as tf:
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        raise AssertionError(f"Unreadable member {m.name} in {archive_path}")
                    total = 0
                    while True:
                        chunk = fobj.read(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                    if total != m.size:
                        raise AssertionError(
                            f"Truncated member {m.name} in {archive_path} ({total} != {m.size})"
                        )
                    sizes[m.name.lstrip("./")] = total
        except (tarfile.TarError, OSError, EOFError) as exc:
            raise AssertionError(f"Corrupted tar.gz archive {archive_path}: {exc}") from exc
        return sizes

    if archive_path.name.endswith((".zip", ".whl")):
        sizes = {}
        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                bad_member = zf.testzip()
                if bad_member is not None:
                    raise AssertionError(
                        f"CRC-32 mismatch on member {bad_member} inside {archive_path}"
                    )
                for zi in zf.infolist():
                    if zi.is_dir():
                        continue
                    norm = zi.filename.replace("\\", "/").lstrip("./")
                    sizes[norm] = zi.file_size
        except (zipfile.BadZipFile, OSError, EOFError) as exc:
            raise AssertionError(f"Corrupted zip/wheel archive {archive_path}: {exc}") from exc
        return sizes

    raise ValueError(f"Unsupported archive format: {archive_path}")


def _require_nonempty(members: dict[str, int], key: str, ctx: str) -> None:
    sz = members.get(key)
    if sz is None:
        raise AssertionError(f"Missing {key} inside {ctx}")
    if sz <= 0:
        raise AssertionError(f"Empty required file {key} (0 bytes) inside {ctx}")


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

    sdist_name = f"pulsetok-{version}.tar.gz"
    sdist_members = _inspect_archive_files(pypi_dir / sdist_name)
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
        _require_nonempty(sdist_members, sdist_prefix + req, sdist_name)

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
        w_members = _inspect_archive_files(pypi_dir / w)
        _require_nonempty(w_members, f"pulsetok-{version}.dist-info/METADATA", w)
        _require_nonempty(w_members, "pulsetok/__init__.py", w)
        expected_ext_suffix = ".pyd" if plat_tag.startswith("win") else ".so"
        wrong_ext_suffix = ".so" if plat_tag.startswith("win") else ".pyd"
        if any(
            m.startswith("pulsetok/_pulsetok_pyext.") and m.endswith(wrong_ext_suffix)
            for m in w_members
        ):
            raise AssertionError(
                f"Wrong OS extension suffix ({wrong_ext_suffix}) packaged inside wheel {w}"
            )
        matching_exts = [
            (m, sz)
            for m, sz in w_members.items()
            if m.startswith("pulsetok/_pulsetok_pyext.") and m.endswith(expected_ext_suffix)
        ]
        if len(matching_exts) != 1 or matching_exts[0][1] <= 0:
            raise AssertionError(
                f"Expected exactly 1 non-empty _pulsetok_pyext*{expected_ext_suffix} inside wheel {w}"
            )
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
        am_name = f"pulsetok-amalgamation-v{version}.{ext}"
        am = _inspect_archive_files(github_dir / am_name)
        prefix = f"pulsetok-amalgamation-v{version}/"
        for req in ("pulsetok.c", "pulsetok.h", "LICENSE", "README.md", "CHANGELOG.md", "VERIFICATION.md"):
            _require_nonempty(am, prefix + req, am_name)

    for tgt, is_win in NATIVE_TARGETS:
        ext = "zip" if is_win else "tar.gz"
        arch_name = f"pulsetok-c11-v{version}-{tgt}.{ext}"
        members = _inspect_archive_files(github_dir / arch_name)
        prefix = f"pulsetok-c11-v{version}-{tgt}/"
        for req in ("include/pulsetok.h", "LICENSE", "README.md", "CHANGELOG.md", "VERIFICATION.md"):
            _require_nonempty(members, prefix + req, arch_name)

        lib_files = [
            (pathlib.PurePosixPath(m).name, sz)
            for m, sz in members.items()
            if m.startswith((prefix + "lib/", prefix + "lib64/"))
        ]
        if is_win:
            _require_nonempty(members, prefix + "bin/ptok_cli.exe", arch_name)
            _require_nonempty(members, prefix + "bin/pulsetok.dll", arch_name)
            if not any(name == "pulsetok.lib" and sz > 0 for name, sz in lib_files):
                raise AssertionError(f"Missing non-empty import library lib/pulsetok.lib in {arch_name}")
            if not any(name == "pulsetok_static.lib" and sz > 0 for name, sz in lib_files):
                raise AssertionError(
                    f"Missing non-empty static library lib/pulsetok_static.lib in {arch_name}"
                )
        else:
            _require_nonempty(members, prefix + "bin/ptok_cli", arch_name)
            if not any(name == "libpulsetok.a" and sz > 0 for name, sz in lib_files):
                raise AssertionError(f"Missing non-empty static library lib/libpulsetok.a in {arch_name}")
            if tgt.startswith("macos-"):
                has_shlib = any(
                    (name == "libpulsetok.dylib" or (name.startswith("libpulsetok.") and name.endswith(".dylib")))
                    and sz > 0
                    for name, sz in lib_files
                )
            else:
                has_shlib = any(
                    (name == "libpulsetok.so" or name.startswith("libpulsetok.so.")) and sz > 0
                    for name, sz in lib_files
                )
            if not has_shlib:
                raise AssertionError(f"Missing non-empty shared library libpulsetok in {arch_name}")


def _write_tar_gz(path: pathlib.Path, files: list[str]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for rel in files:
            data = b"verified-payload"
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def _write_zip(path: pathlib.Path, files: list[str]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            zf.writestr(rel, b"verified-payload-for-crc32")


def _expect_fail(label: str, fn) -> None:
    try:
        fn()
    except AssertionError:
        return
    raise RuntimeError(f"Expected validation failure for negative test case: {label}")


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

        def write_valid_native_bundles() -> None:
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

        write_valid_native_bundles()

        # 1. Valid matrix passes
        verify_release_trees(ver, pypi_dir, gh_dir)

        # 2. Wrong-version wheel must be rejected
        rogue = pypi_dir / "pulsetok-0.1.9-cp312-cp312-win_amd64.whl"
        _write_zip(rogue, ["pulsetok-0.1.9.dist-info/METADATA", "pulsetok/__init__.py", "pulsetok/_pulsetok_pyext.pyd"])
        try:
            _expect_fail("wrong-version wheel", lambda: verify_release_trees(ver, pypi_dir, gh_dir))
        finally:
            rogue.unlink()

        # 3. Windows wheel with .so instead of .pyd must be rejected
        win_whl = pypi_dir / f"pulsetok-{ver}-cp312-cp312-win_amd64.whl"
        saved_whl = win_whl.read_bytes()
        try:
            _write_zip(
                win_whl,
                [f"pulsetok-{ver}.dist-info/METADATA", "pulsetok/__init__.py", "pulsetok/_pulsetok_pyext.cp312.so"],
            )
            _expect_fail("windows wheel with .so", lambda: verify_release_trees(ver, pypi_dir, gh_dir))

            # 4. Corrupted wheel bytes (CRC mismatch) must be rejected
            ba = bytearray(saved_whl)
            idx = ba.find(b"pulsetok/__init__.py")
            assert idx > 40
            ba[35] ^= 0xFF
            win_whl.write_bytes(bytes(ba))
            _expect_fail("corrupted wheel payload/CRC", lambda: verify_release_trees(ver, pypi_dir, gh_dir))
        finally:
            win_whl.write_bytes(saved_whl)

        # 5. Linux archive replacing libpulsetok.so.0 with lib/unrelated.so.txt must be rejected
        lin_tgz = gh_dir / f"pulsetok-c11-v{ver}-linux-x86_64.tar.gz"
        lp = f"pulsetok-c11-v{ver}-linux-x86_64/"
        _write_tar_gz(
            lin_tgz,
            [
                lp + "include/pulsetok.h",
                lp + "LICENSE",
                lp + "README.md",
                lp + "CHANGELOG.md",
                lp + "VERIFICATION.md",
                lp + "bin/ptok_cli",
                lp + "lib/libpulsetok.a",
                lp + "lib/unrelated.so.txt",
            ],
        )
        _expect_fail("linux fake .so.txt", lambda: verify_release_trees(ver, pypi_dir, gh_dir))
        write_valid_native_bundles()

        # 6. Windows archive missing pulsetok_static.lib must be rejected
        win_zip = gh_dir / f"pulsetok-c11-v{ver}-windows-arm64.zip"
        wp = f"pulsetok-c11-v{ver}-windows-arm64/"
        _write_zip(
            win_zip,
            [
                wp + "include/pulsetok.h",
                wp + "LICENSE",
                wp + "README.md",
                wp + "CHANGELOG.md",
                wp + "VERIFICATION.md",
                wp + "bin/ptok_cli.exe",
                wp + "bin/pulsetok.dll",
                wp + "lib/pulsetok.lib",
            ],
        )
        _expect_fail("missing pulsetok_static.lib", lambda: verify_release_trees(ver, pypi_dir, gh_dir))
        write_valid_native_bundles()
        verify_release_trees(ver, pypi_dir, gh_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", help="Expected package version (e.g. 0.2.0)")
    ap.add_argument("--pypi-dir", help="Directory containing downloaded PyPI sdist & wheels")
    ap.add_argument("--github-dir", help="Directory containing downloaded GitHub release bundles")
    ap.add_argument("--self-test", action="store_true", help="Run positive & negative self-tests")
    args = ap.parse_args()

    if args.self_test:
        _run_self_test()
        print("[verify-release-artifacts] self-test OK (positive + 5 negative cases passed).")
        return 0

    if not args.version or not args.pypi_dir or not args.github_dir:
        ap.error("--version, --pypi-dir, and --github-dir are required unless --self-test is set")

    verify_release_trees(args.version, pathlib.Path(args.pypi_dir), pathlib.Path(args.github_dir))
    print(f"[verify-release-artifacts] OK: all PyPI & GitHub artifacts for v{args.version} verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
