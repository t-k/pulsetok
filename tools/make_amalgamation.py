#!/usr/bin/env python3
"""Generate SQLite-style single-file C11 amalgamation (`pulsetok.c` + `pulsetok.h`)."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

INTERNAL_HEADERS = {
    "pulsetok.h",
    "ptok_plat.h",
    "pal.h",
    "ptok_krml_runtime.h",
    "PtokWire.h",
    "ptok_internal.h",
    "ptok_simd.h",
    "ptok_ucat_table.h",
    "ptok_unorm_table.h",
}

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"\s*$')
PRAGMA_ONCE_RE = re.compile(r"^\s*#\s*pragma\s+once\s*$")


def read_stripped_section(rel_path: str, inline_table_map: dict[str, str]) -> str:
    src_path = ROOT / rel_path
    lines = src_path.read_text(encoding="utf-8").splitlines()
    out: list[str] = [
        f"/* ==================== BEGIN {rel_path} ==================== */",
    ]
    for line in lines:
        if PRAGMA_ONCE_RE.match(line) is not None:
            out.append("/* [amalgamated] #pragma once */")
            continue
        m = INCLUDE_RE.match(line)
        if m is not None:
            inc_name = pathlib.Path(m.group(1)).name
            if inc_name in inline_table_map:
                # Table users share the same preprocessor guard in the combined source.
                out.append(read_stripped_section(inline_table_map.pop(inc_name), {}))
                continue
            if inc_name in INTERNAL_HEADERS:
                out.append(f"/* [amalgamated] {line.strip()} */")
                continue
        out.append(line)
    out.append(f"/* ==================== END {rel_path} ==================== */\n")
    return "\n".join(out)


def build_amalgamation(out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pub_hdr_src = ROOT / "native" / "include" / "pulsetok.h"
    out_hdr = out_dir / "pulsetok.h"
    out_c = out_dir / "pulsetok.c"

    shutil.copyfile(pub_hdr_src, out_hdr)

    inline_tables = {
        "ptok_ucat_table.h": "native/src/ptok_ucat_table.h",
        "ptok_unorm_table.h": "native/src/ptok_unorm_table.h",
    }

    ordered_headers = [
        "native/runtime/ptok_plat.h",
        "native/runtime/pal.h",
        "native/runtime/ptok_krml_runtime.h",
        "native/generated/PtokWire.h",
        "native/src/ptok_internal.h",
    ]
    ordered_sources = [
        "native/generated/PtokWire.c",
        "native/src/ptok_utf8_ucat.c",
        "native/src/ptok_pretok.c",
        "native/src/ptok_unorm.c",
        "native/src/ptok_vocab.c",
        "native/src/ptok_unigram.c",
        "native/src/ptok_hf_json.c",
        "native/src/ptok_bpe.c",
    ]

    parts: list[str] = [
        "/*\n"
        " * pulsetok.c — Single-file C11 amalgamation of pulsetok.\n"
        " * Zero external dependencies beyond a standard C11 compiler + libc (and -pthread on POSIX).\n"
        " * License: MIT\n"
        " */\n",
        '#include "pulsetok.h"\n',
        "#if defined(__clang__) || defined(__GNUC__)\n"
        "#pragma GCC diagnostic push\n"
        '#pragma GCC diagnostic ignored "-Wunused-function"\n'
        "#endif\n",
    ]
    for h in ordered_headers:
        parts.append(read_stripped_section(h, inline_tables))

    parts.append("#ifndef C2PULSE")
    parts.append(read_stripped_section("native/runtime/ptok_simd.h", inline_tables))
    parts.append("#endif\n")
    parts.append(
        "#if defined(__clang__) || defined(__GNUC__)\n"
        "#pragma GCC diagnostic pop\n"
        "#endif\n"
    )

    for c in ordered_sources:
        parts.append(read_stripped_section(c, inline_tables))

    out_c.write_text("\n".join(parts), encoding="utf-8")
    return out_hdr, out_c


def _find_windows_vcvarsall() -> tuple[pathlib.Path, str] | None:
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = pathlib.Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    res = subprocess.run(
        [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
        capture_output=True,
        text=True,
        check=False,
    )
    inst = res.stdout.strip().splitlines()
    if res.returncode != 0 or not inst:
        return None
    vcvars = pathlib.Path(inst[0].strip()) / "VC" / "Auxiliary" / "Build" / "vcvarsall.bat"
    if not vcvars.is_file():
        return None
    mach = platform.machine().lower()
    arch = "arm64" if mach in ("arm64", "aarch64") else "x64"
    return vcvars, arch


def _load_msvc_env(td_p: pathlib.Path, vcvars: pathlib.Path, arch: str) -> tuple[str, dict[str, str]]:
    cmd_script = td_p / "dump_msvc_env.cmd"
    cmd_encoding = "mbcs" if sys.platform == "win32" else "utf-8"
    cmd_script.write_text(
        "@echo off\r\n"
        f'call "{vcvars}" {arch} >nul\r\n'
        "if errorlevel 1 exit /b %errorlevel%\r\n"
        f'"{sys.executable}" -c "import json, os, sys; '
        'sys.stdout.buffer.write(json.dumps(dict(os.environ)).encode(\'utf-8\'))"\r\n'
        "if errorlevel 1 exit /b %errorlevel%\r\n",
        encoding=cmd_encoding,
    )
    res = subprocess.run(
        ["cmd.exe", "/d", "/c", str(cmd_script)],
        capture_output=True,
        check=True,
    )
    env: dict[str, str] = json.loads(res.stdout.decode("utf-8"))
    path_val = next((v for k, v in env.items() if k.upper() == "PATH"), None)
    cl_exe = shutil.which("cl", path=path_val) or "cl.exe"
    return cl_exe, env


def verify_amalgamation(out_dir: pathlib.Path) -> None:
    cc = os.environ.get("CC")
    vcvars_info: tuple[pathlib.Path, str] | None = None
    if not cc:
        if sys.platform == "win32":
            cc = shutil.which("cl")
            if not cc:
                vcvars_info = _find_windows_vcvarsall()
                if vcvars_info is not None:
                    cc = "cl"
                else:
                    cc = shutil.which("clang") or shutil.which("gcc") or "cl"
        elif pathlib.Path("/usr/bin/clang").is_file():
            cc = "/usr/bin/clang"
        else:
            cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc") or shutil.which("cl") or "cc"
    is_msvc = pathlib.Path(cc).stem.lower() == "cl"
    extra_link = [] if sys.platform in ("darwin", "win32") else ["-pthread"]
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        cli_bin = td_p / ("ptok_cli.exe" if sys.platform == "win32" else "ptok_cli")
        smoke_c = td_p / "amalg_smoke.c"
        smoke_bin = td_p / ("amalg_smoke.exe" if sys.platform == "win32" else "amalg_smoke")
        smoke_c.write_text(
            "#ifdef NDEBUG\n#undef NDEBUG\n#endif\n"
            '#include "pulsetok.h"\n'
            "#include <assert.h>\n"
            "#include <string.h>\n"
            "int main(void) {\n"
            '  const char *js = "{\\"model\\":{\\"type\\":\\"WordPiece\\",\\"unk_token\\":\\"[UNK]\\",'
            '\\"vocab\\":{\\"[UNK]\\":0,\\"hello\\":1,\\"##s\\":2}},'
            '\\"normalizer\\":{\\"type\\":\\"Lowercase\\"},'
            '\\"pre_tokenizer\\":{\\"type\\":\\"BertPreTokenizer\\"},'
            '\\"decoder\\":{\\"type\\":\\"WordPiece\\",\\"prefix\\":\\"##\\",\\"cleanup\\":true}}";\n'
            "  ptok_vocab_t *v = NULL;\n"
            "  assert(ptok_vocab_load_hf_json_mem((const uint8_t *)js, strlen(js), &v) == PTOK_OK);\n"
            "  uint32_t ids[8]; size_t n = 0;\n"
            '  assert(ptok_encode_ordinary(v, (const uint8_t *)"HELLOS", 6, ids, 8, &n) == PTOK_OK);\n'
            "  assert(n == 2 && ids[0] == 1 && ids[1] == 2);\n"
            "  uint8_t dec[16]; size_t dn = 0;\n"
            "  assert(ptok_decode_text(v, ids, n, dec, sizeof(dec), &dn) == PTOK_OK);\n"
            '  assert(dn == 6 && memcmp(dec, "hellos", 6) == 0);\n'
            "  ptok_vocab_free(v);\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        if is_msvc:
            cli_args = [
                "/nologo",
                "/std:c11",
                "/utf-8",
                "/volatile:iso",
                "/O2",
                "/W3",
                f"/I{out_dir}",
                f"/Fo{td_p}\\",
                str(out_dir / "pulsetok.c"),
                str(ROOT / "tools" / "ptok_cli.c"),
                f"/Fe:{cli_bin}",
            ]
            smoke_args = [
                "/nologo",
                "/std:c11",
                "/utf-8",
                "/volatile:iso",
                "/O2",
                "/W3",
                f"/I{out_dir}",
                f"/Fo{td_p}\\",
                str(out_dir / "pulsetok.c"),
                str(smoke_c),
                f"/Fe:{smoke_bin}",
            ]
            if vcvars_info is not None:
                cl_exe, msvc_env = _load_msvc_env(td_p, vcvars_info[0], vcvars_info[1])
                subprocess.run([cl_exe, *cli_args], env=msvc_env, check=True)
                subprocess.run([cl_exe, *smoke_args], env=msvc_env, check=True)
            else:
                subprocess.run([cc, *cli_args], check=True)
                subprocess.run([cc, *smoke_args], check=True)
        else:
            subprocess.run(
                [
                    cc,
                    "-std=c11",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{out_dir}",
                    str(out_dir / "pulsetok.c"),
                    str(ROOT / "tools" / "ptok_cli.c"),
                    *extra_link,
                    "-o",
                    str(cli_bin),
                ],
                check=True,
            )
            subprocess.run(
                [
                    cc,
                    "-std=c11",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{out_dir}",
                    str(out_dir / "pulsetok.c"),
                    str(smoke_c),
                    *extra_link,
                    "-o",
                    str(smoke_bin),
                ],
                check=True,
            )
        subprocess.run([str(smoke_bin)], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        default=str(ROOT / "build" / "amalgamation"),
        help="Output directory for pulsetok.c and pulsetok.h",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Compile and run -std=c11 -Wall -Wextra -Werror tests against the generated amalgamation",
    )
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir).resolve()
    hdr, cfile = build_amalgamation(out_dir)
    if args.verify:
        verify_amalgamation(out_dir)
    print(f"Generated amalgamation: {cfile} ({cfile.stat().st_size} bytes), {hdr} ({hdr.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
