from __future__ import annotations

import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class PulsetokBuildExt(build_ext):
    def build_extensions(self) -> None:
        ctype = self.compiler.compiler_type
        for ext in self.extensions:
            if ctype == "msvc":
                ext.extra_compile_args = ["/std:c11", "/utf-8", "/volatile:iso", "/O2", "/W3"]
                ext.extra_link_args = []
            elif sys.platform == "darwin":
                # -O2, not -Os: the backtracking BPE encoder runs about 15% faster for about 48 KiB more code.
                ext.extra_compile_args = ["-std=c11", "-O2", "-flto", "-fvisibility=hidden"]
                ext.extra_link_args = ["-flto", "-Wl,-dead_strip,-x"]
            elif sys.platform == "win32":
                ext.extra_compile_args = ["-std=c11", "-O3"]
                ext.extra_link_args = []
            else:
                # The same flags as the Linux build in scripts/run-bench.sh, so that the published numbers
                # describe the wheel users install.
                ext.extra_compile_args = [
                    "-std=c11", "-O3", "-flto", "-fvisibility=hidden",
                    "-ffunction-sections", "-fdata-sections", "-pthread",
                ]
                ext.extra_link_args = ["-flto", "-Wl,--gc-sections", "-pthread"]
        super().build_extensions()


ext_modules = [
    Extension(
        "pulsetok._pulsetok_pyext",
        sources=[
            "native/generated/PtokWire.c",
            "native/src/ptok_utf8_ucat.c",
            "native/src/ptok_pretok.c",
            "native/src/ptok_unorm.c",
            "native/src/ptok_vocab.c",
            "native/src/ptok_unigram.c",
            "native/src/ptok_hf_json.c",
            "native/src/ptok_bpe.c",
            "tools/pulsetok_pyext.c",
        ],
        include_dirs=[
            "native/runtime",
            "native/include",
            "native/generated",
            "native/src",
        ],
        depends=[
            "native/generated/PtokWire.h",
            "native/include/pulsetok.h",
            "native/runtime/pal.h",
            "native/runtime/ptok_krml_runtime.h",
            "native/runtime/ptok_plat.h",
            "native/runtime/ptok_simd.h",
            "native/src/ptok_internal.h",
            "native/src/ptok_ucat_table.h",
            "native/src/ptok_unorm_table.h",
        ],
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": PulsetokBuildExt},
)
