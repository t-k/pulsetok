from __future__ import annotations

import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class PulsetokBuildExt(build_ext):
    def build_extensions(self) -> None:
        ctype = self.compiler.compiler_type
        for ext in self.extensions:
            if ctype == "msvc":
                ext.extra_compile_args = ["/std:c11", "/O2", "/W3"]
                ext.extra_link_args = []
            elif sys.platform == "darwin":
                ext.extra_compile_args = ["-std=c11", "-O3"]
                ext.extra_link_args = []
            elif sys.platform == "win32":
                ext.extra_compile_args = ["-std=c11", "-O3"]
                ext.extra_link_args = []
            else:
                ext.extra_compile_args = ["-std=c11", "-O3", "-pthread"]
                ext.extra_link_args = ["-pthread"]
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
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": PulsetokBuildExt},
)
