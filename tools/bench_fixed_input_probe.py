from __future__ import annotations

import ast
import ctypes as c
import hashlib
import pathlib
import statistics
import subprocess
import sys
import time

baseline, candidate, fixtures = map(pathlib.Path, sys.argv[1:])
source = baseline / "tools/bench_compare.py"
functions = ast.parse(source.read_text()).body
corpus_fn = next(node for node in functions if isinstance(node, ast.FunctionDef) and node.name == "build_corpora")
variables = {"ROOT": baseline}
exec(compile(ast.Module(body=[corpus_fn], type_ignores=[]), str(source), "exec"), variables)
corpora = [(name, data.encode()) for name, data, _ in variables["build_corpora"]()[:3]]
corpora.append(("Single-line prose (1 MiB)", corpora[0][1].replace(b"\n", b" ")))

def bind(root):
    lib = c.CDLL(str(root / "build/libpulsetok.dylib"))
    ptr, size = c.c_void_p, c.c_size_t
    lib.ptok_vocab_mmap_image_file.argtypes = [c.c_char_p, c.c_bool, c.POINTER(ptr)]
    lib.ptok_encoder_create.argtypes = [ptr, c.POINTER(ptr)]
    lib.ptok_encode_ordinary_parallel_reuse.argtypes = [ptr, c.c_char_p, size, size, ptr, size, c.POINTER(size)]
    lib.ptok_encoder_free.argtypes = [ptr]
    lib.ptok_vocab_free.argtypes = [ptr]
    return lib

vocab_digests = {
    "cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    "o200k_base": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
}
libraries = [bind(root) for root in (baseline, candidate)]
print("encoding\tworkload\tsha256\tthreads\tbaseline_mibs\tcandidate_mibs\tratio")
for profile, digest in vocab_digests.items():
    tiktoken = fixtures / f"{profile}.tiktoken"
    assert hashlib.sha256(tiktoken.read_bytes()).hexdigest() == digest
    image = fixtures / f"{profile}.ptok"
    subprocess.run([str(baseline / "build/ptok_cli"), "compile", profile, str(tiktoken), str(image)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    vocabs = [c.c_void_p() for _ in libraries]
    for lib, vocab in zip(libraries, vocabs):
        assert lib.ptok_vocab_mmap_image_file(str(image).encode(), True, c.byref(vocab)) == 0
    for label, raw in corpora:
        for threads in (1, 3, 8):
            ctxs = [c.c_void_p() for _ in libraries]
            outputs = [(c.c_uint32 * len(raw))() for _ in libraries]
            lens = [c.c_size_t() for _ in libraries]
            for lib, vocab, ctx in zip(libraries, vocabs, ctxs):
                assert lib.ptok_encoder_create(vocab, c.byref(ctx)) == 0

            def encode(i):
                return libraries[i].ptok_encode_ordinary_parallel_reuse(ctxs[i], raw, len(raw), threads, outputs[i], len(raw), c.byref(lens[i]))

            for i in (0, 1):
                for _ in range(8):
                    assert encode(i) == 0
            assert lens[0].value == lens[1].value
            assert c.string_at(outputs[0], lens[0].value * 4) == c.string_at(outputs[1], lens[1].value * 4)
            values = [[], []]
            for round_number in range(9):
                order = (0, 1) if round_number % 2 == 0 else (1, 0)
                for i in order:
                    start_time = time.perf_counter()
                    for _ in range(30):
                        assert encode(i) == 0
                    values[i].append(30 * len(raw) / (2**20 * (time.perf_counter() - start_time)))
            old, new = map(statistics.median, values)
            print(f"{profile}\t{label}\t{hashlib.sha256(raw).hexdigest()}\t{threads}\t{old:.2f}\t{new:.2f}\t{new / old:.3f}", flush=True)
            for lib, ctx in zip(libraries, ctxs):
                lib.ptok_encoder_free(ctx)
    for lib, vocab in zip(libraries, vocabs):
        lib.ptok_vocab_free(vocab)

import importlib.util
import sysconfig

def load_extension(root):
    output = root / "build/_pulsetok_pyext.so"
    sources = [
        root / "native/generated/PtokWire.c",
        *sorted((root / "native/src").glob("*.c")),
        root / "tools/pulsetok_pyext.c",
    ]
    includes = [root / "native" / name for name in ("include", "runtime", "generated", "src")]
    includes.append(pathlib.Path(sysconfig.get_path("include")))
    subprocess.run(
        ["/usr/bin/clang", "-std=c11", "-O3", "-flto", "-bundle", "-undefined", "dynamic_lookup", "-fPIC",
         *[f"-I{entry}" for entry in includes], *map(str, sources), "-o", str(output)],
        check=True,
    )
    spec = importlib.util.spec_from_file_location("_pulsetok_pyext", output)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

extensions = [load_extension(root) for root in (baseline, candidate)]
profile = "cl100k_base"
encoders = [module.Encoder(str(fixtures / f"{profile}.ptok"), True) for module in extensions]
names_and_input = [
    ("Source code cold Python encode", corpora[1][1]),
    ("Homogeneous Python list decode", b"a" * 65536),
]
for label, raw in names_and_input:
    text = raw.decode()
    ids = encoders[0].encode_ordinary(text)
    for encoder in encoders:
        assert encoder.encode_ordinary_cold(text) == ids
        assert encoder.decode_bytes(ids) == raw
    durations = [[], []]
    for trial in range(11):
        for i in (0, 1) if trial % 2 == 0 else (1, 0):
            encoder = encoders[i]
            call = (lambda: encoder.encode_ordinary_cold(text)) if "encode" in label else (lambda: encoder.decode_bytes(ids))
            begin = time.perf_counter()
            for _ in range(40):
                call()
            durations[i].append(40 * len(raw) / (2**20 * (time.perf_counter() - begin)))
    old, new = map(statistics.median, durations)
    print(f"{profile}\t{label}\t{hashlib.sha256(raw).hexdigest()}\t1\t{old:.2f}\t{new:.2f}\t{new / old:.3f}", flush=True)
