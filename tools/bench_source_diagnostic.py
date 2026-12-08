import ast
import ctypes as ct
import hashlib
from pathlib import Path
import statistics
import subprocess
import sys
import time

import gigatoken
import quicktok
import tiktoken
from tiktoken.load import read_file_cached

baseline, candidate = (Path(arg).resolve() for arg in sys.argv[1:3])
bench_source = baseline / "tools/bench_compare.py"
corpus_fn = next(
    node for node in ast.parse(bench_source.read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == "build_corpora"
)
scope = {"ROOT": baseline}
exec(compile(ast.Module(body=[corpus_fn], type_ignores=[]), str(bench_source), "exec"), scope)
corpus_index = int(sys.argv[3])
name, text, _ = scope["build_corpora"]()[corpus_index]
raw = text.encode()
print(f"# {name}: {len(raw)} bytes, sha256 {hashlib.sha256(raw).hexdigest()}")
print("profile\tapi\tmedian_mib_s\tmin_mib_s\tmax_mib_s", flush=True)

ptr, size = ct.c_void_p, ct.c_size_t
for profile, preset in (("cl100k_base", "gpt4"), ("o200k_base", "o200k")):
    vocab_path = candidate / "build" / f"{profile}.tiktoken"
    vocab_path.write_bytes(read_file_cached(f"https://openaipublic.blob.core.windows.net/encodings/{profile}.tiktoken"))
    image_path = vocab_path.with_suffix(".ptok")
    subprocess.run([str(candidate / "build/ptok_cli"), "compile", profile, str(vocab_path), str(image_path)], check=True, stdout=sys.stderr)
    expected_vocab = tiktoken.get_encoding(profile)
    expected = expected_vocab.encode_ordinary(text)
    qu = quicktok.get_encoding(profile)
    assert qu.encode_ordinary(text) == expected

    def new_gigatoken():
        return gigatoken.Tokenizer.from_tiktoken(
            str(vocab_path), pretokenizer=preset, special_tokens=expected_vocab._special_tokens
        )

    gigatoken.set_max_cache_bytes(0)
    low_budget = new_gigatoken()
    assert low_budget.encode(text).tolist() == expected
    methods = {
        "Quicktok single thread": (lambda: qu.encode_ordinary(text), None),
        "Gigatoken zero budget repeated": (lambda: low_budget.encode(text), None),
        "Gigatoken zero budget first document": (lambda engine: engine.encode(text), new_gigatoken),
    }
    retained = []
    for label, checkout in (("baseline", baseline), ("candidate", candidate)):
        lib = ct.CDLL(str(checkout / "build/libpulsetok.dylib"))
        lib.ptok_vocab_mmap_image_file.argtypes = [ct.c_char_p, ct.c_bool, ct.POINTER(ptr)]
        lib.ptok_encoder_create.argtypes = [ptr, ct.POINTER(ptr)]
        lib.ptok_encoder_clear_cache.argtypes = [ptr]
        lib.ptok_encoder_free.argtypes = [ptr]
        lib.ptok_vocab_free.argtypes = [ptr]
        lib.ptok_encode_ordinary_parallel_reuse.argtypes = [ptr, ct.c_char_p, size, size, ptr, size, ct.POINTER(size)]
        vocab = ptr()
        assert lib.ptok_vocab_mmap_image_file(str(image_path).encode(), True, ct.byref(vocab)) == 0
        contexts = []
        retained.append((lib, vocab, contexts))
        for threads in (1, 3, 8):
            ctx, out, length = ptr(), (ct.c_uint32 * len(raw))(), size()
            assert lib.ptok_encoder_create(vocab, ct.byref(ctx)) == 0
            contexts.append(ctx)

            def cold_call(lib=lib, ctx=ctx, out=out, length=length, threads=threads):
                lib.ptok_encoder_clear_cache(ctx)
                return lib.ptok_encode_ordinary_parallel_reuse(
                    ctx, raw, len(raw), threads, out, len(out), ct.byref(length)
                )

            assert cold_call() == 0 and list(out[:length.value]) == expected
            methods[f"{label} C cold {threads}T"] = (cold_call, None)
            if threads == 8:
                def new_first_c(lib=lib, vocab=vocab, out=out, length=length):
                    fresh_ctx = ptr()
                    assert lib.ptok_encoder_create(vocab, ct.byref(fresh_ctx)) == 0
                    return lib, fresh_ctx, out, length

                def first_c(handle):
                    library, fresh_ctx, fresh_out, fresh_length = handle
                    return library.ptok_encode_ordinary_parallel_reuse(
                        fresh_ctx, raw, len(raw), 8, fresh_out, len(fresh_out), ct.byref(fresh_length)
                    )

                methods[f"{label} C first document 8T"] = (first_c, new_first_c)
    trials = {label: [] for label in methods}
    for index in range(41 if corpus_index == 1 else 21):
        labels = list(methods)
        labels = labels[index % len(labels):] + labels[:index % len(labels)]
        for label in labels:
            timed, constructor = methods[label]
            fresh = constructor() if constructor is not None else None
            start = time.perf_counter()
            result = timed() if fresh is None else timed(fresh)
            elapsed = time.perf_counter() - start
            if isinstance(fresh, tuple):
                library, fresh_ctx, fresh_out, fresh_length = fresh
                assert result == 0 and list(fresh_out[:fresh_length.value]) == expected
                library.ptok_encoder_free(fresh_ctx)
            elif fresh is not None:
                assert result.tolist() == expected
            trials[label].append(len(raw) / 2**20 / elapsed)
    for label, values in trials.items():
        print(f"{profile}\t{label}\t{statistics.median(values):.2f}\t{min(values):.2f}\t{max(values):.2f}", flush=True)
    for lib, vocab, contexts in retained:
        for ctx in contexts:
            lib.ptok_encoder_free(ctx)
        lib.ptok_vocab_free(vocab)
