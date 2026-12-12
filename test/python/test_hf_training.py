"""Regression tests for the native fast path and the Hugging Face training loader."""

import base64
import builtins
import csv
import json
import os
import random
import runpy
import sys
from pathlib import Path
from shutil import copytree
from subprocess import CalledProcessError
from typing import get_type_hints

import pytest

from tokenizers import Tokenizer as ReferenceTokenizer
from tokenizers import models, processors

from pulsetok import Tokenizer


ROOT = Path(__file__).resolve().parents[2]
with (ROOT / "verification/pict/gemma_space_split.tsv").open() as table:
    SPLIT_CASES = list(csv.DictReader(table, delimiter="\t"))
with (ROOT / "verification/pict/hf_training_loader.tsv").open() as table:
    TRAINING_LOADER_CASES = list(csv.DictReader(table, delimiter="\t"))
with (ROOT / "verification/pict/hf_fixture_bundle.tsv").open() as table:
    FIXTURE_BUNDLE_CASES = list(csv.DictReader(table, delimiter="\t"))


class LocalPath:
    def __init__(self, path):
        self.path = path

    def __fspath__(self):
        return str(self.path)


def _split_spec(case):
    model = models.BPE(
        vocab={"a": 0, "b": 1, "▁": 2, "▁b": 3, "a▁b": 4, " ": 5},
        merges=[("▁", "b"), ("a", "▁b")],
    )
    spec = json.loads(ReferenceTokenizer(model).to_str())
    normalizer = (
        {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        if case["normalizer"] == "replace" else None
    )
    split = {
        "type": "Split",
        "pattern": {
            "space": {"String": " "},
            "metaspace": {"String": "▁"},
            "regex_space": {"Regex": r"\s+"},
        }[case["pattern"]],
        "behavior": "Isolated" if case["behavior"] == "isolated" else "MergedWithPrevious",
        "invert": case["behavior"] == "inverted",
    }
    del spec["normalizer"], spec["pre_tokenizer"]
    sections = [("normalizer", normalizer), ("pre_tokenizer", split)]
    if case["key_order"] == "split_first":
        sections.reverse()
    spec.update(sections)
    return json.dumps(spec)


@pytest.mark.parametrize("case", SPLIT_CASES, ids=lambda row: "-".join(row.values()))
def test_literal_space_split(case):
    source = _split_spec(case)
    if (case["normalizer"], case["pattern"], case["behavior"]) != (
        "replace", "space", "merged_previous"
    ):
        with pytest.raises(ValueError):
            Tokenizer.from_str(source)
        return
    reference = ReferenceTokenizer.from_str(source)
    native = Tokenizer.from_str(source)
    texts = ["", "a b", " a  b ", "a▁b"]
    assert reference.encode("a b").ids == [4]
    assert native.encode_batch(texts) == [reference.encode(text).ids for text in texts]


def test_split_requires_actual_space_replacement():
    spec = json.loads(_split_spec(SPLIT_CASES[0]))
    spec["normalizer"].update(content=" ", replacement="▁")
    with pytest.raises(ValueError):
        Tokenizer.from_str(json.dumps(spec))


def test_space_replacement_preserves_normalized_added_tokens():
    spec = json.loads(_split_spec(SPLIT_CASES[0]))
    spec["added_tokens"] = [{
        "id": 6, "content": "a b", "normalized": True, "special": False,
        "single_word": False, "lstrip": False, "rstrip": False,
    }]
    with pytest.raises(ValueError):
        Tokenizer.from_str(json.dumps(spec))
    spec["pre_tokenizer"] = None
    source = json.dumps(spec)
    assert Tokenizer.from_str(source).encode("a b") == ReferenceTokenizer.from_str(source).encode("a b").ids == [6]


@pytest.mark.skipif(not os.environ.get("PTOK_HF_TEST_MODELS"), reason="requires published model JSON files")
@pytest.mark.parametrize("model", ["t5", "xlmr", "gemma2", "roberta"])
def test_published_models(model):
    from pulsetok import hf

    path = Path(os.environ["PTOK_HF_TEST_MODELS"]) / model / "tokenizer.json"
    tokenizer = hf.backend_from_pretrained(path)
    reference = ReferenceTokenizer.from_file(str(path))
    texts = ["", "a <mask> b", "  he\u0301llo\t世界", "空白\u00a0🙂", "　\u0378\n", "a▁b", "<bos> x<eos>"]
    rng = random.Random(314159)
    pieces = [" abc", "<mask>", "<bos>", "🙂", "e\u0301", "▁", "\t", "\n", "\u00a0", "世界", "\u0000", "\u0378"]
    texts.extend("".join(rng.choices(pieces, k=rng.randrange(32))) for _ in range(256))
    if model == "gemma2":
        native = Tokenizer.from_file(path, cache_ptok=False)
        for add_special_tokens in (False, True):
            want = [x.ids for x in reference.encode_batch(texts, add_special_tokens=add_special_tokens)]
            assert native.encode_batch(texts, add_special_tokens=add_special_tokens) == want
            assert native.decode_batch(want) == reference.decode_batch(want, skip_special_tokens=False)

    pairs = list(zip(texts, reversed(texts)))
    for engine in (tokenizer, reference):
        engine.enable_padding(length=16, pad_id=engine.token_to_id("<pad>"), pad_token="<pad>")
        engine.enable_truncation(max_length=16)
    for actual, expected in zip(tokenizer.encode_batch(pairs), reference.encode_batch(pairs)):
        for field in ("ids", "tokens", "offsets", "attention_mask", "type_ids", "special_tokens_mask"):
            assert getattr(actual, field) == getattr(expected, field)
        assert len(actual.ids) == 16


@pytest.fixture
def tokenizer_file(tmp_path):
    reference = ReferenceTokenizer(models.BPE(
        vocab={"a": 0, "é": 1, "<bos>": 2, "<pad>": 3, "b": 4},
        merges=[],
    ))
    reference.add_special_tokens(["<bos>", "<pad>"])
    reference.post_processor = processors.TemplateProcessing(
        single="<bos> $A", pair="<bos> $A $B:1", special_tokens=[("<bos>", 2)],
    )
    reference.enable_truncation(max_length=4)
    reference.enable_padding(length=4, pad_id=3, pad_token="<pad>")
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    return path


def test_hf_training_features(tokenizer_file):
    from pulsetok import hf

    tokenizer = hf.from_file(tokenizer_file)
    encoded, longer = tokenizer.encode_batch([("é", "b"), ("aaaaé", "b")])
    assert encoded.ids == [2, 1, 4, 3]
    assert encoded.offsets == [(0, 0), (0, 1), (0, 1), (0, 0)]
    assert encoded.attention_mask == [1, 1, 1, 0]
    assert encoded.type_ids == [0, 0, 1, 0]
    assert encoded.special_tokens_mask == [1, 0, 0, 1]
    assert len(longer.ids) == 4
    assert longer.overflowing
    assert hf.backend_from_pretrained(tokenizer_file.parent).encode("é").ids == [2, 1, 3, 3]
    assert hf.backend_from_pretrained(str(tokenizer_file)).encode("é").ids == [2, 1, 3, 3]
    assert hf.backend_from_pretrained(tokenizer_file).encode("é").ids == [2, 1, 3, 3]


@pytest.mark.parametrize("path_type", [str, Path, LocalPath])
def test_hf_from_file_accepts_path_protocol(tokenizer_file, path_type):
    from pulsetok import hf

    assert hf.from_file(path_type(tokenizer_file)).encode("é").ids == [2, 1, 3, 3]


@pytest.mark.parametrize("case", FIXTURE_BUNDLE_CASES, ids=lambda row: "-".join(row.values()))
def test_fixture_download_publishes_only_complete_bundles(tmp_path, monkeypatch, capsys, case):
    script = ROOT / "scripts/fetch-hf-test-models.py"
    main = runpy.run_path(str(script))["main"]
    original = tmp_path / "t5" / "tokenizer.json"
    if case["existing"] == "previous":
        original.parent.mkdir()
        original.write_bytes(b"previous revision")

    calls = []
    fail_on = {"early_failure": 1, "late_failure": 13}.get(case["result"])

    def curl(command, *, check):
        assert check
        assert command[:command.index("--output")] == [
            "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2", "--max-time", "60",
        ]
        target = Path(command[command.index("--output") + 1])
        calls.append(command[-1])
        if len(calls) == fail_on:
            target.write_bytes(b"partial")
            raise CalledProcessError(18, command)
        target.write_text(command[-1], encoding="utf-8")

    monkeypatch.setitem(main.__globals__, "run", curl)
    monkeypatch.setattr(sys, "argv", [str(script), str(tmp_path)])
    if case["existing"] == "current":
        main()
        initial_bundle = Path(capsys.readouterr().out.strip())
        calls.clear()

    if case["peer"] == "publish":
        rename = Path.rename

        def peer_rename(source, destination):
            copytree(source, destination)
            (destination / "from-peer").touch()
            return rename(source, destination)

        monkeypatch.setattr(Path, "rename", peer_rename)

    before = set(tmp_path.iterdir())
    if fail_on:
        with pytest.raises(CalledProcessError):
            main()
        assert len(calls) == fail_on
        assert set(tmp_path.iterdir()) == before
        assert not capsys.readouterr().out
    else:
        main()
        bundle = Path(capsys.readouterr().out.strip())
        assert bundle.parent == tmp_path
        assert set(tmp_path.iterdir()) == before | {bundle}
        assert len(list(bundle.glob("*/*.json"))) == 13
        assert (bundle / "from-peer").exists() == (case["peer"] == "publish")
        if case["existing"] == "current":
            assert bundle == initial_bundle
            assert not calls
        else:
            assert len(calls) == 13

    if case["existing"] == "previous":
        assert original.read_bytes() == b"previous revision"


def test_fixture_bundle_reuses_only_the_pinned_revision(tmp_path, monkeypatch):
    fetch = runpy.run_path(str(ROOT / "scripts/fetch-hf-test-models.py"))["fetch"]
    directory = tmp_path / "nested" / "fixtures"

    def download(url, path):
        path.write_text(url, encoding="utf-8")

    monkeypatch.setitem(fetch.__globals__, "download", download)
    monkeypatch.setitem(fetch.__globals__, "MODELS", {"t5": ("google-t5/t5-small", "old")})
    old = fetch(directory)
    monkeypatch.setitem(fetch.__globals__, "MODELS", {"t5": ("google-t5/t5-small", "new")})
    new = fetch(directory)
    assert new != old
    assert (old / "t5/tokenizer.json").read_text().endswith("/old/tokenizer.json")
    assert (new / "t5/tokenizer.json").read_text().endswith("/new/tokenizer.json")

    (new / "t5/tokenizer_config.json").unlink()
    with pytest.raises(FileExistsError, match="Incomplete tokenizer fixture bundle"):
        fetch(directory)
    assert (old / "t5/tokenizer_config.json").is_file()


def test_fixture_bundle_failed_publish_leaves_no_partial_bundle(tmp_path, monkeypatch):
    fetch = runpy.run_path(str(ROOT / "scripts/fetch-hf-test-models.py"))["fetch"]

    def download(url, path):
        path.write_text(url, encoding="utf-8")

    def rename(source, destination):
        raise PermissionError("cannot publish the fixture bundle")

    monkeypatch.setitem(fetch.__globals__, "download", download)
    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(PermissionError, match="cannot publish"):
        fetch(tmp_path)
    assert not list(tmp_path.iterdir())


def test_hf_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    with pytest.raises(ImportError, match=r"Install pulsetok\[hf\] on Python 3\.10\+"):
        runpy.run_path(str(ROOT / "python/pulsetok/hf.py"))


def test_hf_missing_transitive_dependency(monkeypatch):
    real_import = builtins.__import__
    missing = ModuleNotFoundError(name="dependency_of_tokenizers")

    def mock_import(name, *args, **kwargs):
        if name == "tokenizers":
            raise missing
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    with pytest.raises(ModuleNotFoundError) as info:
        runpy.run_path(str(ROOT / "python/pulsetok/hf.py"))
    assert info.value is missing


def test_missing_pathlike_is_treated_as_local(tmp_path, monkeypatch):
    from pulsetok import hf

    path = tmp_path / "missing.json"
    sentinel = object()

    def load_local(file):
        assert file == path
        return sentinel

    monkeypatch.setattr(hf, "from_file", load_local)
    assert hf.backend_from_pretrained(path) is sentinel


@pytest.mark.parametrize("explicit_args", [False, True])
def test_hf_hub_arguments(tokenizer_file, monkeypatch, explicit_args):
    from pulsetok import hf

    options = {
        "revision": "a" * 40,
        "auth_token": "dummy-token",
        "cache_dir": tokenizer_file.parent,
        "local_files_only": True,
    } if explicit_args else {}

    def download(**kwargs):
        assert kwargs == {
            "repo_id": "test/model",
            "filename": "tokenizer.json",
            "revision": options.get("revision", "main"),
            "token": options.get("auth_token"),
            "cache_dir": options.get("cache_dir"),
            "local_files_only": explicit_args,
        }
        return str(tokenizer_file)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    tokenizer = hf.backend_from_pretrained("test/model", **options)
    assert tokenizer.encode("é").ids == [2, 1, 3, 3]


@pytest.mark.parametrize("add_special_tokens", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_native_attention_mask(tokenizer_file, add_special_tokens, padded):
    if not padded:
        ref = ReferenceTokenizer.from_file(str(tokenizer_file))
        ref.no_padding()
        ref.save(str(tokenizer_file))
    native = Tokenizer.from_file(tokenizer_file, cache_ptok=False).as_hf()
    encoded = native.encode("é", add_special_tokens=add_special_tokens)
    masks = [[1, 1], [1]] if add_special_tokens else [[1], []]
    if padded:
        masks = [mask + [0] * (4 - len(mask)) for mask in masks]
    assert encoded.attention_mask == masks[0]
    outputs = native.encode_batch(["é", ""], add_special_tokens=add_special_tokens)
    assert [out.attention_mask for out in outputs] == masks
    assert native.decode(encoded.ids) == "é"


@pytest.mark.parametrize("case", TRAINING_LOADER_CASES, ids=lambda row: "-".join(row.values()))
def test_transformers_loader_arguments(case, tmp_path, monkeypatch):
    from pulsetok import hf

    identifier = {
        "hub": "test/model",
        "path": tmp_path,
        "directory_string": str(tmp_path),
        "pathlike": LocalPath(tmp_path),
    }[case["source"]]
    expected_source = identifier if isinstance(identifier, str) else tmp_path
    options = {}
    if case["access"] == "offline":
        options["local_files_only"] = True
    if case["token"] != "default":
        options["auth_token"] = False if case["token"] == "anonymous" else "dummy-token"
    if case["revision"] == "pinned":
        options["revision"] = "a" * 40
    if case["cache"] == "explicit":
        options["cache_dir"] = tmp_path / "cache"

    class FastTokenizer:
        is_fast = True

    expected = FastTokenizer()

    def load(source, **kwargs):
        assert source == expected_source
        assert kwargs == {
            "use_fast": True, "trust_remote_code": False,
            "revision": options.get("revision", "main"),
            "token": options.get("auth_token"),
            "local_files_only": options.get("local_files_only", False),
            "cache_dir": options.get("cache_dir"),
        }
        return expected

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", load)
    assert hf.from_pretrained(identifier, **options) is expected


def test_transformers_loader_rejects_slow_backend(monkeypatch):
    from types import SimpleNamespace

    from pulsetok import hf

    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(is_fast=False),
    )
    with pytest.raises(ValueError, match="fast tokenizer"):
        hf.from_pretrained("test/model")


def test_transformers_loader_rejects_standalone_json(tokenizer_file):
    from pulsetok import hf

    with pytest.raises(ValueError, match=r"model directory.*hf[.]from_file"):
        hf.from_pretrained(tokenizer_file)


def test_transformers_loader_keeps_missing_path_local(tmp_path, monkeypatch):
    from pulsetok import hf

    def unexpected_download(*args, **kwargs):
        pytest.fail("A Path argument must never fall through to a Hub lookup")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", unexpected_download)
    with pytest.raises(FileNotFoundError, match=r"model directory.*org.model"):
        hf.from_pretrained(Path("org/model"))


def test_transformers_is_optional_for_backend(tokenizer_file, monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    module = runpy.run_path(str(ROOT / "python/pulsetok/hf.py"))
    assert "return" in get_type_hints(module["from_pretrained"])
    assert module["from_file"](tokenizer_file).encode("é").ids == [2, 1, 3, 3]
    with pytest.raises(ImportError, match=r"Install pulsetok\[hf\]"):
        module["from_pretrained"](tokenizer_file.parent)


def test_transformers_loader_preserves_transitive_import_error(monkeypatch):
    from pulsetok import hf

    real_import = builtins.__import__
    missing = ModuleNotFoundError(name="dependency_of_transformers")

    def mock_import(name, *args, **kwargs):
        if name == "transformers":
            raise missing
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    with pytest.raises(ModuleNotFoundError) as info:
        hf.from_pretrained("test/model")
    assert info.value is missing


def test_transformers_training_batch(tokenizer_file):
    from transformers import DataCollatorWithPadding, PreTrainedTokenizerFast

    from pulsetok import hf

    PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file), pad_token="<pad>").save_pretrained(
        tokenizer_file.parent,
    )
    tokenizer = hf.from_pretrained(tokenizer_file.parent, local_files_only=True)
    batch = tokenizer(
        ["é", "aaaaé"], ["b", "b"], padding="max_length", truncation=True,
        max_length=4, return_offsets_mapping=True,
    )
    assert batch["input_ids"][0] == [2, 1, 4, 3]
    assert batch["attention_mask"][0] == [1, 1, 1, 0]
    assert batch["offset_mapping"][0] == [(0, 0), (0, 1), (0, 1), (0, 0)]
    assert all(len(row) == 4 for row in batch["input_ids"])

    collate = DataCollatorWithPadding(tokenizer, return_tensors="np")
    padded = collate([tokenizer("é"), tokenizer("aaaaé", truncation=True, max_length=4)])
    assert padded["input_ids"].tolist()[0] == [2, 1, 3, 3]
    assert padded["attention_mask"].tolist()[0] == [1, 1, 0, 0]


@pytest.mark.skipif(not os.environ.get("PTOK_HF_TEST_MODELS"), reason="requires published model files")
@pytest.mark.parametrize("model", ["t5", "xlmr", "gemma2", "roberta"])
def test_published_transformers_models(model):
    from transformers import AutoTokenizer, DataCollatorWithPadding

    from pulsetok import hf

    model_dir = Path(os.environ["PTOK_HF_TEST_MODELS"]) / model
    tokenizer = hf.from_pretrained(model_dir, local_files_only=True)
    reference = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    assert type(tokenizer) is type(reference)
    assert tokenizer.model_input_names == reference.model_input_names
    assert tokenizer.special_tokens_map == reference.special_tokens_map
    assert tokenizer.model_max_length == reference.model_max_length

    texts = ["", "  e\u0301 🙂", "空白\u00a0世界", "a <mask> b", "another token " * 25]
    pairs = ["Hi", "a short pair", "日本語", "", "another token " * 25]
    options = {
        "padding": "max_length", "truncation": True, "max_length": 32,
        "return_attention_mask": True, "return_offsets_mapping": True,
    }
    batch = tokenizer(texts, pairs, **options)
    expected = reference(texts, pairs, **options)
    for key in ("input_ids", "attention_mask", "offset_mapping"):
        assert batch[key] == expected[key]
    assert any(mask.count(0) for mask in batch["attention_mask"])
    assert all(len(row) == 32 for row in batch["input_ids"])

    examples = [tokenizer(text, return_offsets_mapping=True) for text in ("a", "one longer example")]
    model_inputs = [{k: v for k, v in example.items() if k != "offset_mapping"} for example in examples]
    padded = DataCollatorWithPadding(tokenizer, return_tensors="np")(model_inputs)
    reference_padded = reference.pad(model_inputs, padding=True, return_tensors="np")
    assert padded["input_ids"].tolist() == reference_padded["input_ids"].tolist()
    assert padded["attention_mask"].tolist() == reference_padded["attention_mask"].tolist()
    assert 0 in padded["attention_mask"][0]
    assert "offset_mapping" not in padded
    assert all(len(example["offset_mapping"]) == len(example["input_ids"]) for example in examples)


with (ROOT / "verification/pict/hf_layout.tsv").open() as table:
    LAYOUT_CASES = list(csv.DictReader(table, delimiter="\t"))


def layout_model():
    ref = ReferenceTokenizer(models.BPE(vocab={"a": 0, "b": 1, "[CLS]": 2, "[SEP]": 3}, merges=[]))
    ref.post_processor = processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    return ref


@pytest.mark.parametrize("case", LAYOUT_CASES)
def test_saved_layout(case):
    ref = layout_model()
    if case["Padding"] != "None":
        ref.enable_padding(
            length=5 if case["Padding"] == "Fixed" else None,
            direction=case["PadSide"].lower(), pad_id=0, pad_token="PAD",
            pad_to_multiple_of=4 if case["Multiple"] == "Four" else None,
        )
    if case["Truncate"] != "None":
        ref.enable_truncation(max_length=5, direction=case["Truncate"].lower(), stride=1)
    tok = Tokenizer.from_str(ref.to_str())
    texts = ["", "a", "aba", "babaa", "abaaaabbab"]
    opts = dict(add_special_tokens=case["Special"] == "Yes")
    expected = ref.encode_batch(texts, **opts)
    assert tok.encode_batch(texts, **opts) == [e.ids for e in expected]
    assert tok.count_batch(texts, **opts) == [len(e.ids) for e in expected]
    assert tok.as_hf().encode_batch([], **opts) == []
    outputs = tok.as_hf().encode_batch(texts, **opts)
    assert len(outputs) == len(expected)
    for actual, want in zip(outputs, expected):
        assert (actual.ids, actual.attention_mask, actual.tokens) == (want.ids, want.attention_mask, want.tokens)
        assert [(o.ids, o.tokens, o.attention_mask) for o in actual.overflowing] == [
            (o.ids, o.tokens, o.attention_mask) for o in want.overflowing
        ]
    for text in texts:
        want = ref.encode(text, **opts)
        assert tok.encode(text, **opts) == want.ids
        assert tok.count(text, **opts) == len(want.ids)
        actual = tok.as_hf().encode(text, **opts)
        assert (actual.ids, actual.attention_mask, actual.tokens) == (want.ids, want.attention_mask, want.tokens)
        assert [(o.ids, o.tokens, o.attention_mask) for o in actual.overflowing] == [
            (o.ids, o.tokens, o.attention_mask) for o in want.overflowing
        ]


def test_layout_cache_and_pickle(tmp_path, monkeypatch):
    import pickle

    monkeypatch.setenv("PULSETOK_CACHE_DIR", str(tmp_path / "cache"))
    ref = layout_model()
    ref.enable_padding(length=4, pad_id=0)
    ref.enable_truncation(max_length=2, direction="left")
    path = tmp_path / "tokenizer.json"
    ref.save(str(path))
    for tok in (Tokenizer.from_file(path), Tokenizer.from_file(path), Tokenizer.from_file(path, cache_ptok=False),
                Tokenizer.from_buffer(path.read_bytes()), pickle.loads(pickle.dumps(Tokenizer.from_file(path)))):
        assert tok.as_hf().encode("abab").ids == [2, 3, 0, 0]
        assert tok.as_hf().encode("abab").attention_mask == [1, 1, 0, 0]
        assert tok.encode("baaa") == [0, 0, 0, 0]


@pytest.mark.parametrize("primary,legacy", [("primary", "legacy"), (None, "legacy"), ("", "legacy"), (None, "")])
def test_tiktoken_cache_destination(tmp_path, monkeypatch, primary, legacy):
    import hashlib
    import io
    import pulsetok as pt

    url = "https://example.invalid/test"
    key = hashlib.sha1(url.encode()).hexdigest()
    digest = hashlib.sha256(b"verified").hexdigest()
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    if primary is not None:
        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / primary) if primary else "")
    monkeypatch.setenv("DATA_GYM_CACHE_DIR", str(tmp_path / legacy) if legacy else "")
    calls = []

    def download(*args, **kwargs):
        calls.append(1)
        return io.BytesIO(b"verified")

    monkeypatch.setattr(pt.urllib.request, "urlopen", download)
    dest = primary if primary is not None else legacy
    if primary is not None:
        (tmp_path / legacy).mkdir()
        (tmp_path / legacy / key).write_bytes(b"verified")
    for _ in range(2):
        assert pt._find_or_fetch_tiktoken_bytes(url, digest, tmp_path / "private") == b"verified"
    assert len(calls) == (1 if dest else 2)
    if dest:
        assert (tmp_path / dest / key).read_bytes() == b"verified"
    else:
        assert not (tmp_path / "private" / "tiktoken_blobs" / key).exists()


def test_invalid_hub_metadata_recovers(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setenv("PULSETOK_CACHE_DIR", str(tmp_path / "cache"))
    broken = tmp_path / "broken"
    bad_refs = broken / "models--example--model" / "refs"
    bad_refs.mkdir(parents=True)
    (bad_refs / "main").write_bytes(b"\xff")
    monkeypatch.setenv("HF_HUB_CACHE", str(broken))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hub"))
    key = hashlib.sha256(b"example/model@main").hexdigest()[:32]
    refs = tmp_path / "local" / "refs"
    refs.mkdir(parents=True)
    (refs / f"{key}.meta").write_bytes(b"\xff")
    root = tmp_path / "hub" / "models--example--model"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("a" * 40)
    snapshot = root / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    layout_model().save(str(snapshot / "tokenizer.json"))
    tok = Tokenizer.from_pretrained("example/model", cache_dir=refs.parent, local_files_only=True)
    assert tok.encode("ab") == [0, 1]


@pytest.mark.parametrize("strategy", ["only_first", "only_second", "longest_first"])
@pytest.mark.parametrize("limit", [0, 2])
def test_layout_strategy(strategy, limit):
    ref = layout_model()
    ref.enable_truncation(max_length=limit, strategy=strategy)
    tok = Tokenizer.from_str(ref.to_str())
    for text in ("a", "ab", "ababa"):
        if strategy == "only_second" and limit and len(text) > limit:
            with pytest.raises(ValueError, match="Second sequence"):
                tok.encode(text)
        else:
            assert tok.encode(text) == ref.encode(text, add_special_tokens=False).ids


@pytest.mark.parametrize("field,value", [("max_length", -1), ("direction", "Sideways"), ("stride", -1), ("max_length", True), ("strategy", "Unknown")])
def test_invalid_layout(field, value):
    ref = layout_model()
    ref.enable_truncation(max_length=5)
    data = json.loads(ref.to_str())
    data["truncation"][field] = value
    with pytest.raises(ValueError):
        Tokenizer.from_str(json.dumps(data))


@pytest.mark.parametrize("limit", [0, 1, 2, 4])
def test_layout_special_budget(limit):
    ref = layout_model()
    ref.enable_truncation(max_length=limit)
    ref.enable_padding(length=4, pad_id=9, pad_token="<pad>", direction="left")
    native = Tokenizer.from_str(ref.to_str()).as_hf()
    actual = native.encode("ababa")
    assert native.decode(actual.ids) == ref.decode(actual.ids)
    want = ref.encode("ababa")
    assert actual.ids == want.ids
    assert actual.attention_mask == want.attention_mask
    assert [e.ids for e in actual.overflowing] == [e.ids for e in want.overflowing]


@pytest.mark.parametrize("pad", [False, [], {"strategy": "other"}, {"strategy": {"Fixed": -1}},
                                 {"strategy": "BatchLongest", "pad_token": 1}])
def test_invalid_padding_layout(pad):
    spec = json.loads(layout_model().to_str())
    spec["padding"] = pad
    with pytest.raises(ValueError, match="padding|non-negative"):
        Tokenizer.from_str(json.dumps(spec))


def test_cache_destination_corruption(tmp_path, monkeypatch):
    import hashlib
    import io
    import pulsetok as pt

    url = "https://example.invalid/corrupt"
    digest = hashlib.sha256(b"valid").hexdigest()
    entry = tmp_path / hashlib.sha1(url.encode()).hexdigest()
    entry.write_bytes(b"bad")
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    responses = iter([b"invalid", b"valid"])

    def download(request, timeout):
        assert request.get_header("User-agent") == f"pulsetok/{pt.__version__}"
        assert timeout == 30
        return io.BytesIO(next(responses))

    monkeypatch.setattr(pt.urllib.request, "urlopen", download)
    with pytest.raises(ValueError, match="SHA-256"):
        pt._find_or_fetch_tiktoken_bytes(url, digest, tmp_path)
    assert entry.read_bytes() == b"bad"
    assert pt._find_or_fetch_tiktoken_bytes(url, digest, tmp_path) == entry.read_bytes() == b"valid"


def test_cache_destination_with_warm_image(tmp_path, monkeypatch):
    import hashlib
    import io
    import pulsetok as pt

    raw = b"".join(base64.b64encode(bytes([i])) + b" %d\n" % i for i in range(256))
    url = "https://example.invalid/r50k_base"
    monkeypatch.setitem(pt._TIKTOKEN_BLOBS, "r50k_base", (url, hashlib.sha256(raw).hexdigest()))
    monkeypatch.setattr(pt, "_ENCODING_CACHE", {})
    monkeypatch.setattr(pt.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(raw))
    monkeypatch.setenv("PULSETOK_CACHE_DIR", str(tmp_path / "compiled"))
    for name in ("first", "second"):
        pt._ENCODING_CACHE.clear()
        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / name))
        pt.get_encoding("r50k_base")
        assert (tmp_path / name / hashlib.sha1(url.encode()).hexdigest()).read_bytes() == raw


def test_layout_stride_boundary():
    ref = layout_model()
    ref.enable_truncation(max_length=4, stride=1)
    tok = Tokenizer.from_str(ref.to_str()).as_hf()
    assert [e.ids for e in tok.encode("ababa").overflowing] == [
        e.ids for e in ref.encode("ababa").overflowing
    ]
    spec = json.loads(ref.to_str())
    spec["truncation"]["stride"] = 2
    with pytest.raises(ValueError, match="stride"):
        Tokenizer.from_str(json.dumps(spec)).as_hf().encode("ababa")


@pytest.mark.parametrize("prefix", ["X", "Xa", "▁"])
def test_prepend_layout_uses_only_prepend(prefix, tmp_path, monkeypatch):
    monkeypatch.setenv("PULSETOK_CACHE_DIR", str(tmp_path / "cache"))
    spec = {
        "normalizer": {"type": "Prepend", "prepend": prefix, "content": "▁", "replacement": "▁"},
        "model": {"type": "BPE", "vocab": {"a": 0, "X": 1, "▁": 2, "b": 3, "Xa": 4}, "merges": [["X", "a"]]},
    }
    source = json.dumps(spec)
    ref = ReferenceTokenizer.from_str(source)
    path = tmp_path / "tokenizer.json"
    path.write_text(source)
    texts = ["", "ab", "a", "Xb"]
    expected = [e.ids for e in ref.encode_batch(texts)]
    for tok in (Tokenizer.from_str(source), Tokenizer.from_file(path), Tokenizer.from_file(path)):
        assert tok.encode_batch(texts) == expected
        assert [tok.encode(text) for text in texts] == expected
        assert [tok.encode_ordinary(text) for text in texts] == expected
        assert [e.ids for e in tok.as_hf().encode_batch(texts)] == expected
        assert [tok.as_hf().encode(text).ids for text in texts] == expected
        assert tok.count_batch(texts) == list(map(len, expected))


def test_layout_prepend_boundaries():
    spec = json.loads(layout_model().to_str())
    spec["normalizer"] = {"type": "Lowercase", "prepend": "b"}
    assert Tokenizer.from_str(json.dumps(spec)).encode("A") == [0]
    spec["normalizer"] = {"type": "Prepend", "prepend": 1}
    with pytest.raises(ValueError):
        Tokenizer.from_str(json.dumps(spec))
    spec["normalizer"] = {"type": "Prepend", "prepend": "b"}
    spec["added_tokens"] = [{
        "id": 4, "content": "CLS", "special": True, "normalized": False,
        "single_word": False, "lstrip": False, "rstrip": False,
    }]
    with pytest.raises(ValueError):
        Tokenizer.from_str(json.dumps(spec))


def test_layout_defaults():
    spec = json.loads(layout_model().to_str())
    spec["truncation"] = {"max_length": 2}
    spec["padding"] = {"strategy": {"Fixed": 3}, "pad_to_multiple_of": 0}
    native = Tokenizer.from_str(json.dumps(spec)).as_hf()
    encoded = native.encode("abbaa", add_special_tokens=False)
    assert encoded.ids == [0, 1, 0]
    assert encoded.tokens == ["a", "b", "[PAD]"]
    assert [e.ids for e in encoded.overflowing] == [[1, 0, 0], [0, 0, 0]]
    spec["truncation"] = False
    with pytest.raises(ValueError, match="truncation"):
        Tokenizer.from_str(json.dumps(spec))
    with pytest.raises(ValueError, match="object"):
        Tokenizer.from_str("[]")


def test_layout_unsupported_post_processor(monkeypatch):
    tok = Tokenizer.from_str(layout_model().to_str())
    monkeypatch.setattr(tok, "_post_unsupported", True)
    with pytest.raises(ValueError, match="post_processor"):
        tok.as_hf().encode_batch([])
    assert tok.as_hf().encode("a", add_special_tokens=False).ids == [0]


def test_cache_destination_default(tmp_path, monkeypatch):
    import hashlib
    import io
    import pulsetok as pt

    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    monkeypatch.delenv("DATA_GYM_CACHE_DIR", raising=False)
    monkeypatch.setattr(pt.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(b"data"))
    url = "https://example.invalid/default"
    entry = tmp_path / "tiktoken_blobs" / hashlib.sha1(url.encode()).hexdigest()
    assert pt._find_or_fetch_tiktoken_bytes(url, hashlib.sha256(b"data").hexdigest(), tmp_path) == b"data"
    assert entry.read_bytes() == b"data"


@pytest.mark.parametrize("source", ["private", "temporary", "repository"])
def test_cache_destination_search(tmp_path, monkeypatch, source):
    import hashlib
    import pulsetok as pt

    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    monkeypatch.delenv("DATA_GYM_CACHE_DIR", raising=False)
    monkeypatch.setattr(pt.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    monkeypatch.setattr(pt, "__file__", str(tmp_path / "python" / "pulsetok" / "__init__.py"))
    monkeypatch.setattr(pt.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    url = "https://example.invalid/search"
    entry = {
        "private": tmp_path / "tiktoken_blobs",
        "temporary": tmp_path / "tmp" / "data-gym-cache",
        "repository": tmp_path / "build" / "vocab",
    }[source] / hashlib.sha1(url.encode()).hexdigest()
    entry.parent.mkdir(parents=True)
    entry.write_bytes(b"data")
    if source != "private":
        monkeypatch.setattr(pt, "_verify_private_cache_dir", lambda path: False)
    assert pt._find_or_fetch_tiktoken_bytes(url, hashlib.sha256(b"data").hexdigest(), tmp_path) == b"data"


def test_cache_destination_unavailable(tmp_path, monkeypatch):
    import hashlib
    import io
    import pulsetok as pt

    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    monkeypatch.delenv("DATA_GYM_CACHE_DIR", raising=False)
    monkeypatch.setattr(pt, "_verify_private_cache_dir", lambda path: False)
    monkeypatch.setattr(pt.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"data"))
    url = "https://example.invalid/uncached"
    assert pt._find_or_fetch_tiktoken_bytes(url, hashlib.sha256(b"data").hexdigest(), tmp_path) == b"data"
    assert not (tmp_path / "tiktoken_blobs").exists()
