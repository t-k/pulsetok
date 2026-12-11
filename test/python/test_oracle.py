"""Runs each `verify_*` function of `tools/diff_oracle.py` as its own pytest node.

`scripts/run-diff-test.sh` remains the gate; this wrapper lets `tmtpy` attribute comparisons to a single oracle
function (see VERIFICATION.md, "Mutation testing of the Python package"). It needs the same environment:

    uv run --no-project --python 3.12 --with tiktoken==0.14.0 --with tokenizers==0.23.3 --with regex \
      --with pytest python -m pytest test/python/test_oracle.py
"""

import inspect

import pytest

import diff_oracle

ORACLE_FUNCTIONS = sorted(
    name
    for name, function in vars(diff_oracle).items()
    if name.startswith("verify_") and name != "verify_encoding" and inspect.isfunction(function)
)


@pytest.fixture(scope="session")
def ptok_map():
    return diff_oracle.ensure_vocab_images()


@pytest.mark.parametrize("name", ORACLE_FUNCTIONS)
def test_oracle(name, request):
    function = getattr(diff_oracle, name)
    parameters = inspect.signature(function).parameters.values()
    function(**{p.name: request.getfixturevalue(p.name) for p in parameters if p.default is inspect.Parameter.empty})


@pytest.mark.parametrize("enc_name", sorted(diff_oracle.TIKTOKEN_URLS))
def test_encoding(enc_name, ptok_map):
    enc, ptok_path = ptok_map[enc_name]
    diff_oracle.verify_encoding(enc_name, enc, ptok_path)
