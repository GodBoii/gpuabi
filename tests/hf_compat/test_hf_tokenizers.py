"""Hugging Face `tokenizers` compatibility suite for gpuabi's BPETokenizer.

Encodes the same strings with gpuabi (through examples/hf_tokenizers/gpuabi_tokenize)
and with Hugging Face `tokenizers` (pinned in the `hf-compat` dependency group), and
requires identical token ids. Decoding Hugging Face's ids must give back the text.

Known gaps are listed in `expected_failures` with the issue that tracks them. They
are strict xfails: when a fix lands, the case passes, pytest reports XPASS as a
failure, and the entry must be deleted in the same change.

Run (from the repo root):

    cmake -B build -G Ninja -DBUILD_EXAMPLES=ON && cmake --build build
    uv run --group hf-compat pytest tests/hf_compat -v

Tokenizers:
- bytelevel-specials: a small GPT-2 style byte-level BPE with five special tokens and a
  `<s> $A` post-processor, committed in fixtures/ (regenerate with make_fixture.py).
- gpt2: openai-community/gpt2 tokenizer.json (MIT), pinned by revision and SHA256.
- tinyllama: TinyLlama/TinyLlama-1.1B-Chat-v1.0 tokenizer.json (Apache-2.0), pinned
  by revision and SHA256 (LLaMA-2 style: metaspace + byte fallback, #22).

The two downloads are cached in $GPUABI_HF_CACHE (default ~/.cache/gpuabi-hf-compat)
and skipped when offline, unless GPUABI_HF_COMPAT_REQUIRE=1 (set in CI), which turns
a missing binary or a failed download into an error.
"""

from __future__ import annotations

import functools
import hashlib
import os
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pytest

tokenizers = pytest.importorskip("tokenizers")

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
REQUIRE = os.environ.get("GPUABI_HF_COMPAT_REQUIRE") == "1"
BINARY = Path(
    os.environ.get(
        "GPUABI_TOKENIZE",
        ROOT / "build" / "examples" / "hf_tokenizers" / "gpuabi_tokenize",
    )
)
CACHE = Path(
    os.environ.get("GPUABI_HF_CACHE", Path.home() / ".cache" / "gpuabi-hf-compat")
)


@dataclass(frozen=True)
class Pinned:
    repo: str
    revision: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return (
            f"https://huggingface.co/{self.repo}/resolve/{self.revision}/tokenizer.json"
        )


DOWNLOADS = {
    "gpt2": Pinned(
        "openai-community/gpt2",
        "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
        1_355_256,
    ),
    # Same file and hash as #22.
    "tinyllama": Pinned(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
        "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e",
        1_842_767,
    ),
}
TOKENIZERS = ["bytelevel-specials", "gpt2", "tinyllama"]

# (case id, text). Grouped by what they exercise.
CASES = [
    ("words", "hello world"),
    ("sentence", "the cat sat on the mat"),
    ("capitals", "Hello World"),
    ("single-word", "hello"),
    ("leading-space", " hello"),
    ("two-leading-spaces", "  hello"),
    ("double-space", "hello  world"),
    ("two-spaces-after-period", "end.  Next"),
    ("long-words", "unbelievable tokenization"),
    ("comma-bang", "Hello, world!"),
    ("dot-inside", "a.b"),
    ("brackets", "(x)"),
    ("hyphen", "co-op"),
    ("dollar", "$100"),
    ("letters-digits", "abc123"),
    ("decimal", "pi is 3.14159"),
    ("space-before-punct", "x = 42"),
    ("ellipsis", "wait..."),
    ("contraction-t", "don't stop"),
    ("contraction-m", "I'm here"),
    ("contraction-ll", "you'll"),
    ("contraction-ve", "we've"),
    ("newline", "hello\nworld"),
    ("tab", "a\tb"),
    ("latin-accent", "café"),
    ("cjk", "日本"),
    ("emoji", "emoji 🙂"),
    ("gpt2-eos", "hello<|endoftext|>world"),
    ("special-spaced", "a <s> b"),
    ("specials-both-orders", ("A<s>B</s>C", "A</s>B<s>C")),
    ("chat-turn", "<|im_start|>user hi<|im_end|>"),
]

PRETOK = "#55: GPT-2 pre-tokenizer split rules"
BOS = "#56: BOS id 1 prepended without a BOS post-processor"
BYTES = "#21: byte-level BPE maps only the space byte"
SPECIAL_ORDER = "#19: special tokens matched in hash-map order"
LLAMA2 = "#22: LLaMA-2 style tokenizer.json (metaspace, byte fallback)"

_NON_ASCII = ["newline", "tab", "latin-accent", "cjk", "emoji"]


def _build_expected_failures() -> dict[tuple[str, str, bool], str]:
    xf: dict[tuple[str, str, bool], str] = {}
    case_ids = [c for c, _ in CASES]
    for special in (False, True):
        for c in _NON_ASCII:
            xf[("bytelevel-specials", c, special)] = BYTES
            xf[("gpt2", c, special)] = BYTES
        for c in ["specials-both-orders", "chat-turn"]:
            xf[("bytelevel-specials", c, special)] = SPECIAL_ORDER
        for c in [
            "space-before-punct",
            "ellipsis",
            "contraction-t",
            "contraction-m",
            "contraction-ll",
            "contraction-ve",
            "special-spaced",
            "specials-both-orders",
        ]:
            xf[("gpt2", c, special)] = PRETOK
        for c in case_ids:
            xf[("tinyllama", c, special)] = LLAMA2
    for c in case_ids:
        # With special tokens on, every GPT-2 case also gets a stray id 1 first.
        xf[("gpt2", c, True)] = BOS
    return xf


expected_failures = _build_expected_failures()

# Decoding Hugging Face's ids back to text (special tokens kept).
expected_decode_failures = {
    **{("bytelevel-specials", c): BYTES for c in _NON_ASCII},
    **{("gpt2", c): BYTES for c in _NON_ASCII},
    **{("tinyllama", c): LLAMA2 for c, _ in CASES},
}


def _texts(case_text) -> tuple[str, ...]:
    return case_text if isinstance(case_text, tuple) else (case_text,)


def _all_texts() -> list[str]:
    return [t for _, ct in CASES for t in _texts(ct)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fail_or_skip(msg: str):
    if REQUIRE:
        pytest.fail(msg)
    pytest.skip(msg)


@functools.cache
def _tokenizer_path(name: str) -> Path:
    if name == "bytelevel-specials":
        return FIXTURES / "bytelevel-specials.json"
    pin = DOWNLOADS[name]
    path = CACHE / name / pin.revision / "tokenizer.json"
    if not path.exists() or _sha256(path) != pin.sha256:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(pin.url, tmp)
        except OSError as e:
            _fail_or_skip(f"could not download {pin.url}: {e}")
        got = _sha256(tmp)
        if got != pin.sha256 or tmp.stat().st_size != pin.size:
            tmp.unlink()
            pytest.fail(f"{pin.url}: sha256 {got}, expected {pin.sha256}")
        tmp.replace(path)
    return path


@functools.cache
def _hf(name: str):
    return tokenizers.Tokenizer.from_file(str(_tokenizer_path(name)))


def _run(path: Path, mode: str, flag: bool, lines: list[str]) -> list[str]:
    args = [str(BINARY), str(path), mode]
    if flag:
        args.append("--special" if mode == "encode" else "--keep-special")
    out = subprocess.run(
        args,
        input="".join(line + "\n" for line in lines),
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, f"gpuabi_tokenize failed to load {path}: {out.stderr}"
    result = out.stdout.splitlines()
    assert len(result) == len(lines)
    return result


@pytest.fixture(scope="session")
def binary() -> Path:
    if not BINARY.exists():
        _fail_or_skip(f"{BINARY} not built (configure with -DBUILD_EXAMPLES=ON)")
    return BINARY


_cache: dict = {}


def _results(name: str, special: bool) -> dict[str, tuple[list[int] | str, list[int]]]:
    """text -> (gpuabi ids or error line, Hugging Face ids), one subprocess per batch."""
    key = (name, special)
    if key not in _cache:
        path = _tokenizer_path(name)
        hf = _hf(name)
        texts = _all_texts()
        lines = _run(path, "encode", special, [t.encode("utf-8").hex() for t in texts])
        res = {}
        for text, line in zip(texts, lines):
            ours = line if line.startswith("ERR") else [int(x) for x in line.split()]
            res[text] = (ours, hf.encode(text, add_special_tokens=special).ids)
        _cache[key] = res
    return _cache[key]


def _encode_params():
    for name in TOKENIZERS:
        for special in (False, True):
            for case_id, _ in CASES:
                marks = []
                reason = expected_failures.get((name, case_id, special))
                if reason:
                    marks.append(pytest.mark.xfail(reason=reason, strict=True))
                yield pytest.param(
                    name,
                    special,
                    case_id,
                    marks=marks,
                    id=f"{name}-{case_id}-{'special' if special else 'plain'}",
                )


@pytest.mark.parametrize("name,special,case_id", list(_encode_params()))
def test_encode_matches_hugging_face(binary, name, special, case_id):
    results = _results(name, special)
    for text in _texts(dict(CASES)[case_id]):
        ours, theirs = results[text]
        assert ours == theirs, f"{text!r}: gpuabi {ours} vs Hugging Face {theirs}"


def _decode_params():
    for name in TOKENIZERS:
        for case_id, _ in CASES:
            marks = []
            reason = expected_decode_failures.get((name, case_id))
            if reason:
                marks.append(pytest.mark.xfail(reason=reason, strict=True))
            yield pytest.param(name, case_id, marks=marks, id=f"{name}-{case_id}")


@functools.cache
def _decoded(name: str) -> dict[str, tuple[list[int], str]]:
    """text -> (Hugging Face ids, gpuabi decode of them or error line), one batch."""
    path = _tokenizer_path(name)
    texts = _all_texts()
    ids = [_hf(name).encode(t, add_special_tokens=False).ids for t in texts]
    lines = _run(path, "decode", True, [" ".join(map(str, i)) for i in ids])
    return {
        t: (
            i,
            line
            if line.startswith("ERR")
            else bytes.fromhex(line).decode("utf-8", "replace"),
        )
        for t, i, line in zip(texts, ids, lines)
    }


@pytest.mark.parametrize("name,case_id", list(_decode_params()))
def test_decode_hugging_face_ids(binary, name, case_id):
    decoded = _decoded(name)
    for text in _texts(dict(CASES)[case_id]):
        ids, ours = decoded[text]
        assert ours == text, f"decode({ids}) = {ours!r}, expected {text!r}"


def test_suite_covers_every_tokenizer_and_case():
    # Guard against a typo in expected_failures silently masking nothing.
    case_ids = {c for c, _ in CASES}
    for name, case_id, _special in expected_failures:
        assert name in TOKENIZERS and case_id in case_ids, (name, case_id)
    for name, case_id in expected_decode_failures:
        assert name in TOKENIZERS and case_id in case_ids, (name, case_id)


def test_tokenizer_files_are_pinned(binary):
    # The committed fixture is the one make_fixture.py writes with the pinned tokenizers.
    hf = tokenizers.Tokenizer.from_file(str(FIXTURES / "bytelevel-specials.json"))
    vocab = hf.get_vocab(with_added_tokens=True)
    for special in ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"]:
        assert special in vocab
    for name, pin in DOWNLOADS.items():
        assert _sha256(_tokenizer_path(name)) == pin.sha256
