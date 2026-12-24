# Hugging Face tokenizers compatibility

gpuabi reads Hugging Face `tokenizer.json` files with its own C++ `BPETokenizer`
(`src/adapters/tokenizer.cpp`), so a front-end never needs Python at serving time.
The suite in [`tests/hf_compat`](../tests/hf_compat) checks that tokenizer against
Hugging Face [`tokenizers`](https://github.com/huggingface/tokenizers) on the same
strings and fails on any difference in token ids. It runs on CPU in the
`hf-tokenizers-compat` CI job on every push.

## What it compares

| Tokenizer | Source | What it exercises |
|---|---|---|
| `bytelevel-specials` | committed fixture, written by [`make_fixture.py`](../tests/hf_compat/make_fixture.py) | GPT-2 style byte-level BPE, five special tokens, a `<s> $A` post-processor |
| `gpt2` | `openai-community/gpt2` `tokenizer.json` (MIT), revision `607a30d`, SHA256 pinned | a real 50k-merge byte-level vocabulary |
| `tinyllama` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` `tokenizer.json` (Apache-2.0), revision `fe8a4ea`, SHA256 pinned | LLaMA-2 style metaspace + byte fallback |

Each tokenizer encodes 31 cases (words, spacing, punctuation, digits, contractions,
newlines, non-ASCII, special tokens) with and without `add_special_tokens`, and
decodes Hugging Face's ids back to the text. The Hugging Face side is
`tokenizers==0.23.3` (the release `transformers` 5.x requires), pinned in the
`hf-compat` dependency group and `uv.lock`.

## Known gaps

Every mismatch that is not fixed yet is a **strict** expected failure in
`expected_failures` (or `expected_decode_failures`) in
[`test_hf_tokenizers.py`](../tests/hf_compat/test_hf_tokenizers.py), tagged with the
issue that tracks it. When a fix makes a case pass, pytest reports `XPASS(strict)`
as a failure, so the entry has to be removed in the same change.

| Issue | Gap | Cases |
|---|---|---|
| [#21](https://github.com/skelf-labs/gpuabi/issues/21) | byte-level BPE maps only the space byte | newline, tab, accented, CJK, emoji (both byte-level tokenizers) |
| [#19](https://github.com/skelf-labs/gpuabi/issues/19) | special tokens are matched in hash-map order | two special tokens in one string, a chat turn |
| [#55](https://github.com/skelf-labs/gpuabi/issues/55) | GPT-2 pre-tokenizer split rules | contractions, `x = 42`, `wait...`, `a <s> b` on GPT-2 |
| [#56](https://github.com/skelf-labs/gpuabi/issues/56) | BOS id 1 prepended when the post-processor adds none | every GPT-2 case with `add_special_tokens` |
| [#22](https://github.com/skelf-labs/gpuabi/issues/22) | LLaMA-2 style `tokenizer.json` not supported | every TinyLlama case |

Plain ASCII words, spacing, digits and single punctuation marks already match on
both byte-level tokenizers; `pytest -rxX` prints the full list.

## Run it locally

```bash
cmake -B build -G Ninja -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=ON
cmake --build build --target gpuabi_tokenize
uv run --group hf-compat pytest tests/hf_compat -v -rxX
```

The GPT-2 and TinyLlama files (3.2 MB together) are downloaded once into
`$GPUABI_HF_CACHE` (default `~/.cache/gpuabi-hf-compat`) and checked by SHA256.
Offline, those cases are skipped; CI sets `GPUABI_HF_COMPAT_REQUIRE=1` so a missing
binary or a failed download is an error instead. `GPUABI_TOKENIZE` points the suite
at a different build of the CLI.

## The CLI

[`examples/hf_tokenizers/gpuabi_tokenize`](../examples/hf_tokenizers) is the
line-oriented front-end the suite drives. It is also the quickest way to check your
own `tokenizer.json`:

```bash
printf 'hello world' | xxd -p | build/examples/hf_tokenizers/gpuabi_tokenize tokenizer.json encode
# 31373 995    (GPT-2)
echo "31373 995" | build/examples/hf_tokenizers/gpuabi_tokenize tokenizer.json decode | xxd -r -p
# hello world
```

Text goes in and out hex-encoded so newlines and arbitrary bytes survive the line
protocol. `encode --special` adds special tokens the way gpuabi does
(`add_special_tokens=true`); `decode --keep-special` keeps them in the output.
