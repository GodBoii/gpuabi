# gpuabi_tokenize

A small command-line front-end to gpuabi's `BPETokenizer`, used by the Hugging Face
`tokenizers` compatibility suite ([`tests/hf_compat`](../../tests/hf_compat)) and
handy for checking a `tokenizer.json` by hand. Built only with `-DBUILD_EXAMPLES=ON`;
it needs nothing beyond the gpuabi library.

```bash
cmake -B build -G Ninja -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=ON
cmake --build build --target gpuabi_tokenize

# encode: one hex-encoded UTF-8 string per line in, space-separated ids out
printf 'hello world' | xxd -p | build/examples/hf_tokenizers/gpuabi_tokenize tokenizer.json encode
# decode: space-separated ids in, hex-encoded text out
echo "31373 995" | build/examples/hf_tokenizers/gpuabi_tokenize tokenizer.json decode | xxd -r -p
```

`encode --special` passes `add_special_tokens=true`; `decode --keep-special` passes
`skip_special_tokens=false`. A line that fails prints `ERR <status>`; a file that does
not load exits with status 2.

What matches Hugging Face today and what does not: [docs/hf-tokenizers.md](../../docs/hf-tokenizers.md).
