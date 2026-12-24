"""Regenerate fixtures/bytelevel-specials.json with Hugging Face `tokenizers`.

A small GPT-2 style byte-level BPE (all 256 byte symbols, about 150 merges) with five
special tokens and a `<s> $A` post-processor, so the compatibility suite can check special-token splitting
(#19) without downloading anything. Committed; regenerate with:

    uv run --group hf-compat python tests/hf_compat/make_fixture.py
"""

from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

CORPUS = [
    "the quick brown fox jumps over the lazy dog",
    "hello world, hello tokenizer, hello runtime",
    "a stable ABI between the serving front-end and the GPU runtime",
    "tokens are streamed through a ring buffer to the host",
    "the scheduler batches requests and the kernels run on the device",
    "user asked a question and the assistant answered it",
] * 20

SPECIALS = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"]


def main() -> None:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=900,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(CORPUS, trainer=trainer)
    # Llama-style: add_special_tokens=True prepends <s>.
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", tok.token_to_id("<s>"))]
    )
    out = Path(__file__).parent / "fixtures" / "bytelevel-specials.json"
    tok.save(str(out), pretty=True)
    print(f"wrote {out} (vocab {tok.get_vocab_size()})")


if __name__ == "__main__":
    main()
